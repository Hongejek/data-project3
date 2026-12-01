#!/usr/bin/env python3
"""下载 CIFAR-10 并重建为 torchvision 标准目录 data/cifar-10-batches-py。

官方源 cs.toronto.edu 在国内被限速/阻断，脚本改为从 HuggingFace 镜像
uoft-cs/cifar10 拉取 parquet，再还原成 torchvision 期望的 pickle 格式。
数据已存在时会跳过下载、只做校验/重建。

用法：
    python scripts/download_cifar10.py [--threads 8]
"""

import argparse
import io
import os
import pickle
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image

HF_BASE = "https://hf-mirror.com/datasets/uoft-cs/cifar10/resolve/main/plain_text"
HF_FILES = {
    "train": "train-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
}
CHUNK = 4 * 1024 * 1024
UA = {"User-Agent": "Mozilla/5.0 (cifar10-downloader)"}
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
HF_DIR = os.path.join(DATA, "hf")
EXTRACTED = os.path.join(DATA, "cifar-10-batches-py")


class _Redirect308(urllib.request.HTTPRedirectHandler):
    """HuggingFace 返回 308，Python 3.10 的 urllib 不会自动跟随。"""

    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if code == 308:
            code = 307
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_Redirect308)


def content_length(url):
    """文件总字节数（HEAD 拿不到时用 1 字节 Range 读 Content-Range）。"""
    try:
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with _OPENER.open(req, timeout=30) as resp:
            n = resp.headers.get("Content-Length")
            if n:
                return int(n)
    except Exception:
        pass
    try:
        headers = dict(UA)
        headers["Range"] = "bytes=0-0"
        req = urllib.request.Request(url, headers=headers)
        with _OPENER.open(req, timeout=30) as resp:
            total = resp.headers.get("Content-Range", "").rpartition("/")[2]
            return int(total) if total.isdigit() else None
    except Exception:
        return None


def fetch_range(url, start, end, path, expected, retries=6):
    """下载 [start, end] 区间到 path，支持断点续传。"""
    for attempt in range(1, retries + 1):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have == expected:
            return
        if have > expected:
            os.remove(path)
            have = 0
        headers = dict(UA)
        headers["Range"] = f"bytes={start + have}-{end}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with _OPENER.open(req, timeout=90) as resp, open(path, "ab") as fh:
                while True:
                    block = resp.read(1024 * 256)
                    if not block:
                        break
                    fh.write(block)
            if os.path.getsize(path) == expected:
                return
            raise IOError(f"short read ({os.path.getsize(path)}/{expected})")
        except Exception as exc:
            print(f"    retry {attempt}/{retries}: {exc}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"failed to download bytes {start}-{end}")


def download(url, path, threads):
    """分块多线程下载，合并后删除临时分片。"""
    total = content_length(url)
    if total is None:
        raise RuntimeError(f"无法获取文件大小: {url}")
    parts = path + ".parts"
    os.makedirs(parts, exist_ok=True)
    ranges = [(s, min(s + CHUNK, total) - 1) for s in range(0, total, CHUNK)]
    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {pool.submit(fetch_range, url, s, e,
                               os.path.join(parts, f"{i:04d}.part"),
                               e - s + 1): (s, e)
                   for i, (s, e) in enumerate(ranges)}
        for fut in as_completed(futures):
            fut.result()
            s, e = futures[fut]
            done += e - s + 1
            print(f"\r    {done / 1048576:6.1f}/{total / 1048576:.1f} MB "
                  f"{done / 1024 / (time.time() - t0):6.0f} KB/s",
                  end="", flush=True)
    print()
    with open(path, "wb") as out:
        for i in range(len(ranges)):
            with open(os.path.join(parts, f"{i:04d}.part"), "rb") as fh:
                shutil.copyfileobj(fh, out, 1024 * 1024)
    shutil.rmtree(parts, ignore_errors=True)


def load_parquet(split, threads):
    import pyarrow.parquet as pq

    os.makedirs(HF_DIR, exist_ok=True)
    name = HF_FILES[split]
    local = os.path.join(HF_DIR, name)
    if not os.path.isfile(local) or os.path.getsize(local) == 0:
        print(f"[{split}] downloading {name}")
        download(f"{HF_BASE}/{name}", local, threads)
    table = pq.read_table(local)
    col = "img" if "img" in table.column_names else "image"
    return table.column(col).to_pylist(), table.column("label").to_pylist()


def to_chw(img):
    """HF 的 Image 字段 -> (3, 32, 32) uint8。"""
    raw = img["bytes"] if isinstance(img, dict) else img
    with Image.open(io.BytesIO(raw)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if arr.shape != (32, 32, 3):
        raise ValueError(f"unexpected image shape {arr.shape}")
    return np.transpose(arr, (2, 0, 1))


def write_batch(path, images, labels, name):
    """torchvision 用 pickle.load(encoding="latin1") 读取，因此写 str 键。"""
    data = np.stack([to_chw(im) for im in images]).reshape(len(images), -1)
    payload = {
        "batch_label": name,
        "labels": labels,
        "data": data,
        "filenames": [f"{name}_{i:05d}.png" for i in range(len(images))],
    }
    with open(path, "wb") as fh:
        pickle.dump(payload, fh, protocol=4)


def build():
    train_imgs, train_labels = load_parquet("train", threads=8)
    test_imgs, test_labels = load_parquet("test", threads=8)
    print(f"train rows: {len(train_labels)}, test rows: {len(test_labels)}")

    os.makedirs(EXTRACTED, exist_ok=True)
    for b in range(5):
        sl = slice(b * 10000, (b + 1) * 10000)
        print(f"writing data_batch_{b + 1} ...")
        write_batch(os.path.join(EXTRACTED, f"data_batch_{b + 1}"),
                    train_imgs[sl], train_labels[sl],
                    f"training batch {b + 1} of 5")
    print("writing test_batch ...")
    write_batch(os.path.join(EXTRACTED, "test_batch"), test_imgs, test_labels,
                "testing batch 1 of 1")

    meta = {
        "label_names": list(CLASS_NAMES),
        "num_cases_per_batch": 10000,
        "num_vis": 3072,
    }
    with open(os.path.join(EXTRACTED, "batches.meta"), "wb") as fh:
        pickle.dump(meta, fh, protocol=4)


def verify():
    with open(os.path.join(EXTRACTED, "batches.meta"), "rb") as fh:
        names = list(pickle.load(fh, encoding="latin1")["label_names"])
    print(f"classes ({len(names)}): {names}")
    for split, files, expect in (
            ("train", [f"data_batch_{i}" for i in range(1, 6)], 50000),
            ("test", ["test_batch"], 10000)):
        total = 0
        for name in files:
            with open(os.path.join(EXTRACTED, name), "rb") as fh:
                batch = pickle.load(fh, encoding="latin1")
            total += len(batch["labels"])
        print(f"{split}: {total} images")
        assert total == expect, f"{split} split has {total} images"
    print(f"\nCIFAR-10 ready at {EXTRACTED}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="重新重建批次文件")
    args = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    if not args.force and os.path.isdir(EXTRACTED):
        print("dataset already exists, verifying ...")
        verify()
        return
    build()
    verify()


if __name__ == "__main__":
    sys.exit(main())
