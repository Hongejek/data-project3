#!/usr/bin/env python3
"""Grad-CAM 可解释性可视化（加分项：模型可解释性分析）。

对某个训练好的 run 里误分类置信度最高的若干测试样本，画出模型为
「预测类别」提供证据的区域，用来分析模型到底看哪里。

用法：
    python gradcam.py --run runs/aug_cos --num 8
    python gradcam.py --run runs/baseline --num 5

输出：
    runs/<name>/gradcam.png   上排原图、下排 Grad-CAM 叠加
"""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from src.data import build_transform
from src.models import build_model
from cifar10 import CIFAR10, DATA_ROOT, MEAN, STD


class GradCAM:
    """对指定层的特征图做加权求和（权重 = 梯度全局平均），得到类激活图。"""

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module) -> None:
        self.model = model
        self.activations = None
        self.gradients = None
        layer.register_forward_hook(self._forward_hook)
        layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, x: torch.Tensor, class_idx: torch.Tensor | None = None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1)
        logits.gather(1, class_idx.view(-1, 1)).sum().backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1))
        cam = F.interpolate(cam.unsqueeze(1), size=x.shape[-2:],
                            mode="bilinear", align_corners=False).squeeze(1)
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam, logits


def find_cam_layer(model: torch.nn.Module, size: int = 8) -> torch.nn.Module:
    """找到输出特征图为 size×size 的最后一个模块。

    最后一层是 4×4，Grad-CAM 上采样后太糊；8×8 兼顾语义与空间分辨率。
    """
    shapes: dict[str, int] = {}
    handles = []
    for name, module in model.features.named_children():
        handles.append(module.register_forward_hook(
            lambda m, i, o, n=name: shapes.__setitem__(n, int(o.shape[-1]))))
    with torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    for handle in handles:
        handle.remove()

    candidates = [int(k) for k, v in shapes.items() if v == size]
    if not candidates:
        return model.features[-1]
    return model.features[max(candidates)]


def load_run(run_dir: str):
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as fh:
        config = json.load(fh)
    ckpt = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu")
    model = build_model(config.get("model", "smallcnn"),
                        dropout=config.get("dropout", 0.5))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, config, ckpt


def pick_samples(run_dir: str, num: int) -> list[dict]:
    path = os.path.join(run_dir, "misclassified.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"找不到 {path}，请先跑完训练")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    rows.sort(key=lambda r: -float(r["confidence"]))
    return rows[:num]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/baseline", help="训练输出目录")
    ap.add_argument("--num", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, config, ckpt = load_run(args.run)
    print(f"run={args.run} | model={config.get('model')} | "
          f"best epoch={ckpt.get('epoch')} val_acc={ckpt.get('val_acc'):.2%}")

    transform = build_transform(augment=False, train=False)
    test_set = CIFAR10(DATA_ROOT, train=False, transform=transform, download=False)

    rows = pick_samples(args.run, args.num)
    indices = [int(r["index"]) for r in rows]

    images = torch.stack([test_set[i][0] for i in indices])
    classes = test_set.classes
    # misclassified.csv 里存的是类别名，这里换成索引作为 CAM 的目标类别
    pred_idx = torch.tensor([classes.index(r["pred"]) for r in rows])

    cam_layer = find_cam_layer(model, size=8)
    gradcam = GradCAM(model, cam_layer)
    cams, logits = gradcam.generate(images, pred_idx)
    n = len(indices)
    fig, axes = plt.subplots(2, n, figsize=(2.1 * n, 4.6))
    mean_t = torch.tensor(MEAN).view(3, 1, 1)
    std_t = torch.tensor(STD).view(3, 1, 1)

    for col, idx in enumerate(indices):
        image = images[col] * std_t + mean_t
        image = image.clamp(0, 1).permute(1, 2, 0).numpy()
        cam = cams[col].numpy()
        axes[0, col].imshow(image)
        axes[0, col].set_title(f"{rows[col]['true']} → {rows[col]['pred']}\n"
                               f"conf={float(rows[col]['confidence']):.2f}",
                               fontsize=9)
        axes[1, col].imshow(image)
        axes[1, col].imshow(cam, cmap="jet", alpha=0.45)
        axes[1, col].set_title("Grad-CAM", fontsize=9)
        for row in (0, 1):
            axes[row, col].axis("off")

    fig.suptitle(f"Grad-CAM on misclassified samples ({args.run})", fontsize=13)
    out = args.out or os.path.join(args.run, "gradcam.png")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
