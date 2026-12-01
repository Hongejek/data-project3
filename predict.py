#!/usr/bin/env python3
"""用训练好的模型识别单张图片。

用法：
    python predict.py --image path/to/img.png
    python predict.py --image img.jpg --run runs/aug_cos --topk 5
"""

import argparse
import os

import torch
from PIL import Image
from torchvision import transforms

from cifar10 import MEAN, STD
from src.models import build_model

# CIFAR-10 的类别顺序（与训练时一致）
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def load_model(run_dir: str):
    ckpt = torch.load(os.path.join(run_dir, "best.pt"),
                      map_location="cpu", weights_only=False)
    args = ckpt["args"]
    model = build_model(args["model"], dropout=args["dropout"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict(image_path: str, model, topk: int = 5):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    image = Image.open(image_path).convert("RGB")
    if image.size != (32, 32):                      # 不是 32×32 就先缩放
        image = image.resize((32, 32), Image.BILINEAR)
    x = transform(image).unsqueeze(0)               # (1, 3, 32, 32)

    probs = model(x).softmax(1)[0]
    values, indices = probs.topk(min(topk, len(CLASSES)))
    return [(CLASSES[i], float(p)) for p, i in zip(values, indices)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--run", default="runs/aug_cos")
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    model, ckpt = load_model(args.run)
    print(f"模型: {args.run}（第 {ckpt['epoch']} 轮，验证准确率 "
          f"{ckpt['val_acc']:.2%}）")
    results = predict(args.image, model, args.topk)

    print(f"\n图片: {args.image}")
    for rank, (name, prob) in enumerate(results, 1):
        print(f"  {rank}. {name:<11s} {prob:.2%}")


if __name__ == "__main__":
    main()
