#!/usr/bin/env python3
"""CIFAR-10 训练 / 评估入口。

    python train.py --run-name baseline --epochs 30

训练结束后会在 ``runs/<run-name>/`` 下产出：

    config.json          本次实验的全部参数（保证可复现）
    train.log            逐 epoch 日志
    history.csv          每轮 train/val 的 loss、accuracy、耗时
    curves.png           loss / accuracy 曲线
    best.pt             验证集上最好的模型权重
    metrics.json         测试集总准确率、每类准确率、混淆矩阵
    confusion_matrix.png        混淆矩阵（计数）
    confusion_matrix_norm.png   混淆矩阵（按行归一化）
    per_class_accuracy.png      每类准确率柱状图
    misclassified.png           误分类样本示例
    misclassified.csv           全部误分类样本清单
"""

import argparse
import csv
import os
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn

from src.data import get_loaders
from src.engine import evaluate, train_one_epoch
from src.models import build_model
from src.utils import (count_parameters, format_duration, save_json, set_seed,
                       setup_logging)
from src.viz import (plot_confusion, plot_curves, plot_misclassified,
                     plot_per_class)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CIFAR-10 图像分类训练")
    p.add_argument("--run-name", default="baseline", help="实验名，决定输出子目录")
    p.add_argument("--out-dir", default="runs", help="输出根目录")
    p.add_argument("--model", default="smallcnn",
                   choices=["smallcnn", "smallcnn_se"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--scheduler", choices=["none", "cosine"], default="none")
    p.add_argument("--patience", type=int, default=0,
                   help="早停：验证集连续多少个 epoch 不提升就停止（0 表示不早停）")
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--augment", action="store_true",
                   help="打开 RandomCrop + HorizontalFlip（加分项对比用）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=0,
                   help="CPU 线程数，0 表示使用 PyTorch 默认值")
    p.add_argument("--max-batches", type=int, default=None,
                   help="调试用：每个 epoch 最多跑多少个 batch")
    return p.parse_args()


def write_history_csv(history: list[dict], path: str) -> None:
    fields = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc",
              "lr", "time_sec"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    args = parse_args()
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    logger = setup_logging(os.path.join(run_dir, "train.log"))
    set_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_json(vars(args), os.path.join(run_dir, "config.json"))
    logger.info(f"运行目录: {run_dir}")
    logger.info(f"设备: {device} | CPU 线程: {torch.get_num_threads()}")

    # ---------------- 数据 ----------------
    train_loader, val_loader, test_loader, classes = get_loaders(
        batch_size=args.batch_size,
        val_size=args.val_size,
        num_workers=args.num_workers,
        seed=args.seed,
        augment=args.augment,
    )
    logger.info(f"数据: 训练 {len(train_loader.dataset)} | "
                f"验证 {len(val_loader.dataset)} | 测试 {len(test_loader.dataset)}"
                f" | 类别 {len(classes)} | 增强 {'开' if args.augment else '关'}")

    # ---------------- 模型 ----------------
    model = build_model(args.model, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-5)
    logger.info(f"模型: {args.model} | 参数量 {count_parameters(model):,} | "
                f"AdamW lr={args.lr} wd={args.weight_decay} | dropout={args.dropout} | "
                f"scheduler={args.scheduler} | label_smoothing={args.label_smoothing} | "
                f"patience={args.patience}")

    # ---------------- 训练 ----------------
    history: list[dict] = []
    best_val_acc = 0.0
    best_epoch = 0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            max_batches=args.max_batches)
        val = evaluate(model, val_loader, criterion, device,
                       max_batches=args.max_batches)
        elapsed = time.perf_counter() - t0

        lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val["loss"], 5),
            "val_acc": round(val["acc"], 5),
            "lr": lr,
            "time_sec": round(elapsed, 2),
        })
        write_history_csv(history, os.path.join(run_dir, "history.csv"))

        mark = ""
        if val["acc"] > best_val_acc:
            best_val_acc, best_epoch = val["acc"], epoch
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_acc": best_val_acc,
                "args": vars(args),
            }, os.path.join(run_dir, "best.pt"))
            mark = "  *best"

        logger.info(f"epoch {epoch:3d}/{args.epochs} | "
                    f"train {train_loss:.4f} / {train_acc:.2%} | "
                    f"val {val['loss']:.4f} / {val['acc']:.2%} | "
                    f"{elapsed:.1f}s{mark}")

        if scheduler is not None:
            scheduler.step()

        if args.patience and epoch - best_epoch >= args.patience:
            logger.info(f"早停：验证集已连续 {args.patience} 个 epoch 未提升（"
                        f"最佳 epoch {best_epoch}）")
            break

    train_time = time.perf_counter() - t_start
    logger.info(f"训练完成: {format_duration(train_time)} | "
                f"最佳 val acc {best_val_acc:.2%} (epoch {best_epoch})")

    # ---------------- 测试集评估 ----------------
    ckpt = torch.load(os.path.join(run_dir, "best.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])
    res = evaluate(model, test_loader, criterion, device,
                   max_batches=args.max_batches)

    targets = res["targets"].numpy()
    preds = res["preds"].numpy()
    n_class = len(classes)
    cm = confusion_matrix(targets, preds, labels=list(range(n_class)))
    per_class_acc = cm.diagonal() / np.clip(cm.sum(axis=1), 1, None)

    logger.info(f"测试集准确率: {res['acc']:.2%} | "
                f"宏平均(各类等权): {per_class_acc.mean():.2%}")
    for name, acc in zip(classes, per_class_acc):
        logger.info(f"  {name:11s} {acc:.2%}")

    # ---------------- 可视化与结果保存 ----------------
    plot_curves(history, os.path.join(run_dir, "curves.png"))
    plot_confusion(cm, classes, os.path.join(run_dir, "confusion_matrix.png"))
    plot_confusion(cm, classes,
                   os.path.join(run_dir, "confusion_matrix_norm.png"),
                   normalize=True)
    plot_per_class(per_class_acc, classes, res["acc"],
                   os.path.join(run_dir, "per_class_accuracy.png"))

    conf = res["probs"].gather(1, res["preds"].view(-1, 1)).squeeze(1).numpy()
    wrong = np.where(preds != targets)[0]
    order = wrong[np.argsort(-conf[wrong])]
    dataset = test_loader.dataset
    samples = []
    for idx in order[:25]:
        image, _ = dataset[int(idx)]
        samples.append({
            "image": image,
            "true": int(targets[idx]),
            "pred": int(preds[idx]),
            "conf": float(conf[idx]),
        })
    plot_misclassified(samples, classes, os.path.join(run_dir, "misclassified.png"))

    with open(os.path.join(run_dir, "misclassified.csv"), "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "true", "pred", "confidence"])
        for idx in order:
            writer.writerow([int(idx), classes[targets[idx]],
                             classes[preds[idx]], f"{conf[idx]:.4f}"])

    save_json({
        "run_name": args.run_name,
        "model": args.model,
        "params": count_parameters(model),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_acc": float(res["acc"]),
        "test_loss": float(res["loss"]),
        "macro_acc": float(per_class_acc.mean()),
        "per_class_acc": {n: float(a) for n, a in zip(classes, per_class_acc)},
        "confusion_matrix": cm.tolist(),
        "classes": classes,
        "train_time_sec": round(train_time, 1),
        "num_misclassified": int(len(wrong)),
        "config": vars(args),
    }, os.path.join(run_dir, "metrics.json"))

    logger.info(f"结果已保存到 {run_dir}")


if __name__ == "__main__":
    main()
