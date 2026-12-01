"""可视化：训练曲线、混淆矩阵、每类准确率、误分类样本。

全部使用 matplotlib 的 Agg 后端（无显示器环境也能保存图片）。
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Droid Sans Fallback",
                                   "Noto Sans CJK SC", "WenQuanYi Zen Hei"]
plt.rcParams["axes.unicode_minus"] = False


def _save(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_curves(history: list[dict], path: str) -> None:
    """训练/验证的 loss 与 accuracy 曲线。"""
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], "o-", label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], "s-", label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["train_acc"] for h in history], "o-", label="train")
    axes[1].plot(epochs, [h["val_acc"] for h in history], "s-", label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    _save(fig, path)


def plot_confusion(cm: np.ndarray, classes: list[str], path: str,
                   normalize: bool = False) -> None:
    """混淆矩阵热力图。normalize=True 时按行归一化（每类召回率）。"""
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
        data = cm / row_sums
        fmt, vmax = "{:.0%}", 1.0
    else:
        data = cm
        fmt, vmax = "{:d}", float(cm.max())

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix" + (" (row-normalized)" if normalize else ""))

    threshold = vmax * 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, fmt.format(data[i, j]), ha="center", va="center",
                    fontsize=8, color="white" if data[i, j] > threshold else "black")
    _save(fig, path)


def plot_per_class(per_class_acc: np.ndarray, classes: list[str],
                   overall: float, path: str) -> None:
    """每类准确率柱状图 + 总体准确率虚线。"""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(classes, per_class_acc * 100, color="#4C78A8")
    ax.axhline(overall * 100, color="crimson", linestyle="--",
               label=f"overall {overall:.2%}")
    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                f"{acc:.1%}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(100, per_class_acc.max() * 100 + 10))
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Per-class accuracy on test set")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _save(fig, path)


def plot_misclassified(samples: list[dict], classes: list[str], path: str,
                       mean=(0.4914, 0.4822, 0.4465),
                       std=(0.2470, 0.2435, 0.2616), ncols: int = 5) -> None:
    """误分类样本网格：标题为「真实 → 预测 (置信度)」。

    samples: [{"image": Tensor(3,32,32), "true": int, "pred": int, "conf": float}]
    """
    if not samples:
        return
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    n = len(samples)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, item in zip(axes, samples):
        img = item["image"] * std_t + mean_t
        img = img.clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_title(f"{classes[item['true']]} → {classes[item['pred']]}\n"
                     f"conf={item['conf']:.2f}", fontsize=9)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("Misclassified test samples", fontsize=13)
    _save(fig, path)
