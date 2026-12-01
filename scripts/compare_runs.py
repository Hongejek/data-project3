#!/usr/bin/env python3
"""汇总 runs/ 下所有实验，生成对比表格与柱状图（报告素材）。

用法：
    python scripts/compare_runs.py
输出：
    runs/comparison.md / runs/comparison.csv / runs/comparison.png
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")

ORDER = ["baseline", "aug", "aug_cos", "se"]
LABELS = {
    "baseline": "baseline",
    "aug": "+ augmentation",
    "aug_cos": "+ cosine / LS / early-stop",
    "se": "+ SE attention",
}


def load_runs() -> list[dict]:
    runs = []
    for name in sorted(os.listdir(RUNS)):
        path = os.path.join(RUNS, name, "metrics.json")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as fh:
            metrics = json.load(fh)
        metrics["run"] = name
        runs.append(metrics)
    runs.sort(key=lambda m: ORDER.index(m["run"]) if m["run"] in ORDER else 99)
    return runs


def main() -> int:
    runs = load_runs()
    if not runs:
        print("runs/ 下没有 metrics.json")
        return 1

    lines = ["# 实验结果对比", "",
             "| 实验 | 模型 | 参数量 | 轮数 | 最佳验证 | 测试准确率 | 训练耗时 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for m in runs:
        minutes = int(m["train_time_sec"] // 60)
        lines.append(
            f"| {m['run']} | {m['model']} | {m['params']:,} | {m['epochs']} | "
            f"{m['best_val_acc']:.2%} | **{m['test_acc']:.2%}** | {minutes} 分 |")

    classes = runs[0]["classes"]
    lines += ["", "## 每类准确率", "",
              "| 实验 | " + " | ".join(classes) + " |",
              "| --- | " + " | ".join(["---"] * len(classes)) + " |"]
    for m in runs:
        accs = [f"{m['per_class_acc'][c]:.1%}" for c in classes]
        lines.append(f"| {m['run']} | " + " | ".join(accs) + " |")

    report = os.path.join(RUNS, "comparison.md")
    with open(report, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # CSV
    with open(os.path.join(RUNS, "comparison.csv"), "w", encoding="utf-8") as fh:
        fh.write("run,model,params,epochs,best_val_acc,test_acc,time_sec\n")
        for m in runs:
            fh.write(f"{m['run']},{m['model']},{m['params']},{m['epochs']},"
                     f"{m['best_val_acc']:.4f},{m['test_acc']:.4f},"
                     f"{m['train_time_sec']}\n")

    # bar chart
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = [LABELS.get(m["run"], m["run"]) for m in runs]
    accs = [m["test_acc"] * 100 for m in runs]
    bars = ax.bar(labels, accs, color="#4C78A8")
    for bar, acc, m in zip(bars, accs, runs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{acc:.2f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(min(accs) - 8, max(accs) + 4)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("CIFAR-10 test accuracy by experiment")
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(RUNS, "comparison.png"), dpi=160)
    plt.close(fig)

    print("\n".join(lines[:12]))
    print(f"\n已保存 {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
