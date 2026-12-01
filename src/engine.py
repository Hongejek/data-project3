"""训练 / 评估循环。"""

import torch


def train_one_epoch(model, loader, criterion, optimizer, device,
                    max_batches: int | None = None) -> tuple[float, float]:
    """训练一个 epoch，返回 (平均损失, 准确率)。"""
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for step, (x, y) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        seen += y.size(0)
    return total_loss / seen, correct / seen


@torch.no_grad()
def evaluate(model, loader, criterion, device,
             max_batches: int | None = None) -> dict:
    """评估，返回 loss / acc / 全部预测结果（供混淆矩阵、误分类分析使用）。"""
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    preds, targets, probs = [], [], []
    for step, (x, y) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * y.size(0)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        seen += y.size(0)
        preds.append(pred.cpu())
        targets.append(y.cpu())
        probs.append(logits.softmax(1).cpu())

    return {
        "loss": total_loss / seen,
        "acc": correct / seen,
        "preds": torch.cat(preds),
        "targets": torch.cat(targets),
        "probs": torch.cat(probs),
    }
