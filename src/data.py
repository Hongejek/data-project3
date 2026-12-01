"""数据加载与训练/验证集划分。

- 训练集：从官方 50,000 张训练图中**分层抽样**划出 45,000 张
- 验证集：剩余 5,000 张（仅用于调参与早停，不参与训练）
- 测试集：官方 10,000 张，只在最终评估时使用
"""

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from cifar10 import CIFAR10, DATA_ROOT, MEAN, STD


def build_transform(augment: bool = False, train: bool = False) -> transforms.Compose:
    """构造预处理流水线。

    基础版：ToTensor + Normalize（与课件一致，只把 mean/std 换成 CIFAR-10 的统计量）。
    数据增强（RandomCrop + HorizontalFlip）由 ``augment=True`` 打开，属于加分项，
    实验时通过开关对比。
    """
    ops = []
    if train and augment:
        ops += [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
    return transforms.Compose(ops)


def get_loaders(batch_size: int = 128,
                val_size: int = 5000,
                num_workers: int = 2,
                seed: int = 42,
                augment: bool = False):
    """返回 (train_loader, val_loader, test_loader, class_names)。

    训练集与验证集来自同一份 50,000 张训练数据，但使用不同的 transform
    （训练集可能带增强），因此各自建一个 Dataset 实例，再用同一组索引做 Subset。
    """
    train_full = CIFAR10(DATA_ROOT, train=True,
                         transform=build_transform(augment, train=True),
                         download=False)
    val_full = CIFAR10(DATA_ROOT, train=True,
                       transform=build_transform(False, train=False),
                       download=False)
    test_set = CIFAR10(DATA_ROOT, train=False,
                       transform=build_transform(False, train=False),
                       download=False)

    targets = np.asarray(train_full.targets)
    indices = np.arange(len(targets))
    train_idx, val_idx = train_test_split(
        indices, test_size=val_size, stratify=targets, random_state=seed)

    train_set = Subset(train_full, train_idx)
    val_set = Subset(val_full, val_idx)

    generator = torch.Generator()
    generator.manual_seed(seed)

    pin = torch.cuda.is_available()
    common = dict(num_workers=num_workers, pin_memory=pin,
                  persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              drop_last=False, generator=generator, **common)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, **common)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, **common)

    return train_loader, val_loader, test_loader, test_set.classes
