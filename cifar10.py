"""CIFAR-10 数据加载统一入口。
"""

import os

from torchvision.datasets import CIFAR10 as _TorchvisionCIFAR10

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# CIFAR-10 官方归一化参数
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class CIFAR10(_TorchvisionCIFAR10):

    train_list = [[name, None] for name, _ in _TorchvisionCIFAR10.train_list]
    test_list = [[name, None] for name, _ in _TorchvisionCIFAR10.test_list]
    meta = {"filename": "batches.meta", "key": "label_names", "md5": None}


def get_datasets(transform_train=None, transform_test=None):
    """返回 (train_set, test_set)，默认根目录为 ``data/``。"""
    train_set = CIFAR10(DATA_ROOT, train=True, transform=transform_train,
                        download=False)
    test_set = CIFAR10(DATA_ROOT, train=False, transform=transform_test,
                       download=False)
    return train_set, test_set
