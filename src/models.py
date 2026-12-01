"""模型定义。

基线模型 ``SmallCNN``：VGG 风格的 3 段卷积（每段两种 3x3 卷积 + BN + ReLU，
再用 2x2 最大池化下采样），最后全局平均池化 + Dropout + 全连接分类头。
约 29 万参数，适合在 CPU 上快速训练。
"""

import torch.nn as nn


def conv_bn_relu(cin: int, cout: int, kernel: int = 3) -> nn.Sequential:
    """Conv2d(无 bias) + BatchNorm2d + ReLU。BN 前的 bias 是冗余的。"""
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """基线 CNN：输入 3x32x32，输出 10 类 logits。"""

    def __init__(self, num_classes: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(3, 32), conv_bn_relu(32, 32), nn.MaxPool2d(2),   # 32 -> 16
            conv_bn_relu(32, 64), conv_bn_relu(64, 64), nn.MaxPool2d(2),  # 16 -> 8
            conv_bn_relu(64, 128), conv_bn_relu(128, 128), nn.MaxPool2d(2),  # 8 -> 4
            conv_bn_relu(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation：先全局平均池化得到通道描述，再用两层 FC
    学出每个通道的权重（0~1）并乘回特征图，让网络自适应地强调重要通道。"""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        weight = self.fc(x.mean(dim=(2, 3))).view(b, c, 1, 1)
        return x * weight


class SmallCNNSE(nn.Module):
    """SmallCNN + SE 注意力：结构与超参与基线完全一致，只在每个 stage 末尾
    插入一个 SE 模块，因此性能差异可以归因于注意力机制本身。"""

    def __init__(self, num_classes: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(3, 32), conv_bn_relu(32, 32), SEBlock(32), nn.MaxPool2d(2),
            conv_bn_relu(32, 64), conv_bn_relu(64, 64), SEBlock(64), nn.MaxPool2d(2),
            conv_bn_relu(64, 128), conv_bn_relu(128, 128), SEBlock(128), nn.MaxPool2d(2),
            conv_bn_relu(128, 128), SEBlock(128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


MODEL_ZOO = {
    "smallcnn": SmallCNN,
    "smallcnn_se": SmallCNNSE,
}


def build_model(name: str = "smallcnn", **kwargs) -> nn.Module:
    """按名字构造模型，方便后续对比不同架构（加分项）。"""
    if name not in MODEL_ZOO:
        raise ValueError(f"未知模型: {name}，可选: {list(MODEL_ZOO)}")
    return MODEL_ZOO[name](**kwargs)
