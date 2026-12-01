# 当代人工智能作业三 · CIFAR-10 图像分类

## 1. 运行环境

| 项目 | 配置 |
| --- | --- |
| 系统 | WSL2 · Ubuntu 24.04.3 LTS |
| Conda 环境 | `project3`（Python 3.10.21） |
| PyTorch | 2.6.0+cpu |
| torchvision | 0.21.0+cpu |
| CPU | Intel Core Ultra 9 185H |
| GPU | 无 NVIDIA GPU，使用 CPU 训练 |

环境预装 `numpy / pandas / matplotlib / scikit-learn / tqdm / pillow / pyarrow`。

## 2. 快速开始

```bash
source env.sh                        # 激活 conda 环境 project3
python scripts/download_cifar10.py   # 首次运行：下载并校验 CIFAR-10
python train.py --run-name baseline --epochs 30 --threads 12
```

## 3. 目录结构

```
data-Project3/
├── src/
│   ├── __init__.py                # 包标记
│   ├── data.py                    # 预处理、数据增强、45k/5k 分层划分
│   ├── models.py                  # SmallCNN / SmallCNNSE
│   ├── engine.py                  # 训练与评估循环
│   ├── utils.py                   # 随机种子、日志、JSON
│   └── viz.py                     # 曲线、混淆矩阵、误分类网格
├── scripts/
│   ├── download_cifar10.py        # 数据集下载 / 重建 / 校验
│   └── compare_runs.py            # 汇总所有实验，生成对比表与柱状图
├── docs/
│   └── 实验记录.md                # 每次改进：改了什么、为什么、结果如何
├── cifar10.py                     # 数据集加载统一入口（训练/评估都从这里导入）
├── train.py                       # 训练 / 评估主脚本
├── gradcam.py                     # Grad-CAM 可解释性可视化
├── env.sh                         # source 后激活 conda 环境
├── requirements.txt               # 依赖清单
├── .gitignore
└── README.md
```

`data/`（数据集与下载缓存）和 `runs/`（实验输出：曲线、权重、指标）体积较大，
已在 `.gitignore` 中忽略，只保留在本地。

## 4. 数据集说明

- CIFAR-10：60,000 张 32×32 彩色图像，10 类（airplane, automobile, bird,
  cat, deer, dog, frog, horse, ship, truck）；**训练 50,000 / 测试 10,000**，
  每类在测试集中各 1,000 张。

  ```python
  from cifar10 import CIFAR10, DATA_ROOT

  trainset = CIFAR10(DATA_ROOT, train=True,  transform=tf_train, download=False)
  testset  = CIFAR10(DATA_ROOT, train=False, transform=tf_test,  download=False)
  ```

  > **为什么需要 `cifar10.py` 这一层？** 重建出的 pickle 文件与官方压缩包
  > 的序列化结果不同，MD5 对不上，torchvision 自带校验会报
  > `Dataset not found or corrupted`。`cifar10.py` 把这几处 MD5 置空
  > （退化为只检查文件存在），对外接口与 `torchvision.datasets.CIFAR10`
  > 完全一致。

## 5. 环境搭建记录

```bash
conda create -n project3

pip install "torch==2.6.0+cpu" "torchvision==0.21.0+cpu" \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu

pip install "pyarrow>=17" --index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

注意：

- `torch` 必须带 `+cpu` 后缀。PyPI 上 Linux 版默认是 CUDA 构建（含
  `nvidia-*` 依赖约 2.5 GB），本机无 NVIDIA GPU，装 CPU 版更小更快
  （约 180 MB）。
- `torch 2.6.0` 是官方 CPU 源提供 `cp310` wheel 的最后一个版本，
  与本机 Python 3.10 匹配；`torchvision 0.21.0` 与之成对。

## 6. 训练与评估

```bash
source env.sh

# 基线：无增强、常数学习率
python train.py --run-name baseline --epochs 30 --threads 12

# 数据增强（RandomCrop + HorizontalFlip）
python train.py --run-name aug --augment --epochs 30 --threads 12

# 数据增强 + 余弦退火 + label smoothing + 早停
python train.py --run-name aug_cos --augment --scheduler cosine \
    --label-smoothing 0.1 --patience 8 --epochs 40 --threads 12

# SE 注意力架构对比
python train.py --run-name se --model smallcnn_se --augment --scheduler cosine \
    --label-smoothing 0.1 --patience 8 --epochs 40 --threads 12

# Grad-CAM 与多实验汇总
python gradcam.py --run runs/aug_cos --num 8
python scripts/compare_runs.py
```

每个实验在 `runs/<run-name>/` 下保存配置、日志、曲线、混淆矩阵、
每类准确率、误分类样本、`metrics.json` 与 `best.pt`。
各次改进的动机与结果记录在 [`docs/实验记录.md`](docs/实验记录.md)。
`--threads 12` 为实测最优（22 线程会因 OpenMP 超订反而慢约 4 倍）。

## 7. 作业要求

1. 设计 CNN（BatchNorm / Dropout / 数据增强），从训练集划出验证集调参；
2. 训练过程可视化（loss / accuracy 曲线），学习率调度、早停；
3. 测试集评估：总准确率、每类准确率、混淆矩阵；
4. 误分类样本分析与 Grad-CAM 等可解释性可视化；
5. 加分项：对比不同架构（如 ResNet 微调）、不同数据增强策略。

## 8. 备注

- CPU 训练：建议先用小模型 + 较小 epoch 数跑通全流程，再按时间预算扩大规模；
  `torch.set_num_threads()` 默认按物理核数（11）设置线程数，可按需调整。
- 数据集来源：CIFAR-10 官方数据集，经
  `uoft-cs/cifar10` 镜像获取并转换为 `cifar-10-batches-py` 格式。
