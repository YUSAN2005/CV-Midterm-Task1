# 计算机视觉期中 任务 1: 宠物图像分类 (Oxford-IIIT Pet)

复旦大学计算机视觉期中项目 - 任务 1 代码库。本项目基于 PyTorch 实现了对 Oxford-IIIT Pet 数据集的高精度识别。

本仓库代码经过模块化构建，支持**一键下载数据、一键训练、自动化超参数搜索**，并已全局锁定随机种子 (`seed=19934`)，确保实验结果**可复现**。

## 实验结果

| 模型架构 | 预训练 (ImageNet) | 最佳验证集准确率 (Val Acc) | 核心特性 |
| :--- | :---: | :---: | :--- |
| **Swin-Transformer (Swin-T)** | ✅ | **97.01%** | 全局自注意力机制 |
| **ResNet-34 (Baseline)** | ✅ | **94.84%** | 分层学习率最佳实践 |
| **SE-ResNet-34** | ✅ | 94.70% | 引入 Squeeze-and-Excitation 通道注意力 |
| **ResNet-34 (Ablation)** | ❌ | 19.02% | 预训练消融实验对照组 |

---

## 1. 环境准备

请确保你的电脑配有 NVIDIA 显卡并已安装 CUDA。请在终端（Terminal）中依次执行以下命令：

```bash
# 1. 克隆本仓库
git clone https://github.com/YUSAN2005/CV-Midterm-Task1.git
cd CV-Midterm-Task1

# 2. 创建并激活虚拟环境 (推荐使用 Conda)
conda create -n cv_hw python=3.9 -y
conda activate cv_hw

# 3. 一键安装所有核心依赖 (包含 PyTorch-GPU 及 SwanLab)
pip install -r requirements.txt
```

---

## 2. 复现指南

**数据集说明**：你**不需要**手动下载任何数据！当你第一次运行以下任何一条训练指令时，代码会自动从 torchvision 官方下载 Oxford-IIIT Pet 数据集并解压到 `./data` 目录下。

### Baseline：运行 ResNet-34 (94.84%)
读取 `configs/baseline_config.py` 中的最优分层学习率配置进行训练。
```bash
python main.py --config baseline
```
### 消融实验：无预训练的 ResNet-34 (19.02%)
完全从随机噪声开始训练，论证迁移学习的绝对必要性。
```bash
python main.py --config baseline --no_pretrained --ckpt optimal_ablation_best.pth
```

### 引入注意力机制：运行 SE-ResNet-34 (94.70%)
在最优 Baseline 基础上，末端挂载 SE-Block 注意力机制。
```bash
python main.py --config baseline --attention SE --ckpt optimal_se_best.pth
```

### Transformer架构：运行 Swin-Transformer (97.01%)
基于 Vision Transformer 架构，批次大小已自动优化以防显存溢出。
```bash
python main.py --config vit
```

---

## 3. 进阶玩法：自动化超参数搜索

如果你想亲自体验寻找 94.84% 最优参数的过程，可以运行内置的自动网格搜索脚本。该脚本会自动遍历 16 种（输出层学习率 x 骨干层学习率 x 批次大小 x Epoch）的参数组合，并输出准确率排行榜：

```bash
python main.py --mode search --model resnet34
```
*(注：该过程包含 16 次完整训练，视显卡性能可能需要 1-3 小时)*

---

## 4. 实验日志与可视化

本项目集成了 **SwanLab** 进行实验追踪。在训练过程中，终端会打印出一个带有 `https://swanlab.cn/...` 前缀的链接。点击该链接，即可在网页端实时查看：
- Train Loss / Val Loss 曲线
- Train Acc / Val Acc 曲线
- 硬件（GPU/CPU）实时占用率

---

## 5. 模型权重下载 (Pre-trained Weights)

为方便直接测试，我已将上述四个实验跑出的最优模型权重 (`.pth` 文件) 打包上传。你可以下载后放入 `weights/best/` 目录中使用。

- **网盘链接**: https://drive.google.com/drive/folders/1yxJppv6c99T6phcsvxckmv8gg_gPNFyn?usp=sharing

```bash
# 测试模型准确率的指令示例 (需先下载权重文件)
python main.py --mode eval --config baseline --ckpt baseline_r34_best.pth
```