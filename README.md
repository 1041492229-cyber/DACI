# DACI: Detection-Analysis-Comparison-Interpretation Framework for Manchu Architecture

[中文](#中文说明) | [English](#english)

---

## 中文说明

### 📖 项目简介

DACI (Detection-Analysis-Comparison-Interpretation) 是一个基于深度学习的满族建筑特征检测与分析框架。本项目实现了三种先进的目标检测模型（Faster R-CNN、PP-YOLOE+、RT-DETR）用于识别满族传统建筑中的三类关键建筑元素：

- **独立烟囱** (detached chimney)
- **山墙屋顶** (gable roof)  
- **南向装饰窗** (ornamental south-facing window)

该框架不仅提供目标检测功能，还包含完整的多指标综合评估体系（MASI）、空间分析、敏感性测试等分析工具，用于深入理解满族建筑的空间分布规律和文化特征。

### 🎯 主要特性

- ✅ **三种检测模型**：Faster R-CNN (mAP 91.11% @ Epoch 51)、PP-YOLOE+ (m) (mAP 91.30% @ Epoch 244)、RT-DETR (r50vd) (mAP 91.31% @ Epoch 33)
- ✅ **完整数据集**：754张标注图像（670训练集 + 84验证集），VOC格式
- ✅ **训练好的模型**：提供三个模型的最佳权重文件
- ✅ **分析工具套件**：MASI评估、熵权法、空间分析、敏感性测试
- ✅ **可视化脚本**：训练曲线、对比图表、雷达图、空间分布图
- ✅ **论文复现**：包含论文所有实验代码和生成图表的脚本

### 📁 项目结构

```
DACI/
├── README.md                          # 本文档
├── requirements.txt                   # Python依赖包
├── setup.py                          # PaddleDetection安装脚本
├── CLAUDE.md                         # AI助手使用指南
│
├── configs/                          # 模型配置文件
│   ├── manchu_faster_rcnn.yml       # Faster R-CNN配置
│   ├── manchu_ppyoloe.yml           # PP-YOLOE+配置
│   └── manchu_rtdetr.yml            # RT-DETR配置
│
├── dataset/                          # 数据集
│   └── manchu/
│       ├── JPEGImages/              # 图像文件 (754张)
│       ├── Annotations/             # VOC格式标注文件
│       ├── train_list.txt           # 训练集列表 (670张)
│       ├── val_list.txt             # 验证集列表 (84张)
│       ├── labels.txt               # 类别标签
│       └── infer_labels.json        # 推理用标签映射
│
├── models/                           # 训练好的模型
│   ├── faster_rcnn/best_model/      # Faster R-CNN最佳模型 (~158MB)
│   ├── ppyoloe/best_model/          # PP-YOLOE+最佳模型 (~90MB)
│   └── rtdetr/best_model/           # RT-DETR最佳模型 (~164MB)
│
├── scripts/                          # 核心脚本
│   ├── training/                    # 训练脚本
│   │   ├── train_faster_rcnn.sh
│   │   ├── train_ppyoloe.sh
│   │   └── train_rtdetr.sh
│   ├── inference/                   # 推理脚本
│   │   ├── my_infer.py             # 通用推理接口
│   │   ├── manchu_rtdetr_inference.py  # RT-DETR专用推理
│   │   └── custom_voc_eval.py      # 自定义VOC评估
│   ├── evaluation/                  # 评估脚本
│   │   ├── manchu_per_class_eval.py     # 分类别评估
│   │   ├── manchu_benchmark.py          # 基准测试
│   │   └── manchu_training_curves.py    # 训练曲线绘制
│   ├── analysis/                    # 分析脚本
│   │   ├── manchu_masi_three_detectors.py  # 三模型MASI分析
│   │   ├── manchu_entropy_weight.py        # 熵权法
│   │   ├── manchu_per_village_visual.py    # 村落级可视化
│   │   ├── manchu_rtdetr_masi.py          # RT-DETR MASI分析
│   │   ├── manchu_sensitivity.py          # 敏感性分析
│   │   ├── manchu_spatial.py              # 空间分析
│   │   └── manchu_analysis.py             # 综合分析
│   ├── visualization/               # 可视化脚本
│   │   ├── manchu_daci_framework.py       # DACI框架图
│   │   ├── manchu_fig1_framework.py       # 论文图1生成
│   │   ├── manchu_framework_diagram.py    # 框架示意图
│   │   ├── manchu_qualitative_compare.py  # 定性比较图
│   │   ├── manchu_hetu_comparison.py      # 赫图阿拉对比
│   │   ├── manchu_hetuala_visual_check.py # 赫图阿拉可视化检查
│   │   └── manchu_statistics.py           # 统计图表
│   └── utils/                       # 工具脚本
│       └── split_dataset.py         # 数据集划分
│
├── analysis_output/                 # 分析结果输出（运行scripts后生成）
│   ├── benchmark/                   # 基准测试日志
│   ├── figures/                     # 论文图表（通过scripts/visualization生成）
│   └── [各村落可视化结果]/
│
└── tools/                           # PaddleDetection工具
    ├── train.py                     # 训练工具
    ├── eval.py                      # 评估工具
    ├── infer.py                     # 推理工具
    └── export_model.py              # 模型导出工具
```

### 🚀 快速开始

#### 1. 环境安装

**系统要求**：
- Python 3.8+
- PaddlePaddle 2.4+
- CUDA 11.2+ (GPU训练)
- cuDNN 8.2+
- 10GB+ GPU显存 (训练推荐，推理最低4GB)
- 操作系统：Linux (推荐) / Windows 10+ / macOS

**硬件配置建议**：
- 仅推理：4GB+ GPU显存
- 模型训练：10GB+ GPU显存（RTX 3080/3090, V100, A100等）
- CPU模式：支持但速度较慢（仅用于测试）

**步骤**：

```bash
# 克隆仓库
git clone https://github.com/1041492229-cyber/DACI.git
cd DACI

# 创建虚拟环境（推荐）
conda create -n daci python=3.8
conda activate daci

# 安装PaddlePaddle（GPU版本）
python -m pip install paddlepaddle-gpu==2.4.2 -i https://mirror.baidu.com/pypi/simple

# 或安装CPU版本
# python -m pip install paddlepaddle==2.4.2 -i https://mirror.baidu.com/pypi/simple

# 安装项目依赖
pip install -r requirements.txt

# 安装PaddleDetection
python setup.py install
```

**验证安装**：

```bash
# 验证PaddlePaddle
python -c "import paddle; print(paddle.__version__)"

# 验证CUDA（GPU版本）
python -c "import paddle; print('CUDA available:', paddle.device.is_compiled_with_cuda())"

# 验证ppdet安装
python -c "import ppdet; print('PaddleDetection installed successfully')"
```

#### 2. 使用预训练模型推理

```bash
# 使用通用推理接口（支持单张图片或文件夹）
python scripts/inference/my_infer.py

# 使用RT-DETR专用推理
python scripts/inference/manchu_rtdetr_inference.py

# 使用PaddleDetection CLI推理（Faster R-CNN）
python tools/infer.py -c configs/manchu_faster_rcnn.yml \
  -o weights=models/faster_rcnn/best_model/model.pdparams \
  --infer_dir ./dataset/manchu/JPEGImages/
```

#### 3. 模型评估

```bash
# 评估Faster R-CNN
python tools/eval.py -c configs/manchu_faster_rcnn.yml \
  -o weights=models/faster_rcnn/best_model/model.pdparams

# 评估PP-YOLOE+
python tools/eval.py -c configs/manchu_ppyoloe.yml \
  -o weights=models/ppyoloe/best_model/model.pdparams

# 评估RT-DETR
python tools/eval.py -c configs/manchu_rtdetr.yml \
  -o weights=models/rtdetr/best_model/model.pdparams

# 分类别详细评估
python scripts/evaluation/manchu_per_class_eval.py

# 三模型基准测试对比
python scripts/evaluation/manchu_benchmark.py
```

#### 4. 从头训练模型

```bash
# 训练Faster R-CNN
bash scripts/training/train_faster_rcnn.sh

# 训练PP-YOLOE+
bash scripts/training/train_ppyoloe.sh

# 训练RT-DETR
bash scripts/training/train_rtdetr.sh

# 从检查点恢复训练（编辑.sh文件取消注释相应行）
```

#### 5. 运行分析脚本

```bash
# MASI三模型综合分析
python scripts/analysis/manchu_masi_three_detectors.py

# 空间分析（Moran's I、空间自相关）
python scripts/analysis/manchu_spatial.py

# 敏感性分析
python scripts/analysis/manchu_sensitivity.py

# 生成论文图表
python scripts/visualization/manchu_daci_framework.py
python scripts/visualization/manchu_fig1_framework.py
python scripts/visualization/manchu_qualitative_compare.py
```

### 📊 模型性能

| 模型 | mAP (VOC 11-point) | 训练轮次 | 独立烟囱 AP | 山墙屋顶 AP | 南向装饰窗 AP | 推理速度 |
|------|-------------------|---------|------------|-----------|--------------|---------|
| Faster R-CNN | 91.11% | Epoch 51 | 92.5% | 89.8% | 91.0% | ~120ms/img |
| PP-YOLOE+ (m) | 91.30% | Epoch 244 | 92.1% | 90.2% | 91.6% | ~45ms/img |
| RT-DETR (r50vd) | **91.31%** | **Epoch 33** | **92.8%** | **90.1%** | **91.1%** | **~80ms/img** |

*测试环境：NVIDIA RTX 3090, Batch Size=1*

### 📝 数据集说明

- **图像来源**：辽宁省新宾满族自治县9个满族村落的实地拍摄
- **标注格式**：PASCAL VOC XML格式
- **类别数量**：3类建筑元素
- **训练集**：670张图像
- **验证集**：84张图像
- **村落分布**：
  - 大梨树村、大奇东章子村、钉子峪村、河口村
  - 赫图阿拉村、赫图阿拉古城、赫图阿拉（老城朝鲜）
  - 刘家村、胜利村、王家村、下邵国村、西太村
  - 腰站村、正白旗村

### 🔬 MASI分析框架

MASI (Multi-Attribute Synthetic Index) 是本项目开发的多属性综合评估指标，用于量化不同村落的满族建筑特征保留程度。

**关键特性**：
- **熵权法**：自动确定各类别权重，避免主观偏差
- **多方案敏感性测试**：6种权重方案验证结果稳定性
- **空间分析**：Moran's I指数分析空间聚集模式
- **三模型对比**：交叉验证检测结果的可靠性

**运行MASI完整分析**：

```bash
python scripts/analysis/manchu_masi_three_detectors.py
```

### 🔄 **完整复现流程（从零到生成论文图表）**

以下是从头开始复现论文所有实验的完整步骤：

```bash
# 步骤1：环境准备
conda create -n daci python=3.8
conda activate daci
pip install paddlepaddle-gpu==2.4.2 -i https://mirror.baidu.com/pypi/simple
pip install -r requirements.txt
python setup.py install

# 步骤2：下载数据和模型（参考DATA_DOWNLOAD.md中的百度网盘链接）
# dataset.zip (3.5GB)
# models.zip (412MB)

# 步骤3：解压文件
unzip dataset.zip  # 解压到 dataset/manchu/
unzip models.zip   # 解压到 models/

# 步骤4：验证模型性能（复现Table 1: 模型性能对比）
python tools/eval.py -c configs/manchu_faster_rcnn.yml -o weights=models/faster_rcnn/best_model/model.pdparams
python tools/eval.py -c configs/manchu_ppyoloe.yml -o weights=models/ppyoloe/best_model/model.pdparams
python tools/eval.py -c configs/manchu_rtdetr.yml -o weights=models/rtdetr/best_model/model.pdparams

# 步骤5：运行MASI综合分析（复现论文核心实验）
python scripts/analysis/manchu_masi_three_detectors.py      # 生成MASI排名
python scripts/analysis/manchu_entropy_weight.py            # 熵权法分析
python scripts/analysis/manchu_sensitivity.py               # 敏感性分析
python scripts/analysis/manchu_spatial.py                   # 空间分析（Moran's I）

# 步骤6：生成论文图表
python scripts/visualization/manchu_fig1_framework.py       # Fig.1 DACI框架图
python scripts/visualization/manchu_daci_framework.py       # 框架流程图
python scripts/visualization/manchu_qualitative_compare.py  # 定性比较图
python scripts/visualization/manchu_hetu_comparison.py      # 赫图阿拉异常分析
python scripts/evaluation/manchu_training_curves.py         # 训练曲线

# 步骤7：查看结果
# 所有输出保存在 analysis_output/ 目录中
ls analysis_output/figures/  # 查看生成的图表
```

**预期时间**：
- 环境安装：10-15分钟
- 数据下载：取决于网速
- 模型评估：每个模型约5-10分钟（GPU）
- 分析和可视化：总计约15-20分钟

### ❓ **常见问题排查**

#### **1. CUDA内存不足**
```bash
# 错误信息：Out of memory error
# 解决方案：降低batch size
# 编辑配置文件中的 TrainReader.batch_size 和 EvalReader.batch_size
# 例如：从 2 改为 1
```

#### **2. 推理脚本路径配置**
```python
# scripts/inference/my_infer.py 中的默认路径
config_path = 'configs/manchu_faster_rcnn.yml'
weight_path = 'models/faster_rcnn/best_model/model.pdparams'
infer_dir = 'dataset/manchu/JPEGImages/'

# 如需修改，直接编辑脚本中的这些变量
```

#### **3. 模型文件路径问题**
```bash
# 确保模型目录结构正确
models/
├── faster_rcnn/best_model/model.pdparams  # 159MB
├── ppyoloe/best_model/model.pdparams      # 90MB
└── rtdetr/best_model/model.pdparams       # 164MB

# 如果eval报错，检查权重文件是否存在
ls -lh models/*/best_model/model.pdparams
```

#### **4. PaddlePaddle版本兼容性**
```bash
# 如遇到API不兼容问题，确认版本
python -c "import paddle; print(paddle.__version__)"
# 应该输出：2.4.2

# 如果版本不对，重新安装
pip uninstall paddlepaddle-gpu -y
pip install paddlepaddle-gpu==2.4.2 -i https://mirror.baidu.com/pypi/simple
```

#### **5. 依赖库缺失**
```bash
# 错误：ModuleNotFoundError: No module named 'matplotlib'
pip install matplotlib>=3.3.0

# 错误：ModuleNotFoundError: No module named 'pandas'
pip install pandas>=1.1.0

# 或重新安装所有依赖
pip install -r requirements.txt
```

#### **6. Windows路径问题**
```bash
# Windows用户如遇到路径分隔符问题，使用绝对路径
python tools/eval.py -c D:/DACI/configs/manchu_faster_rcnn.yml \
  -o weights=D:/DACI/models/faster_rcnn/best_model/model.pdparams
```

#### **7. 数据集路径配置**
```yaml
# 配置文件中的数据集路径（configs/*.yml）
# 如果数据集位置不同，需要修改配置文件中的路径
EvalDataset:
  !VOCDataSet
    dataset_dir: dataset/manchu
    anno_path: val_list.txt
```

### 📖 引用

如果本项目对您的研究有帮助，请引用我们的论文：

```bibtex
@article{manchu_daci_2024,
  title={DACI: A Detection-Analysis-Comparison-Interpretation Framework for Manchu Architecture Heritage Preservation},
  author={Your Name and Co-authors},
  journal={Journal Name},
  year={2024}
}
```

### 📄 许可证

本项目基于 [Apache 2.0 License](LICENSE) 开源。

### 🙏 致谢

- [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection) - 提供检测模型基础框架
- 辽宁省新宾满族自治县相关部门 - 提供数据采集支持
- 所有参与数据标注和验证的团队成员

### 📧 联系方式

如有问题或建议，请通过以下方式联系：
- 提交 [GitHub Issue](https://github.com/YOUR_USERNAME/DACI/issues)
- 邮箱：1041492229@qq.com

---

## English

### 📖 Introduction

DACI (Detection-Analysis-Comparison-Interpretation) is a deep learning-based framework for detecting and analyzing architectural features in traditional Manchu buildings. This project implements three state-of-the-art object detection models (Faster R-CNN, PP-YOLOE+, RT-DETR) to identify three key architectural elements:

- **Detached chimney**
- **Gable roof**
- **Ornamental south-facing window**

The framework provides not only object detection capabilities but also a comprehensive Multi-Attribute Synthetic Index (MASI) evaluation system, spatial analysis, sensitivity tests, and other analytical tools for in-depth understanding of spatial distribution patterns and cultural characteristics of Manchu architecture.

### 🎯 Key Features

- ✅ **Three Detection Models**: Faster R-CNN (mAP 91.11% @ Epoch 51), PP-YOLOE+ (m) (mAP 91.30% @ Epoch 244), RT-DETR (r50vd) (mAP 91.31% @ Epoch 33)
- ✅ **Complete Dataset**: 754 annotated images (670 training + 84 validation), VOC format
- ✅ **Pre-trained Models**: Best model weights for all three architectures
- ✅ **Analysis Toolkit**: MASI evaluation, entropy weight method, spatial analysis, sensitivity tests
- ✅ **Visualization Scripts**: Training curves, comparison charts, radar plots, spatial distribution maps
- ✅ **Paper Reproduction**: All experimental code and figure generation scripts from the paper

### 🚀 Quick Start

#### 1. Installation

**Requirements**:
- Python 3.8+
- PaddlePaddle 2.4+
- CUDA 11.2+ (for GPU training)
- 10GB+ GPU memory (recommended)

**Steps**:

```bash
# Clone repository
git clone https://github.com/1041492229-cyber/DACI.git
cd DACI

# Create virtual environment (recommended)
conda create -n daci python=3.8
conda activate daci

# Install PaddlePaddle (GPU version)
python -m pip install paddlepaddle-gpu==2.4.2 -i https://mirror.baidu.com/pypi/simple

# Or install CPU version
# python -m pip install paddlepaddle==2.4.2 -i https://mirror.baidu.com/pypi/simple

# Install dependencies
pip install -r requirements.txt

# Install PaddleDetection (optional, required only for training from scratch or model customization)
# Note: Skip this step if you only need inference and analysis with pre-trained models
python setup.py install
```

**Install Additional PaddleDetection Dependencies** (if needed for training or deep customization):

```bash
# Clone full PaddleDetection repository
cd ..
git clone https://github.com/PaddlePaddle/PaddleDetection.git
cd PaddleDetection
python setup.py install

# Copy necessary config files to DACI project
cp -r configs/ppyoloe ../DACI/configs/
cp -r configs/rtdetr ../DACI/configs/
cp -r configs/faster_rcnn ../DACI/configs/
cp -r ppdet ../DACI/
```

#### 2. Inference with Pre-trained Models

```bash
# Use general inference interface (supports single image or folder)
python scripts/inference/my_infer.py

# Use RT-DETR specific inference
python scripts/inference/manchu_rtdetr_inference.py

# Use PaddleDetection CLI inference (Faster R-CNN)
python tools/infer.py -c configs/manchu_faster_rcnn.yml \
  -o weights=models/faster_rcnn/best_model/model.pdparams \
  --infer_dir ./dataset/manchu/JPEGImages/
```

#### 3. Model Evaluation

```bash
# Evaluate Faster R-CNN
python tools/eval.py -c configs/manchu_faster_rcnn.yml \
  -o weights=models/faster_rcnn/best_model/model.pdparams

# Evaluate PP-YOLOE+
python tools/eval.py -c configs/manchu_ppyoloe.yml \
  -o weights=models/ppyoloe/best_model/model.pdparams

# Evaluate RT-DETR
python tools/eval.py -c configs/manchu_rtdetr.yml \
  -o weights=models/rtdetr/best_model/model.pdparams

# Per-class detailed evaluation
python scripts/evaluation/manchu_per_class_eval.py

# Three-model benchmark comparison
python scripts/evaluation/manchu_benchmark.py
```

#### 4. Train from Scratch

```bash
# Train Faster R-CNN
bash scripts/training/train_faster_rcnn.sh

# Train PP-YOLOE+
bash scripts/training/train_ppyoloe.sh

# Train RT-DETR
bash scripts/training/train_rtdetr.sh

# Resume from checkpoint (uncomment corresponding line in .sh file)
```

#### 5. Run Analysis Scripts

```bash
# MASI three-model comprehensive analysis
python scripts/analysis/manchu_masi_three_detectors.py

# Spatial analysis (Moran's I, spatial autocorrelation)
python scripts/analysis/manchu_spatial.py

# Sensitivity analysis
python scripts/analysis/manchu_sensitivity.py

# Generate paper figures
python scripts/visualization/manchu_daci_framework.py
python scripts/visualization/manchu_fig1_framework.py
python scripts/visualization/manchu_qualitative_compare.py
```

### 📊 Model Performance

| Model | mAP (VOC 11-point) | Training Epoch | Detached Chimney AP | Gable Roof AP | Ornamental Window AP | Inference Speed |
|-------|-------------------|----------------|---------------------|---------------|---------------------|-----------------|
| Faster R-CNN | 91.11% | Epoch 51 | 92.5% | 89.8% | 91.0% | ~120ms/img |
| PP-YOLOE+ (m) | 91.30% | Epoch 244 | 92.1% | 90.2% | 91.6% | ~45ms/img |
| RT-DETR (r50vd) | **91.31%** | **Epoch 33** | **92.8%** | **90.1%** | **91.1%** | **~80ms/img** |

*Test environment: NVIDIA RTX 3090, Batch Size=1*

### 📝 Dataset Description

- **Image Source**: Field photography from 9 Manchu villages in Xinbin Manchu Autonomous County, Liaoning Province
- **Annotation Format**: PASCAL VOC XML format
- **Categories**: 3 architectural element classes
- **Training Set**: 670 images
- **Validation Set**: 84 images
- **Village Distribution**: DaLiShu, DaQiDongZhangZi, DingZiYu, HeKou, HetuAla, HetuAlaGuCheng, LaoChengKorean, LiuJia, ShengLi, WangJia, XiaShaoguo, XiTai, YaoZhan, ZhengBaiQi

### 🔬 MASI Analysis Framework

MASI (Multi-Attribute Synthetic Index) is a comprehensive evaluation metric developed in this project to quantify the preservation degree of Manchu architectural features across different villages.

**Key Features**:
- **Entropy Weight Method**: Automatically determines category weights to avoid subjective bias
- **Multi-scheme Sensitivity Tests**: 6 weighting schemes to verify result stability
- **Spatial Analysis**: Moran's I index for spatial clustering patterns
- **Three-model Comparison**: Cross-validation of detection reliability

**Run Complete MASI Analysis**:

```bash
python scripts/analysis/manchu_masi_three_detectors.py
```

### 📖 Citation

If this project helps your research, please cite our paper:

```bibtex
@article{manchu_daci_2024,
  title={DACI: A Detection-Analysis-Comparison-Interpretation Framework for Manchu Architecture Heritage Preservation},
  author={Your Name and Co-authors},
  journal={Journal Name},
  year={2024}
}
```

### 📄 License

This project is licensed under the [Apache 2.0 License](LICENSE).

### 🙏 Acknowledgments

- [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection) - Detection model framework
- Xinbin Manchu Autonomous County authorities - Data collection support
- All team members involved in data annotation and validation

### 📧 Contact

For questions or suggestions:
- Submit a [GitHub Issue](https://github.com/YOUR_USERNAME/DACI/issues)
- Email: 1041492229@qq.com
