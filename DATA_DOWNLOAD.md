# 数据和模型下载说明 / Data and Model Download Instructions

[中文](#中文说明) | [English](#english)

---

## 中文说明

完整数据集和预训练模型请从以下链接下载：

### 📦 数据集 (3.5GB)

**包含内容**:
- 754张满族建筑图像 (JPEGImages/)
- VOC格式标注文件 (Annotations/)
- 训练/验证集划分文件 (train_list.txt, val_list.txt)
- 类别标签文件 (labels.txt, infer_labels.json)

**下载链接**:
- 🔗 百度网盘: [dataset.zip](https://pan.baidu.com/s/1jz9WLAvoZHW-iCcOpKoLzQ?pwd=cc7i) (提取码: cc7i)
- 🔗 Google Drive: [待添加]
- 🔗 Zenodo: [待添加] (推荐 - 有永久DOI)

### 🤖 预训练模型 (412MB)

**包含模型**:
1. **Faster R-CNN** (159MB) - mAP 91.11% @ Epoch 51
2. **PP-YOLOE+ (m)** (90MB) - mAP 91.30% @ Epoch 244
3. **RT-DETR (r50vd)** (164MB) - mAP 91.31% @ Epoch 33

**下载链接**:
- 🔗 百度网盘: [models.zip](https://pan.baidu.com/s/1D6gJhHjKKE-_466K89XmPQ?pwd=ptxx) (提取码: ptxx)
- 🔗 Google Drive: [待添加]
- 🔗 GitHub Release: [待添加]

---

## 📊 复现实验结果

所有论文中的分析结果（MASI分析图表、村落检测可视化、统计图表等）都可以通过运行 `scripts/` 目录中的代码完全复现：

```bash
# MASI三模型综合分析
python scripts/analysis/manchu_masi_three_detectors.py

# 空间分析
python scripts/analysis/manchu_spatial.py

# 敏感性分析
python scripts/analysis/manchu_sensitivity.py

# 生成论文图表
python scripts/visualization/manchu_daci_framework.py
python scripts/visualization/manchu_fig1_framework.py
python scripts/visualization/manchu_qualitative_compare.py
```

运行后，所有结果将生成在 `analysis_output/` 目录中。

---

## 📁 安装步骤

### 1. 克隆代码仓库

```bash
git clone https://github.com/1041492229-cyber/DACI.git
cd DACI
```

### 2. 下载并解压数据集

```bash
# 下载 dataset.zip 后解压
unzip dataset.zip
# 确保目录结构为: dataset/manchu/JPEGImages/, dataset/manchu/Annotations/
```

### 3. 下载并解压模型

```bash
# 下载 models.zip 后解压
unzip models.zip
# 确保目录结构为:
# models/faster_rcnn/best_model/model.pdparams
# models/ppyoloe/best_model/model.pdparams
# models/rtdetr/best_model/model.pdparams
```

### 4. 安装依赖

```bash
# 安装PaddlePaddle (GPU版本)
pip install paddlepaddle-gpu==2.4.2

# 安装项目依赖
pip install -r requirements.txt

# 安装PaddleDetection
python setup.py install
```

### 5. 验证安装

```bash
# 测试推理
python scripts/inference/my_infer.py

# 评估模型
python tools/eval.py -c configs/manchu_faster_rcnn.yml \
  -o weights=models/faster_rcnn/best_model/model.pdparams
```

---

## 📂 完整目录结构

解压所有文件后，项目目录应该是：

```
DACI/
├── configs/                     # 模型配置文件
├── dataset/                     # 数据集（需下载）
│   └── manchu/
│       ├── JPEGImages/          # 754张图像
│       ├── Annotations/         # VOC标注
│       ├── train_list.txt
│       ├── val_list.txt
│       └── labels.txt
├── models/                      # 预训练模型（需下载）
│   ├── faster_rcnn/best_model/
│   ├── ppyoloe/best_model/
│   └── rtdetr/best_model/
├── scripts/                     # 分析脚本
├── tools/                       # PaddleDetection工具
├── paper/                       # 论文文件
├── analysis_output/             # 分析结果（可选下载）
├── README.md
├── requirements.txt
└── setup.py
```

---

## 📮 打包文件清单

如需自行打包或验证文件完整性：

### dataset.zip (3.5GB)
```bash
dataset/
└── manchu/
    ├── JPEGImages/              # 754张图像
    ├── Annotations/             # 754个XML文件
    ├── train_list.txt
    ├── val_list.txt
    ├── labels.txt
    ├── infer_labels.json
    └── classes.txt
```

### models.zip (412MB)
```bash
models/
├── faster_rcnn/
│   └── best_model/
│       └── model.pdparams      # 159MB
├── ppyoloe/
│   └── best_model/
│       └── model.pdparams      # 90MB
└── rtdetr/
    └── best_model/
        └── model.pdparams      # 164MB
```

### analysis_output.zip (13GB，可选)
```bash
analysis_output/
├── benchmark/
├── FRCN/
├── PP-YOLOE_MASI/
├── RT-DETR_MASI/
└── [14个村落目录]/
```

---

## ❓ 常见问题

**Q: 文件太大，下载失败怎么办？**
A: 建议使用支持断点续传的下载工具，如：
- 百度网盘客户端
- aria2c (命令行)
- Internet Download Manager (IDM)

**Q: 只想尝试模型，必须下载数据集吗？**
A: 不是必须的。您可以：
1. 只下载模型文件
2. 使用自己的图像进行推理
3. 参考 `scripts/inference/my_infer.py` 使用示例

**Q: 验证文件完整性？**
A: 下载完成后检查文件大小：
- dataset.zip: ~3.5GB
- models.zip: ~412MB
- 解压后检查文件数量是否匹配

**Q: 下载链接在哪里？**
A: 请查看GitHub仓库的 [Releases](https://github.com/1041492229-cyber/DACI/releases) 页面，或联系作者 1041492229@qq.com 获取最新下载链接。

---

## English

Complete dataset and pre-trained models can be downloaded from the following links:

### 📦 Dataset (3.5GB)

**Contents**:
- 754 Manchu architecture images (JPEGImages/)
- VOC format annotation files (Annotations/)
- Train/validation split files (train_list.txt, val_list.txt)
- Category label files (labels.txt, infer_labels.json)

**Download Links**:
- 🔗 Baidu Netdisk: [dataset.zip](https://pan.baidu.com/s/1jz9WLAvoZHW-iCcOpKoLzQ?pwd=cc7i) (Password: cc7i)
- 🔗 Google Drive: [TBA]
- 🔗 Zenodo: [TBA] (Recommended - permanent DOI)

### 🤖 Pre-trained Models (412MB)

**Models Included**:
1. **Faster R-CNN** (159MB) - mAP 91.11% @ Epoch 51
2. **PP-YOLOE+ (m)** (90MB) - mAP 91.30% @ Epoch 244
3. **RT-DETR (r50vd)** (164MB) - mAP 91.31% @ Epoch 33

**Download Links**:
- 🔗 Baidu Netdisk: [models.zip](https://pan.baidu.com/s/1D6gJhHjKKE-_466K89XmPQ?pwd=ptxx) (Password: ptxx)
- 🔗 Google Drive: [TBA]
- 🔗 GitHub Release: [TBA]

---

## 📊 Reproducing Experimental Results

All analysis results in the paper (MASI analysis charts, village detection visualizations, statistical plots, etc.) can be fully reproduced by running the code in the `scripts/` directory:

```bash
# MASI three-detector comprehensive analysis
python scripts/analysis/manchu_masi_three_detectors.py

# Spatial analysis
python scripts/analysis/manchu_spatial.py

# Sensitivity analysis
python scripts/analysis/manchu_sensitivity.py

# Generate paper figures
python scripts/visualization/manchu_daci_framework.py
python scripts/visualization/manchu_fig1_framework.py
python scripts/visualization/manchu_qualitative_compare.py
```

After running, all results will be generated in the `analysis_output/` directory.

---

## 📁 Installation Steps

### 1. Clone Repository

```bash
git clone https://github.com/1041492229-cyber/DACI.git
cd DACI
```

### 2. Download and Extract Dataset

```bash
# After downloading dataset.zip
unzip dataset.zip
# Ensure structure: dataset/manchu/JPEGImages/, dataset/manchu/Annotations/
```

### 3. Download and Extract Models

```bash
# After downloading models.zip
unzip models.zip
# Ensure structure:
# models/faster_rcnn/best_model/model.pdparams
# models/ppyoloe/best_model/model.pdparams
# models/rtdetr/best_model/model.pdparams
```

### 4. Install Dependencies

```bash
# Install PaddlePaddle (GPU version)
pip install paddlepaddle-gpu==2.4.2

# Install project dependencies
pip install -r requirements.txt

# Install PaddleDetection
python setup.py install
```

### 5. Verify Installation

```bash
# Test inference
python scripts/inference/my_infer.py

# Evaluate model
python tools/eval.py -c configs/manchu_faster_rcnn.yml \
  -o weights=models/faster_rcnn/best_model/model.pdparams
```

---

## 📮 Contact

For download links or questions:
- Email: 1041492229@qq.com
- GitHub Issues: https://github.com/1041492229-cyber/DACI/issues
