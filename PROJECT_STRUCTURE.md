# DACI项目结构说明 / DACI Project Structure Guide

[中文](#中文说明) | [English](#english)

---

## 中文说明

### 目录组织

本项目按功能模块组织，便于研究人员快速定位所需代码和数据：

#### 1. `configs/` - 模型配置
包含三个检测模型的配置文件：
- `manchu_faster_rcnn.yml` - Faster R-CNN R50-vd FPN配置
- `manchu_ppyoloe.yml` - PP-YOLOE+ medium配置
- `manchu_rtdetr.yml` - RT-DETR配置

#### 2. `dataset/manchu/` - 数据集
- `JPEGImages/` - 754张原始图像
- `Annotations/` - VOC格式的XML标注文件
- `train_list.txt` - 训练集图像列表（670张）
- `val_list.txt` - 验证集图像列表（84张）
- `labels.txt` - 类别名称（3类）
- `infer_labels.json` - 推理用类别映射

#### 3. `models/` - 预训练模型
```
models/
├── faster_rcnn/best_model/model.pdparams    (~159MB)
├── ppyoloe/best_model/model.pdparams        (~90MB)
└── rtdetr/best_model/model.pdparams         (~164MB)
```

#### 4. `scripts/` - 核心脚本（按功能分类）

##### 4.1 `scripts/training/` - 训练脚本
- `train_faster_rcnn.sh` - 训练Faster R-CNN
- `train_ppyoloe.sh` - 训练PP-YOLOE+
- `train_rtdetr.sh` - 训练RT-DETR

##### 4.2 `scripts/inference/` - 推理脚本
- `my_infer.py` - **通用推理接口**（支持单图/文件夹，推荐使用）
- `manchu_rtdetr_inference.py` - RT-DETR专用推理
- `custom_voc_eval.py` - 自定义VOC评估工具

##### 4.3 `scripts/evaluation/` - 评估脚本
- `manchu_benchmark.py` - **三模型基准测试对比**
- `manchu_per_class_eval.py` - 分类别详细评估
- `manchu_training_curves.py` - 训练曲线可视化

##### 4.4 `scripts/analysis/` - MASI分析脚本
- `manchu_masi_three_detectors.py` - **三模型MASI综合分析（核心）**
- `manchu_entropy_weight.py` - 熵权法权重计算
- `manchu_per_village_visual.py` - 村落级检测可视化
- `manchu_rtdetr_masi.py` - RT-DETR单模型MASI分析
- `manchu_sensitivity.py` - 敏感性分析（6种权重方案）
- `manchu_spatial.py` - 空间分析（Moran's I）
- `manchu_analysis.py` - 综合统计分析

##### 4.5 `scripts/visualization/` - 可视化脚本
- `manchu_daci_framework.py` - **生成DACI框架示意图**
- `manchu_fig1_framework.py` - 生成论文图1
- `manchu_qualitative_compare.py` - **三模型定性对比图**
- `manchu_framework_diagram.py` - 框架流程图
- `manchu_hetu_comparison.py` - 赫图阿拉多模型对比
- `manchu_hetuala_visual_check.py` - 赫图阿拉视觉检查
- `manchu_statistics.py` - 统计图表生成

##### 4.6 `scripts/utils/` - 工具脚本
- `split_dataset.py` - 数据集划分工具

#### 5. `analysis_output/` - 分析结果
包含所有分析脚本的输出结果：
- `benchmark/` - 基准测试日志
- `[村落名称]/` - 各村落的检测可视化结果
- MASI分析表格、雷达图、空间分布图等

#### 6. `paper/` - 论文相关
- `main.tex` - 论文LaTeX源文件
- `main.pdf` - 编译后的论文PDF
- `references.bib` - 参考文献
- `figures/` - 论文中所有图表（34个）

#### 7. `tools/` - PaddleDetection工具
- `train.py` - 训练工具
- `eval.py` - 评估工具
- `infer.py` - 推理工具
- `export_model.py` - 模型导出工具

---

### 典型工作流程

#### 场景1：使用预训练模型进行推理
```bash
# 1. 使用通用推理接口（推荐）
python scripts/inference/my_infer.py

# 2. 或使用PaddleDetection CLI
python tools/infer.py -c configs/manchu_faster_rcnn.yml \
  -o weights=models/faster_rcnn/best_model/model.pdparams \
  --infer_dir your_images/
```

#### 场景2：评估模型性能
```bash
# 1. 在验证集上评估
python tools/eval.py -c configs/manchu_faster_rcnn.yml \
  -o weights=models/faster_rcnn/best_model/model.pdparams

# 2. 三模型基准对比
python scripts/evaluation/manchu_benchmark.py

# 3. 分类别详细评估
python scripts/evaluation/manchu_per_class_eval.py
```

#### 场景3：复现论文实验
```bash
# 1. 运行MASI三模型综合分析
python scripts/analysis/manchu_masi_three_detectors.py

# 2. 空间分析
python scripts/analysis/manchu_spatial.py

# 3. 敏感性分析
python scripts/analysis/manchu_sensitivity.py

# 4. 生成论文图表
python scripts/visualization/manchu_daci_framework.py
python scripts/visualization/manchu_qualitative_compare.py
```

#### 场景4：从头训练模型
```bash
# 训练Faster R-CNN
bash scripts/training/train_faster_rcnn.sh

# 训练完成后评估
python tools/eval.py -c configs/manchu_faster_rcnn.yml \
  -o weights=output/manchu_faster_rcnn/best_model.pdparams
```

---

### 脚本依赖关系

#### MASI分析流程
1. `manchu_per_village_visual.py` → 生成每个村落的检测结果JSON
2. `manchu_entropy_weight.py` → 计算熵权
3. `manchu_masi_three_detectors.py` → 综合分析，生成MASI排名
4. `manchu_sensitivity.py` → 敏感性测试
5. `manchu_spatial.py` → 空间相关性分析

#### 模型对比流程
1. `manchu_benchmark.py` → 三模型性能对比
2. `manchu_per_class_eval.py` → 分类别性能
3. `manchu_qualitative_compare.py` → 视觉对比图
4. `manchu_training_curves.py` → 训练曲线对比

---

### 常见问题

**Q: 如何快速开始推理？**
A: 直接运行 `python scripts/inference/my_infer.py`，根据提示输入图像路径。

**Q: 如何复现论文中的MASI分析？**
A: 运行 `python scripts/analysis/manchu_masi_three_detectors.py`，结果会保存在 `analysis_output/` 目录。

**Q: 训练需要多少GPU显存？**
A: Faster R-CNN和RT-DETR推荐10GB+，PP-YOLOE可用8GB。配置文件中batch_size=2。

**Q: 如何只训练特定模型？**
A: 编辑对应的 `.sh` 文件，或直接运行：
```bash
python tools/train.py -c configs/manchu_[model_name].yml
```

---

## English

### Directory Organization

This project is organized by functional modules for quick access to code and data:

#### 1. `configs/` - Model Configurations
Contains configuration files for three detection models:
- `manchu_faster_rcnn.yml` - Faster R-CNN R50-vd FPN config
- `manchu_ppyoloe.yml` - PP-YOLOE+ medium config
- `manchu_rtdetr.yml` - RT-DETR config

#### 2. `dataset/manchu/` - Dataset
- `JPEGImages/` - 754 raw images
- `Annotations/` - VOC format XML annotation files
- `train_list.txt` - Training set image list (670 images)
- `val_list.txt` - Validation set image list (84 images)
- `labels.txt` - Category names (3 classes)
- `infer_labels.json` - Category mapping for inference

#### 3. `models/` - Pre-trained Models
```
models/
├── faster_rcnn/best_model/model.pdparams    (~159MB)
├── ppyoloe/best_model/model.pdparams        (~90MB)
└── rtdetr/best_model/model.pdparams         (~164MB)
```

#### 4. `scripts/` - Core Scripts (Organized by Function)

##### 4.1 `scripts/training/` - Training Scripts
- `train_faster_rcnn.sh` - Train Faster R-CNN
- `train_ppyoloe.sh` - Train PP-YOLOE+
- `train_rtdetr.sh` - Train RT-DETR

##### 4.2 `scripts/inference/` - Inference Scripts
- `my_infer.py` - **Universal inference interface** (supports single image/folder, recommended)
- `manchu_rtdetr_inference.py` - RT-DETR specific inference
- `custom_voc_eval.py` - Custom VOC evaluation tool

##### 4.3 `scripts/evaluation/` - Evaluation Scripts
- `manchu_benchmark.py` - **Three-model benchmark comparison**
- `manchu_per_class_eval.py` - Per-class detailed evaluation
- `manchu_training_curves.py` - Training curve visualization

##### 4.4 `scripts/analysis/` - MASI Analysis Scripts
- `manchu_masi_three_detectors.py` - **Three-model MASI comprehensive analysis (core)**
- `manchu_entropy_weight.py` - Entropy weight method calculation
- `manchu_per_village_visual.py` - Village-level detection visualization
- `manchu_rtdetr_masi.py` - RT-DETR single-model MASI analysis
- `manchu_sensitivity.py` - Sensitivity analysis (6 weighting schemes)
- `manchu_spatial.py` - Spatial analysis (Moran's I)
- `manchu_analysis.py` - Comprehensive statistical analysis

##### 4.5 `scripts/visualization/` - Visualization Scripts
- `manchu_daci_framework.py` - **Generate DACI framework diagram**
- `manchu_fig1_framework.py` - Generate paper Figure 1
- `manchu_qualitative_compare.py` - **Three-model qualitative comparison**
- `manchu_framework_diagram.py` - Framework flowchart
- `manchu_hetu_comparison.py` - Hetuala multi-model comparison
- `manchu_hetuala_visual_check.py` - Hetuala visual check
- `manchu_statistics.py` - Statistical chart generation

##### 4.6 `scripts/utils/` - Utility Scripts
- `split_dataset.py` - Dataset splitting tool

#### 5. `analysis_output/` - Analysis Results
Contains outputs from all analysis scripts:
- `benchmark/` - Benchmark test logs
- `[village_name]/` - Detection visualization results for each village
- MASI analysis tables, radar charts, spatial distribution maps, etc.

#### 6. `paper/` - Paper Related
- `main.tex` - Paper LaTeX source
- `main.pdf` - Compiled paper PDF
- `references.bib` - Bibliography
- `figures/` - All figures in the paper (34 files)

#### 7. `tools/` - PaddleDetection Tools
- `train.py` - Training tool
- `eval.py` - Evaluation tool
- `infer.py` - Inference tool
- `export_model.py` - Model export tool

---

### Typical Workflows

#### Scenario 1: Inference with Pre-trained Models
```bash
# 1. Use universal inference interface (recommended)
python scripts/inference/my_infer.py

# 2. Or use PaddleDetection CLI
python tools/infer.py -c configs/manchu_faster_rcnn.yml \
  -o weights=models/faster_rcnn/best_model/model.pdparams \
  --infer_dir your_images/
```

#### Scenario 2: Evaluate Model Performance
```bash
# 1. Evaluate on validation set
python tools/eval.py -c configs/manchu_faster_rcnn.yml \
  -o weights=models/faster_rcnn/best_model/model.pdparams

# 2. Three-model benchmark comparison
python scripts/evaluation/manchu_benchmark.py

# 3. Per-class detailed evaluation
python scripts/evaluation/manchu_per_class_eval.py
```

#### Scenario 3: Reproduce Paper Experiments
```bash
# 1. Run MASI three-model comprehensive analysis
python scripts/analysis/manchu_masi_three_detectors.py

# 2. Spatial analysis
python scripts/analysis/manchu_spatial.py

# 3. Sensitivity analysis
python scripts/analysis/manchu_sensitivity.py

# 4. Generate paper figures
python scripts/visualization/manchu_daci_framework.py
python scripts/visualization/manchu_qualitative_compare.py
```

#### Scenario 4: Train from Scratch
```bash
# Train Faster R-CNN
bash scripts/training/train_faster_rcnn.sh

# Evaluate after training
python tools/eval.py -c configs/manchu_faster_rcnn.yml \
  -o weights=output/manchu_faster_rcnn/best_model.pdparams
```

---

### Script Dependencies

#### MASI Analysis Pipeline
1. `manchu_per_village_visual.py` → Generate detection JSON for each village
2. `manchu_entropy_weight.py` → Calculate entropy weights
3. `manchu_masi_three_detectors.py` → Comprehensive analysis, generate MASI ranking
4. `manchu_sensitivity.py` → Sensitivity testing
5. `manchu_spatial.py` → Spatial correlation analysis

#### Model Comparison Pipeline
1. `manchu_benchmark.py` → Three-model performance comparison
2. `manchu_per_class_eval.py` → Per-class performance
3. `manchu_qualitative_compare.py` → Visual comparison charts
4. `manchu_training_curves.py` → Training curve comparison

---

### FAQ

**Q: How to quickly start inference?**
A: Run `python scripts/inference/my_infer.py` directly and follow prompts to input image path.

**Q: How to reproduce MASI analysis from the paper?**
A: Run `python scripts/analysis/manchu_masi_three_detectors.py`. Results will be saved in `analysis_output/`.

**Q: How much GPU memory is needed for training?**
A: Faster R-CNN and RT-DETR recommend 10GB+. PP-YOLOE can work with 8GB. Config files use batch_size=2.

**Q: How to train only a specific model?**
A: Edit the corresponding `.sh` file, or run directly:
```bash
python tools/train.py -c configs/manchu_[model_name].yml
```
