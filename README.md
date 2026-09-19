# DACI：检测器无关综合指数复现实验

本仓库是论文 *Detector-Agnostic Composite Index framework: A detector-agnostic multi-detector deep-learning framework for heritage quantification, with validation on Manchu vernacular architecture* 的数值实验参考实现。

仓库当前保持 **Private**，论文正式发表后再转为 Public。`main` 是正式维护分支，承载最新补丁；历史 `master` 分支已删除。已发布的 `v1.0.0`、`v1.0.1`、`v1.0.2` 与 `v1.0.3` tag 保留历史版本，不重写 tag。当前修订版本为 `v1.0.4`，请按该 tag 引用并记录实际 commit。本文中的“发布 checkpoint”指论文参考模型包，不表示仓库或论文已经公开发表。

DACI 不做多模型检测框融合。Faster R-CNN、PP-YOLOE+ 与 RT-DETR 分别作为独立见证者：每个模型独立产生村落特征计数、熵权法（EWM）权重、综合指数和排名，再由 L1、L2、L3 三层协议检查结论是否受权重方案或检测器架构影响。

## 论文实验范围

- 三类检测对象：`detached chimney`、`gable roof`、`ornamental south-facing window`。
- v837 基准：837 张标注图像、3,598 个目标、固定 `670 / 84 / 83` train/val/test 划分（seed 42）。
- 三模型验证集 VOC 11-point mAP、独立测试集 P/R/F1，以及置信度 0.5/0.6/0.7 比较。
- 13 村落的 DACI 分析：EWM、六种权重方案、L1/L2/L3、排名和赫图阿拉遗址--现代村比较。

大体积数据与权重保留在当前百度网盘链接，不提交到 Git。请先阅读 [DATA_DOWNLOAD.md](DATA_DOWNLOAD.md)，再阅读 [docs/INSTALL.md](docs/INSTALL.md) 与 [docs/REPRODUCE.md](docs/REPRODUCE.md)。当前稿件与可执行配方的已知对齐事项见 [docs/MANUSCRIPT_ALIGNMENT.md](docs/MANUSCRIPT_ALIGNMENT.md)。

## 快速开始

以下命令必须从仓库根目录运行。统一入口是 `python reproduce.py`，而不是历史 `scripts/` 中的脚本。

下面是 GPU 命令。CPU 用户除了改用 `requirements-cpu.txt`，还须在 `check` 中添加 `--device cpu`，并将 `eval`、`test`、`infer` 中的 `--device gpu` 改为 `--device cpu`；`analyse` 和 `verify` 不加载 GPU。

```powershell
# 1. 安装已核验的 GPU 运行时；CPU 使用 requirements-cpu.txt 替代第一行。
python -m pip install -r requirements-gpu.txt
python -m pip install -r requirements.txt

# 2. 下载 DATA_DOWNLOAD.md 中的两个 ZIP 后，规范化解压并检查资产。
python reproduce.py prepare --dataset-zip C:\Downloads\dataset.zip --models-zip C:\Downloads\models.zip
python reproduce.py check --runtime --full-hashes

# 3. 使用发布 checkpoint 重新计算论文检测和 DACI 结果。
python reproduce.py eval --model all --split val --device gpu
python reproduce.py test --model all --device gpu
python reproduce.py infer --model all --device gpu
python reproduce.py analyse --model all

# 4. 仅在上述结果都已生成后，比较发布 checkpoint 结果与论文参考记录。
python reproduce.py verify --mode published
```

CPU 统计重算及全部 708 项数值核验已通过。独立 Windows CPU 环境的依赖安装、运行时导入与三个模型各两图推理也已通过。完整数据集的检测链路验证来自 GPU，CPU 两图检查不代表已经完成 CPU 全量实验，详见 [docs/VALIDATION.md](docs/VALIDATION.md)。

## 两类复现声明

请区分以下两种结果：

1. **发布 checkpoint 参考核验**：使用发布数据、固定清单和发布最佳权重，检查生成指标是否同 `metadata/paper_v837.json` 的论文参考值一致。这是本仓库的主要可核验路径。
2. **从头训练的方法再现**：以固定配置与 `--seed 42` 重训。不同 GPU、内核和随机性可能带来小幅变化，因此不应承诺逐位重复历史 peak checkpoint 或将新模型自动描述为论文发布模型。

## 论文参考结果

| Detector | Validation peak VOC mAP@0.5 | Peak epoch | Test micro F1 at 0.5 |
| --- | ---: | ---: | ---: |
| Faster R-CNN | 91.11% | 51 / 100 | 0.851 |
| PP-YOLOE+ (m) | 91.30% | 244 / 300 | 0.852 |
| RT-DETR (r50vd) | 91.31% | 33 / 100 | 0.849 |

| DACI 层级 | 论文诊断量 | 参考值 | 默认接受阈值 |
| --- | --- | ---: | ---: |
| L1 | 最小 within-detector Kendall tau | 0.590 | >= 0.50 |
| L2 | 最大 EWM 权重差 | 0.036 | <= 0.10 |
| L3 | 最小 EWM-ranking Spearman rho | 0.764 | >= 0.70 |

完整的论文表格映射、阈值消融和赫图阿拉数值见 [REPRODUCIBILITY_CHECKLIST.md](REPRODUCIBILITY_CHECKLIST.md)。

## 统一 CLI

| Command | 作用 |
| --- | --- |
| `check` | 检查仓库、配置、数据与模型；`--runtime` 检查运行时，`--full-hashes` 做完整哈希检查。 |
| `prepare` | 将下载的 ZIP 规范化解压到标准数据和模型路径。 |
| `train` | 重训一个或所有模型；支持 `--dry-run`、`--smoke`、`--resume` 和显式 `--epochs`。 |
| `eval` | 在 `val` 或 `test` 上计算原生 VOC 11-point mAP。 |
| `test` | 在固定测试集上计算模型自身的 P/R/F1 与 0.5/0.6/0.7 阈值消融。 |
| `infer` | 默认对 13 村落与 1 遗址集合推理；可用 `--infer-dir` 指向自有图像目录。 |
| `analyse` | 纯 CPU 统计步骤；严格检查三模型的 42 bbox JSON 与自身 F1 输入后计算 DACI。 |
| `verify` | 对已生成的结果进行论文参考核验；默认 `published`，重训练使用 `--mode retrained`。 |

常用参数：

```text
--dataset PATH / --data PATH    default: dataset/manchu
--models PATH                   default: models
--output PATH                   default: runs/paper
--model frcn|ppyoloe|rtdetr|all
--device cpu|gpu
--weights PATH                  仅配合单一 --model 的自定义 checkpoint
```

## 规范资产路径

`prepare` 后的输入布局：

```text
dataset/manchu/
  JPEGImages/                         # 837 张标注图像
  Annotations/                        # VOC XML
  train_list.txt                       # 670
  val_list.txt                         # 84
  test_list.txt                        # 83
  *_country/                           # 13 villages + Hetu Ala ruins

models/
  faster_rcnn/best_model/model.pdparams
  ppyoloe/best_model/model.pdparams
  rtdetr/best_model/model.pdparams
```

空间分析包含 1,058 张村落图像和 39 张遗址图像，共 1,097 张；它与 837 张标注检测基准用途不同。

默认输出布局：

```text
runs/paper/
  evaluation/<model>/<split>/metrics.json
  test/<model>/per_class_f1.json
  test/<model>/threshold_ablation.json
  bboxes/<model>__<collection>.json
  analysis/
```

重训时建议使用独立输出根，例如 `--output runs/retrain`；其 checkpoint 位于 `runs/retrain/checkpoints/<model>/best_model.pdparams`。把 `--models` 指向 `runs/retrain/checkpoints` 后，后续统一命令可解析这些 checkpoint。

## 文档导航

- [docs/INSTALL.md](docs/INSTALL.md)：Windows/Paddle 环境与安装检查。
- [docs/VALIDATION.md](docs/VALIDATION.md)：实际安装、全量推理、数值核验及短训练/恢复训练的证据与边界。
- [DATA_DOWNLOAD.md](DATA_DOWNLOAD.md)：当前百度网盘链接、SHA-256 与数据包布局。
- [docs/REPRODUCE.md](docs/REPRODUCE.md)：从准备资产到 DACI 核验的完整命令顺序。
- [docs/MANUSCRIPT_ALIGNMENT.md](docs/MANUSCRIPT_ALIGNMENT.md)：当前稿件与可执行配方的已确认对齐项。
- [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)：源码、外部资产、元数据和输出目录约定。
- [REPRODUCIBILITY_CHECKLIST.md](REPRODUCIBILITY_CHECKLIST.md)：逐表复现映射与参考数值。
- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)：研究摘要和实验边界。

## 引用与版本

软件引用信息以 [CITATION.cff](CITATION.cff) 为准，类型为 software，当前修订版本为 `1.0.4`。请使用 `v1.0.4` tag 并同时记录实际使用的 commit；论文正式发表后再补充最终论文引用及 DOI，目前不提供虚构的已发表文章条目。

本仓库的复现接口覆盖论文数值实验所需的代码、配置和元数据，并计划随论文发表开放。框架图与论文排版资产不是本教程的输入，也不影响检测、DACI 计算或数值核验。
