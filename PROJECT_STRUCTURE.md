# 项目结构与资产约定

本页定义论文复现所使用的目录契约。请从仓库根目录调用 `python reproduce.py`；不需要把数据、权重或结果复制到 `scripts/` 子目录。

## 顶层结构

```text
DACI-repro/
  reproduce.py                         # 统一论文复现 CLI
  daci/                                # CLI 使用的检测、评估、分析实现
  configs/                             # 已固定的 Faster R-CNN、PP-YOLOE+、RT-DETR YAML 及基础配置
  metadata/                            # 论文参考值、资产清单和数据集清单
  docs/                                # 安装与端到端教程
  tests/                               # CLI 和实验逻辑的回归测试

  ppdet/                               # 本项目所需的 PaddleDetection 实现
  tools/                               # PaddleDetection 底层训练/评估入口
  scripts/                             # 历史脚本；不作为统一复现教程的运行入口

  dataset/                             # prepare 后生成，未提交大文件
  models/                              # prepare 后生成，未提交大文件
  runs/                                # CLI 生成的评估、测试、推理和分析结果

  README.md
  DATA_DOWNLOAD.md
  REPRODUCIBILITY_CHECKLIST.md
  requirements.txt
```

## 代码与配置

### `reproduce.py`

面向论文复现的单一入口，提供：

```text
check | prepare | train | eval | test | infer | analyse | verify
```

它负责将数据、权重、输出目录和模型名称转换为统一路径，并避免依赖历史脚本的当前工作目录。`--data` 是 `--dataset` 的别名；`check --runtime` 和 `check --full-hashes` 分别增加运行时与完整哈希检查。

### `daci/`

包含统一 CLI 调用的研究实现。检测工作器会将模型推理的原始预测保存为结构化 JSON，并为测试集输出模型自身的 F1 与阈值消融结果；DACI 分析只使用这些明确的输入，且是 CPU 统计步骤，不重新加载检测模型。

### `configs/`

包含三个论文模型及其递归依赖的 YAML 配置：

| 模型代号 | 主配置 | 论文中的作用 |
| --- | --- | --- |
| `frcn` | `configs/manchu_faster_rcnn.yml` | 两阶段 Faster R-CNN 见证者。 |
| `ppyoloe` | `configs/manchu_ppyoloe.yml` | 单阶段 anchor-free PP-YOLOE+ 见证者。 |
| `rtdetr` | `configs/manchu_rtdetr.yml` | Transformer RT-DETR 见证者。 |

这些配置使用仓库内已提供的基础配置。不要为论文复现从上游最新版 PaddleDetection 复制配置，因为上游默认值可能已经改变。

### `metadata/`

元数据将实验输入和论文参考数值显式化：

| 文件 | 内容 |
| --- | --- |
| `metadata/paper_v837.json` | v837 论文的参考指标、DACI 阈值和结果。 |
| `metadata/assets.json` | 数据集与模型压缩包、关键模型文件的哈希和布局信息。 |
| `metadata/dataset_manifest.json` | 固定 split、文件清单和数据集统计。 |

`prepare` 与 `check` 使用这些文件核对实验资产；在评估、测试、推理与分析均完成后，`verify` 使用它们核对生成结果。它们不是训练输入的替代品。

## 外部资产结构

### `dataset/manchu/`

```text
dataset/manchu/
  JPEGImages/                          # 837 张标注基准图像
  Annotations/                         # VOC XML 标注
  labels.txt
  infer_labels.json
  train_list.txt                       # 670
  val_list.txt                         # 84
  test_list.txt                        # 83
  split_report.txt
  *_country/                           # 13 村落 + 1 遗址空间图像集合
```

其中，`JPEGImages/` 与 `Annotations/` 是目标检测训练和测试输入；`*_country/` 是 DACI 空间推理输入。空间集合包括 1,058 张村落图像和 39 张遗址图像。

### `models/`

```text
models/
  faster_rcnn/best_model/model.pdparams
  ppyoloe/best_model/model.pdparams
  rtdetr/best_model/model.pdparams
```

这是发布模型包的规范布局。`--models` 也可以指向重新训练后生成的 `<train-output>/checkpoints`，CLI 将按照模型代号解析相应 checkpoint。`runs/retrain/checkpoints` 只是推荐的隔离位置，不是固定要求。

下载和规范化方式见 [DATA_DOWNLOAD.md](DATA_DOWNLOAD.md)。

## 生成结果结构

默认 `--output runs/paper` 时：

```text
runs/paper/
  evaluation/
    frcn/<split>/metrics.json
    ppyoloe/<split>/metrics.json
    rtdetr/<split>/metrics.json
  test/
    frcn/per_class_f1.json
    frcn/threshold_ablation.json
    ppyoloe/per_class_f1.json
    ppyoloe/threshold_ablation.json
    rtdetr/per_class_f1.json
    rtdetr/threshold_ablation.json
  bboxes/
    frcn__<collection>.json
    ppyoloe__<collection>.json
    rtdetr__<collection>.json
  analysis/
    ... DACI counts, weights, ranks, correlations, certification, and Hetu Ala reports
```

从头训练时，checkpoint 的通用位置为 `<train-output>/checkpoints/<model>/best_model.pdparams`。推荐使用独立输出根：

```text
runs/retrain/
  training/
    <model>/run.json                    # 原始训练记录；恢复训练需要
    <model>/run.log
    <model>/resume-<timestamp>/         # 后续恢复训练的独立记录
  checkpoints/
    frcn/best_model.pdparams
    ppyoloe/best_model.pdparams
    rtdetr/best_model.pdparams
    <model>/best_model.pdstates         # 最佳验证状态
    <model>/model_final.pdparams
    <model>/model_final.pdopt
    <model>/model_final.pdema           # PP-YOLOE+ / RT-DETR 的 EMA 状态
```

这样可避免把新训练的 checkpoint 与论文发布 checkpoint 混在同一目录。

恢复训练时保留整个 checkpoint 目录及对应 `training/<model>/run.json`，并同时传入相同 `--output` 和该目录内的 `--resume` 前缀。完整命令与总 epoch 数含义见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。

## 历史内容的定位

`scripts/` 保留了早期分析和可视化代码，便于追溯项目演进，但其硬编码路径、数据版本或输出命名不构成本教程的支持接口。论文 v837 实验应始终通过 `reproduce.py`、`metadata/` 与 `runs/` 目录完成。

项目没有把论文排版源文件或框架图资产作为统一复现输入上传。数值实验的输入、输出和核验边界请以 [REPRODUCIBILITY_CHECKLIST.md](REPRODUCIBILITY_CHECKLIST.md) 为准；当前稿件与可执行配方的已确认差异见 [docs/MANUSCRIPT_ALIGNMENT.md](docs/MANUSCRIPT_ALIGNMENT.md)。
