# 论文实验复现检查清单

本清单面向 `main.pdf` 的数值实验。它区分两件事：

1. **发布 checkpoint 参考核验**：使用固定数据、固定清单和发布权重，检查结果是否落在论文参考值上；
2. **从头训练的方法再现**：使用固定配置和 `--seed 42` 重新训练，检查流程与量级是否合理，但不承诺逐位复现已发布 checkpoint 的峰值。

不要把这两种验证混为一谈。

当前稿件与仓库可执行配方有少量已登记的参数和口径对齐项。下表映射的是仓库真实运行的输入与产物；尤其 L1 的 S5/S6 和 Table 13，请参阅 [docs/MANUSCRIPT_ALIGNMENT.md](docs/MANUSCRIPT_ALIGNMENT.md)。

## A. 资产检查

在运行检测或 DACI 前，以下资产必须存在并通过 CLI 检查：

| 项目 | 必需内容 | 核验方式 |
| --- | --- | --- |
| v837 检测基准 | 837 JPEG、VOC XML、`train_list.txt`、`val_list.txt`、`test_list.txt`。 | `python reproduce.py check` |
| 固定划分 | 670 train / 84 val / 83 test，seed 42。 | `metadata/dataset_manifest.json` 与 `split_report.txt`。 |
| 类别统计 | 3,598 objects: chimney 1,010; roof 668; window 1,920。 | `metadata/dataset_manifest.json` 与 `python reproduce.py check --full-hashes`。 |
| 空间推理输入 | 13 village collections (1,058 images) + Hetu Ala ruins (39 images)。 | `python reproduce.py check` |
| 发布权重 | 三个规范 `model.pdparams` 路径。 | `metadata/assets.json` 与 `python reproduce.py check --full-hashes`。 |
| 运行时 | Python、Paddle、可选 GPU 可导入。 | `python reproduce.py check --runtime --device gpu`；CPU 使用 `--device cpu`。 |

准备命令：

```powershell
python reproduce.py prepare --dataset-zip <dataset.zip> --models-zip <models.zip>
python reproduce.py check --full-hashes --runtime --device gpu
```

`verify` 不是资产检查；它必须等到下文的评估、测试、推理和分析产物齐全后再调用。

## B. 论文表格与命令映射

| 论文内容 | 固定输入 | 命令 | 关键产物 / 参考值 |
| --- | --- | --- | --- |
| Table 2，类别分布 | v837 标注数据 | `python reproduce.py check --full-hashes` | 837 图像、3,598 objects、三类对象数。 |
| Table 3，训练设置 | 已提交 YAML | `python reproduce.py check` | 三模型的配置文件与递归基础配置。 |
| Table 4，L1 六种权重方案 | 检测器 bbox + 每模型 F1 | `python reproduce.py analyse --model all` | EWM、Equal、F1-proportional、F1-inverse、S5 `0.15/0.60/0.25`、S6 `0.25/0.35/0.40`（Roof/Chimney/Window；见对齐说明）。 |
| Table 5，验证 mAP | 84-image validation split + 发布权重 | `python reproduce.py eval --model all --split val --device gpu` | 91.11 / 91.30 / 91.31%。 |
| Table 6，测试 P/R/F1 | 83-image test split + 发布权重 | `python reproduce.py test --model all --device gpu` | 置信度 0.5、IoU 0.5 的每类及 micro F1。 |
| Table 7，阈值消融 | 同一固定测试集 | 同上 | 0.5 / 0.6 / 0.7 的 `threshold_ablation.json`。 |
| Table 8，L1 | 13-village bbox JSON + own F1 | `python reproduce.py analyse --model all` | 最低 Kendall tau。 |
| Table 9，L2 | 同上 | 同上 | 三模型 EWM 权重与最大差。 |
| Table 10，L3 | 同上 | 同上 | EWM 排名的 Spearman rho / Kendall tau。 |
| Table 11，Top-3 | 同上 | 同上 | EWM 下的三检测器 Top-3 集合。 |
| Table 12，认证 | Table 8--10 产物 | 同上 | L1/L2/L3 阈值判断。 |
| Table 13，Hetu Ala 烟囱密度 | 13 villages + ruins bbox JSON | 同上 | 历史检测数/图像的遗址/现代村比值；出现率另行输出。 |
| Table 14，Hetu Ala MASI | 同上 | 同上 | MASI、z-score 与 13-village rank。 |

## C. 发布 checkpoint 的参考数值

### C.1 检测性能

| Detector | Validation peak VOC mAP@0.5 | Peak epoch | Test micro F1 at 0.5 |
| --- | ---: | ---: | ---: |
| Faster R-CNN | 91.11% | 51 / 100 | 0.851 |
| PP-YOLOE+ (m) | 91.30% | 244 / 300 | 0.852 |
| RT-DETR (r50vd) | 91.31% | 33 / 100 | 0.849 |

Table 7 的总体 F1 阈值参考：

| Confidence | Faster R-CNN | PP-YOLOE+ | RT-DETR | Spread |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.851 | 0.852 | 0.849 | 0.003 |
| 0.6 | 0.853 | 0.825 | 0.838 | 0.028 |
| 0.7 | 0.852 | 0.752 | 0.814 | 0.100 |

### C.2 DACI L1/L2/L3

| 检查 | 论文参考值 | 接受阈值 |
| --- | ---: | ---: |
| L1: 全检测器中的最小 Kendall tau | 0.590 | >= 0.50 |
| L2: 最大 EWM 权重差 | 0.036 | <= 0.10 |
| L3: 最小 Spearman rho | 0.764 | >= 0.70 |

Table 9 的 EWM 权重：

| Feature | Faster R-CNN | PP-YOLOE+ | RT-DETR |
| --- | ---: | ---: | ---: |
| Roof | 0.1455 | 0.1638 | 0.1615 |
| Chimney | 0.7073 | 0.6767 | 0.6710 |
| Window | 0.1472 | 0.1595 | 0.1675 |

Table 10 的 EWM 排名相关性：

| Detector pair | Spearman rho | Kendall tau |
| --- | ---: | ---: |
| Faster R-CNN vs PP-YOLOE+ | 0.967 | 0.872 |
| Faster R-CNN vs RT-DETR | 0.830 | 0.744 |
| PP-YOLOE+ vs RT-DETR | 0.764 | 0.615 |

Table 11 在 EWM 下的共同 Top-3 集合为 Liujia、DaqiDongZhangzi、Laocheng。额外核对全部 3 模型 × 6 方案的 18 个组合后，Top-3 集合仍全部相同；该结果支持稿件中的集合一致性表述，无需对此作勘误。集合一致不表示三个村落的内部顺序始终相同。

### C.3 Hetu Ala 检查

| Detector | Ruins / adjacent modern-village chimney-density ratio | Hetu Ala MASI | Rank / 13 |
| --- | ---: | ---: | ---: |
| Faster R-CNN | 10.34x | 14.89 | 10 |
| PP-YOLOE+ | 9.14x | 20.30 | 9 |
| RT-DETR | 5.90x | 20.09 | 11 |

## D. 产物完整性检查

完成发布 checkpoint 的完整流程后，默认输出根 `runs/paper/` 应包含：

```text
evaluation/{frcn,ppyoloe,rtdetr}/val/metrics.json
test/{frcn,ppyoloe,rtdetr}/per_class_f1.json
test/{frcn,ppyoloe,rtdetr}/threshold_ablation.json
bboxes/<detector>__<collection>.json         # 共 42 份
analysis/                                    # counts, weights, ranks, L1/L2/L3, Hetu Ala
```

如果 `analyse` 因 bbox JSON 数量或 F1 文件不完整而停止，这是预期的保护行为。请先完成 `test` 与 `infer`，或显式提供完整归档路径：

```powershell
python reproduce.py analyse `
  --bbox-dir D:\archive\bboxes `
  --f1-dir D:\archive\test `
  --output runs\archived_analysis
```

完成上述产物后，发布 checkpoint 运行使用：

```powershell
python reproduce.py verify --mode published --output runs\paper
```

重新训练运行使用：

```powershell
python reproduce.py verify --mode retrained --output <retrain-run>
```

`published` 模式比较固定参考记录；`retrained` 模式检查产物完整性和论文接受阈值，不要求新训练结果与历史 peak 数值完全相等。

## E. 从头训练检查

```powershell
python reproduce.py train --model all --seed 42 --device gpu --dry-run
python reproduce.py train --model all --seed 42 --device gpu --output runs\retrain
```

`--smoke` 仅运行 1 epoch、4 张训练图像和 4 张验证图像，用于检查配置和管线，不产生论文性能声明。需要恢复单个模型时，使用该模型的 checkpoint prefix，并明确指定它所属的输出根：

```powershell
python reproduce.py train --model frcn --output runs\retrain --resume runs\retrain\checkpoints\frcn\checkpoint_prefix --device gpu
```

将上例的 `checkpoint_prefix` 替换为真实前缀（例如 `model_final`）。保留整个 `runs\retrain\checkpoints\<model>\` 目录：前缀对应的 `.pdparams` 和 `.pdopt`，PP-YOLOE+/RT-DETR 还需 `.pdema`，以及 `best_model.pdparams`、`best_model.pdstates`。同时保留原始 `runs\retrain\training\<model>\run.json`；缺少这些状态时 CLI 会拒绝恢复。

`--epochs` 是结束时的总轮数，不是额外轮数；恢复时小于或等于 checkpoint 已完成轮数会报错。比如已完成 20 epochs，`--epochs 30` 才表示再运行 10 epochs。显式改变总轮数须在运行记录中注明。`--smoke` 不可与 `--epochs` 或 `--resume` 混用。

训练阶段至少应记录：

- `--seed 42`、CLI 参数、使用的 `configs/` 文件和运行时版本；
- 每个模型的验证结果与统一 checkpoint 位置；
- 后续评估、测试、空间推理和分析使用的 `--models`、`--output` 路径。

新训练结果应报告为“按公开配置和固定划分的再运行”。只有发布权重、固定数据清单及通过元数据核验的运行可以直接作为论文参考数值的检查。

## F. 已完成验证与版本检查

- 独立 Windows CPU venv 按 Paddle CPU、通用依赖的顺序完成安装，`pip check` 无错误；截至 2026-09-18，63 项 unittest 通过。历史 GPU/数值验证日期仍单独记录在 [VALIDATION.md](docs/VALIDATION.md)。
- 三模型 GPU 全量验证分别覆盖 84 张验证图像、83 张测试图像、1,097 张空间图像；保存的预测经 CPU 重算后，全部 708 项数值比较通过。
- 三模型分别通过 1 epoch、4 张训练/4 张验证的短训练，再恢复增加 2 epochs，并通过最佳权重重载后的两图推理；没有完成本轮 100/300/100 epochs 全量重训。
- CPU 已通过运行时/导入检查与三个模型各两图推理；CPU 全量检测和 CPU 训练未列为已执行实验。
- 论文正式发表前仓库保持 Private；`main` 为维护最新补丁的正式分支，历史 `master` 分支已删除，当前修订 tag 为 `v1.0.4`。请按此版本引用，软件信息使用 [CITATION.cff](CITATION.cff)，并记录实际 commit。

详细运行记录和局限见 [docs/VALIDATION.md](docs/VALIDATION.md)。

## G. 非数值资产范围

本清单不把论文框架图、排版源文件或其他出版资产误列为已上传的实验输入。论文数值实验的范围由本页、[docs/REPRODUCE.md](docs/REPRODUCE.md)、[docs/MANUSCRIPT_ALIGNMENT.md](docs/MANUSCRIPT_ALIGNMENT.md) 和 `metadata/` 定义。
