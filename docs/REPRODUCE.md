# 论文实验复现教程

本教程只覆盖 `main.pdf` 中的检测、测试、DACI 分析和数值核验实验。所有命令从仓库根目录运行，并通过 `python reproduce.py` 调用；`scripts/` 仅保留兼容训练包装器，不是本教程的运行入口。

> 可执行配置、统计实现和元数据是本教程的运行事实来源。已确认保留原始 S5/S6 权重及其结果，并据此更正稿件 Table 4 的误写文字；重新计算已验证与历史结果一致。其他待对齐项目见 [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md)。本次只维护复现仓库，没有编辑论文源文件。

## 复现目标与顺序

```text
安装环境 -> 准备数据和模型 -> 检查资产 -> 验证集 mAP -> 测试集 P/R/F1
        -> 14 个空间集合推理 -> DACI L1/L2/L3 分析 -> 论文数值核验
```

首次运行前请完成 [INSTALL.md](INSTALL.md) 和 [DATA_DOWNLOAD.md](../DATA_DOWNLOAD.md) 的步骤。仓库在论文发表前保持 Private；`main` 是维护最新补丁的正式分支，历史 `master` 将在发布前删除，当前修订 tag 为 `v1.0.3`，请按该版本引用并记录实际 commit。已完成的运行范围与证据见 [VALIDATION.md](VALIDATION.md)。

## 统一路径与公共选项

CLI 默认采用以下路径：

```text
--dataset dataset/manchu
--models  models
--output  runs/paper
```

常用公共选项如下：

```text
--model frcn|ppyoloe|rtdetr|all
--device cpu|gpu
--dataset PATH / --data PATH
--models PATH
--output PATH
--weights PATH       # 仅用于 eval/test/infer 的单一 --model 自定义 checkpoint
```

发布权重遵循 `models/<model>/best_model/model.pdparams`。任意训练输出根的 checkpoint 均写入 `<train-output>/checkpoints/<model>/best_model.pdparams`；推荐使用 `--output runs/retrain` 隔离新训练结果。将 `--models runs/retrain/checkpoints` 传给后续命令即可，CLI 会识别两种目录结构。

## 1. 检查本地 Python 环境

在下载大文件前，可先按 [INSTALL.md](INSTALL.md) 第 4 节执行独立的 Python/Paddle 导入和张量检查。此时不要运行 `python reproduce.py check`：`check` 同时检查数据集和模型，因此必须在下一节 `prepare` 完成后才会通过。

如果使用 CPU，请在后续每个检测命令中把 `--device gpu` 替换为 `--device cpu`。`analyse` 是纯统计步骤，不需要 GPU。

## 2. 解压并规范化资产

```powershell
python reproduce.py prepare `
  --dataset-zip C:\Users\you\Downloads\dataset.zip `
  --models-zip C:\Users\you\Downloads\models.zip
```

准备完成后，至少应存在：

```text
dataset/manchu/train_list.txt
dataset/manchu/val_list.txt
dataset/manchu/test_list.txt
models/faster_rcnn/best_model/model.pdparams
models/ppyoloe/best_model/model.pdparams
models/rtdetr/best_model/model.pdparams
```

GPU 用户随后执行：

```powershell
python reproduce.py check --full-hashes --runtime --device gpu
```

CPU 用户执行：

```powershell
python reproduce.py check --full-hashes --runtime --device cpu
```

`check` 只核验数据、模型、配置和运行时；它不会替代最终的结果核验。`verify` 只能在第 3--5 节的评估、测试、推理和分析产物全部生成后运行。

### 固定划分的重新生成

如需从完整 Pascal-VOC 数据包重新生成分层划分，可执行：

```powershell
python reproduce.py split --dataset dataset\manchu --output runs\generated_split --seed 42
```

该命令按每张图像 XML 中的主导类别进行固定 seed=42 的 8:1:1 分层划分，生成三个 `*_list.txt` 和 `split_report.json`。对完整的 837 张图像/标注包，它与 `metadata/splits/` 中的论文固定名单逐条一致；脚本不会覆盖发布名单。报告还会列出未配对的图像或 XML（这些文件不会进入划分）。

空间分析还需要数据包中的 13 个村落目录和 1 个遗址目录。详见 [DATA_DOWNLOAD.md](../DATA_DOWNLOAD.md)。

## 3. 复现 Table 5：验证集 VOC 11-point mAP

论文 Table 5 使用 84 张验证集选择出的最佳 checkpoint，并报告 VOC `mAP@0.5`（11-point）。运行：

```powershell
python reproduce.py eval --model all --split val --device gpu
```

预期参考值：

| Detector | Peak validation mAP@0.5 | Peak epoch |
| --- | ---: | ---: |
| Faster R-CNN | 91.11% | 51 / 100 |
| PP-YOLOE+ (m) | 91.30% | 244 / 300 |
| RT-DETR (r50vd) | 91.31% | 33 / 100 |

输出写入：

```text
runs/paper/evaluation/frcn/val/metrics.json
runs/paper/evaluation/ppyoloe/val/metrics.json
runs/paper/evaluation/rtdetr/val/metrics.json
```

也可以指定测试集运行原生 VOC 指标：

```powershell
python reproduce.py eval --model frcn --split test --device gpu
```

这与论文 Table 6 的贪心匹配 P/R/F1 计算不同；后者使用下一节的 `test` 命令。

## 4. 复现 Table 6 和 Table 7：测试集 P/R/F1 与阈值比较

论文最终检测指标在 83 张固定测试集上计算，IoU 匹配阈值为 0.5。`test` 会对每个模型在置信度 0.5、0.6、0.7 下计算每类与 micro-averaged P/R/F1：

```powershell
python reproduce.py test --model all --device gpu
```

结果目录：

```text
runs/paper/test/frcn/per_class_f1.json
runs/paper/test/frcn/threshold_ablation.json
runs/paper/test/ppyoloe/per_class_f1.json
runs/paper/test/ppyoloe/threshold_ablation.json
runs/paper/test/rtdetr/per_class_f1.json
runs/paper/test/rtdetr/threshold_ablation.json
```

在置信度 0.5 下，论文 Table 6 的整体 micro F1 参考值为 Faster R-CNN `0.851`、PP-YOLOE+ `0.852`、RT-DETR `0.849`。Table 7 的整体 F1 参考值如下：

| Confidence threshold | Faster R-CNN | PP-YOLOE+ | RT-DETR | Between-detector spread |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.851 | 0.852 | 0.849 | 0.003 |
| 0.6 | 0.853 | 0.825 | 0.838 | 0.028 |
| 0.7 | 0.852 | 0.752 | 0.814 | 0.100 |

若只检查一个自定义 Faster R-CNN 权重：

```powershell
python reproduce.py test `
  --model frcn `
  --weights D:\checkpoints\my_frcn.pdparams `
  --device gpu `
  --output runs\custom_frcn
```

`--weights` 只能和单个 `--model` 一起使用，以避免模型与配置对应关系不明确。

## 5. 复现 Table 8--14：村落推理与 DACI

### 5.1 生成空间检测 JSON

默认情况下，`infer` 将对全部 14 个空间集合运行三种检测器，并写入每个“检测器--集合”组合的 bbox JSON：

```powershell
python reproduce.py infer --model all --device gpu
```

典型输出：

```text
runs/paper/bboxes/frcn__liujia_country.json
runs/paper/bboxes/ppyoloe__liujia_country.json
runs/paper/bboxes/rtdetr__liujia_country.json
...
runs/paper/bboxes/rtdetr__hetualagucheng_country.json
```

13 个村落与 1 个遗址集合各由三种检测器处理，因此 DACI 完整分析需要 42 份 bbox JSON。对单个自有图像目录，可显式指定：

```powershell
python reproduce.py infer `
  --model rtdetr `
  --infer-dir D:\field_images `
  --device gpu `
  --output runs\field_check
```

自有目录推理可以用于检查模型行为，但不应与论文的村落排名或赫图阿拉数值直接比较。

### L1 使用的六种权重方案

`analyse` 使用下列**可执行**权重，特征顺序固定为 Roof / Chimney / Window：

| 方案 | Roof | Chimney | Window | 说明 |
| --- | ---: | ---: | ---: | --- |
| S1 EWM | 数据驱动 | 数据驱动 | 数据驱动 | 对每个检测器的村落特征率独立计算。 |
| S2 Equal | 1/3 | 1/3 | 1/3 | 等权。 |
| S3 F1-Proportional | 检测器自身 F1 的归一化值 | 同左 | 同左 | 权重与模型自身类别 F1 成正比。 |
| S4 F1-Inverse | 自身 F1 倒数的归一化值 | 同左 | 同左 | 权重与模型自身类别 F1 成反比。 |
| S5 Chimney-Dominant | 0.15 | 0.60 | 0.25 | 烟囱主导。 |
| S6 Chimney-Reduced | 0.25 | 0.35 | 0.40 | 降低烟囱权重。 |

当前 `main.pdf` 的 Table 4 对 S5/S6 误写了另一组对称权重。已确认保留上表的原始计算；新一轮重算与原始结果一致，因此将稿件 Table 4 的文字更正为上表即可对齐该项，无需改动正确的历史数值。训练配方和 Table 13 口径的对齐事项见 [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md)。

### 5.2 执行严格 DACI 分析

在第 4 节和第 5.1 节成功完成后运行：

```powershell
python reproduce.py analyse --model all
```

`analyse` 是 CPU 统计步骤，不加载 Paddle 模型，也不需要 GPU。它不使用跨模型替代值：它要求每个检测器都有完整的 14 个 bbox JSON，以及该检测器自身的测试集 F1 结果。默认 CLI 会要求 F1、bbox JSON 与预测元数据中的预测哈希、checkpoint 哈希和 split 哈希一致。若默认位置外已有归档输入，可明确传入：

严格模式的含义是：每个 bbox JSON 必须伴随同名 `.meta.json`，其中记录生成模型、预测文件哈希和 checkpoint 哈希；每个 `per_class_f1.json` 必须绑定 `predictions.meta.json` 中的预测、权重和 split 哈希。缺少或不一致时分析会立即失败。旧的、没有这些元数据的归档不能直接宣称可审计复现，建议重新执行 `test` 和 `infer`；不得凭空补写哈希。

```powershell
python reproduce.py analyse `
  --model all `
  --bbox-dir D:\archive\bboxes `
  --f1-dir D:\archive\test `
  --output runs\archived_analysis
```

输出位于 `runs/paper/analysis/`，包括村落计数、EWM 权重、六种权重方案的排名、L1/L2/L3 统计、Top-3 比较、认证结论以及赫图阿拉输出。

分析所需的村落映射已包含在 `metadata/paper_v837.json`，无需另建拓扑字典：`folder` 精确对应图像目录和 bbox 文件名，`name` 用于结果展示，`n_images` 检查图像完整性，`n_buildings` 是村落特征率的分母。检测类别顺序为 Chimney / Roof / Window，统计权重顺序为 Roof / Chimney / Window，程序按类别名称映射。村落 DACI 使用“检测数 / 建筑数”；Table 13 使用“烟囱检测数 / 图像数”，二者分母不同。

| 论文内容 | 所需输入 | 主要输出 |
| --- | --- | --- |
| Table 8，L1 | 13 村落的三检测器 bbox JSON | 六种权重方案的 Kendall tau。 |
| Table 9，L2 | 同上 | 各模型 EWM 权重及最大权重差。 |
| Table 10，L3 | 同上 | EWM 排名的 Spearman rho 与 Kendall tau。 |
| Table 11 | 同上 | EWM 下的各检测器 Top-3 村落集合；另检查全部 18 个模型/方案组合。 |
| Table 12 | Table 8--10 输出 | L1/L2/L3 阈值认证。 |
| Table 13--14 | 村落与遗址 bbox JSON | 历史检测数/图像烟囱比值、另行报告的出现率、Hetu Ala MASI、z-score 与排名。 |

论文参考值为：L1 最低 Kendall tau `0.590`；L2 最大 EWM 权重差 `0.036`；L3 最低 Spearman rho `0.764`。全部 18 个模型/方案组合的 Top-3 集合均为 Liujia、DaqiDongZhangzi、Laocheng；集合一致不要求内部排序相同。仓库历史的检测数/图像比值在三种检测器下为 `10.34x`、`9.14x`、`5.90x`；Table 13 的文字口径与这一计算的对齐状态见 [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md)。Table 14 的 Hetu Ala MASI 为 `14.89`、`20.30`、`20.09`，对应排名 `10`、`9`、`11`。

## 6. 从头训练

训练命令默认使用固定 `--seed 42`，并在训练期间进行验证。先用 `--dry-run` 审查运行计划：

```powershell
python reproduce.py train --model all --device gpu --seed 42 --dry-run
```

正式训练：

```powershell
python reproduce.py train --model all --device gpu --seed 42 --output runs\retrain
```

默认训练配置来自仓库内已固定的 YAML，而不是从上游最新仓库拷贝。其主要设置如下：

| Detector | Backbone / recipe | Epochs | Batch size | Learning-rate schedule |
| --- | --- | ---: | ---: | --- |
| Faster R-CNN | ResNet-50-vd + FPN | 100 | 2 | Piecewise, base LR 0.005, milestones 30/40, gamma 0.1, warmup 50 steps |
| PP-YOLOE+ (m) | CSPRepResNet, Mosaic before final fine-tuning | 300 | 2 | Cosine, base LR 0.001 |
| RT-DETR | ResNet-50-vd | 100 | 2 | Piecewise, base LR 0.0001, milestone 100, gamma 1.0, warmup 2000 steps |

上述是仓库的可执行配置摘要；当前稿件训练表的调度和 RT-DETR 预训练描述存在登记的文字对齐项，详见 [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md)。

首次训练会按 YAML 下载下列预训练文件，需要联网；通常缓存到 `~/.cache/paddle/weights`。RT-DETR 使用 ResNet-50-vd 的 SSLD v2 预训练，PP-YOLOE+ 使用 Objects365 预训练。若缓存目录不可用，可用 `--pretrain-weights PATH` 显式指定本地初始化文件；该路径会写入训练 `run.json` 并记录 SHA-256：

| 模型 | YAML 指定的预训练文件 |
| --- | --- |
| Faster R-CNN | [ResNet50_vd_pretrained.pdparams](https://paddledet.bj.bcebos.com/models/pretrained/ResNet50_vd_pretrained.pdparams) |
| PP-YOLOE+ | [ppyoloe_crn_m_obj365_pretrained.pdparams](https://bj.bcebos.com/v1/paddledet/models/pretrained/ppyoloe_crn_m_obj365_pretrained.pdparams) |
| RT-DETR | [ResNet50_vd_ssld_v2_pretrained.pdparams](https://paddledet.bj.bcebos.com/models/pretrained/ResNet50_vd_ssld_v2_pretrained.pdparams) |

离线训练前，应在同一用户环境中提前下载并验证缓存。此次实际使用的初始化文件 SHA-256 见 [training-initialization-hashes.json](../metadata/validation/training-initialization-hashes.json)；可用 PowerShell 的 `Get-FileHash -Algorithm SHA256 -LiteralPath <文件路径>` 对照检查。论文模型包是最终推理权重，不能代替恢复训练所需的优化器和 EMA 状态。RT-DETR 已使用便携算子回退实现，无需另行编译 C++/CUDA 扩展。

例如，缓存文件已放在 `D:\paddle-cache` 时：

```powershell
python reproduce.py train --model frcn --device gpu --output runs\offline `
  --pretrain-weights "D:\paddle-cache\ResNet50_vd_pretrained.pdparams"
```

`--pretrain-weights` 只接受已有的 `.pdparams` 文件，不能与 `--resume` 同时使用；恢复训练必须提供带 `.pdparams`、`.pdopt`（以及适用模型的 `.pdema`）的数值 checkpoint prefix。

训练完成后，统一的 checkpoint 路径为 `<train-output>/checkpoints/<model>/best_model.pdparams`。若使用建议的 `--output runs/retrain`，路径为：

```text
runs/retrain/checkpoints/frcn/best_model.pdparams
runs/retrain/checkpoints/ppyoloe/best_model.pdparams
runs/retrain/checkpoints/rtdetr/best_model.pdparams
```

`--smoke` 只运行 1 epoch、4 张训练图像和 4 张验证图像，用于检查配置和管线，不产生论文性能声明：

```powershell
python reproduce.py train --model all --smoke --device gpu --output runs\smoke
```

`--epochs` 指训练结束时的**总 epoch 数**，不是额外增加的轮数。例如已完成 20 epochs，`--epochs 30` 表示再运行 10 epochs；小于或等于已完成轮数会被拒绝。显式改变总轮数属于变更默认训练配方，须记录。`--smoke` 不能与 `--epochs` 或 `--resume` 同时使用。

恢复训练只能指定一个模型。`--resume` 必须是当前 `--output` 对应的 `<train-output>/checkpoints/<model>/` 下的真实 checkpoint prefix，因此恢复 `runs/retrain` 内的模型时必须同时指定 `--output runs/retrain`：

```powershell
python reproduce.py train --model frcn --output runs\retrain --resume runs\retrain\checkpoints\frcn\19 --device gpu
```

该示例使用数值 checkpoint prefix（PaddleDetection 保存的第 20 个 epoch 通常是 `19`，文件名不带 `epoch_` 前缀），适用于尚未完成默认 100 epochs 的 Faster R-CNN checkpoint。`model_final` 仅适用于已完成配置总 epoch 的运行；若要继续，需明确指定大于已完成 epoch 的新总数，这是额外训练实验。

恢复前请保留整个 checkpoint 目录及原训练记录，不能只复制一个 `.pdparams` 文件：

| 必需内容 | 用途 |
| --- | --- |
| `<prefix>.pdparams`、`<prefix>.pdopt` | 模型参数、优化器和已完成 epoch 状态。 |
| `<prefix>.pdema`（PP-YOLOE+、RT-DETR） | 恢复对应 EMA 状态。 |
| `best_model.pdparams`、`best_model.pdstates` | 保留恢复前的最佳模型及验证选择状态。 |
| `<train-output>/training/<model>/run.json` | 原始训练来源记录，CLI 恢复前会验证其存在并记录哈希。 |

训练日志、配置副本及后续 `resume-<timestamp>/` 记录也建议一并保留。新的完整训练请选择空的 `--output`，已有 checkpoint 的目录须使用 `--resume`。

本轮验证已经完成三模型的 1 epoch 小样本训练、随后再增加 2 epochs 的恢复检查，以及最佳模型重载后的两图推理；没有执行 100/300/100 epochs 的完整重训。详细验证范围以 [VALIDATION.md](VALIDATION.md) 为准，短训练通过不代表重新获得论文精度。

以新训练权重执行完整后续流程：

```powershell
python reproduce.py eval --model all --split val --models runs\retrain\checkpoints --output runs\retrain_eval --device gpu
python reproduce.py test --model all --models runs\retrain\checkpoints --output runs\retrain_eval --device gpu
python reproduce.py infer --model all --models runs\retrain\checkpoints --output runs\retrain_eval --device gpu
python reproduce.py analyse --model all --output runs\retrain_eval
```

重新训练是复现实验方法的一部分，但不同硬件和底层算子可能产生小幅数值变化。请同时保存 CLI 输出、配置副本、环境信息和随机种子，不要将新训练运行自动视为与已发布 checkpoint 完全相同。

## 7. 结果核验与范围

只在评估、测试、14 个空间集合推理和 DACI 分析产物都已生成后运行 `verify`。它不是资产检查命令。

发布 checkpoint 的参考核验：

```powershell
python reproduce.py verify --mode published --output runs\paper
```

`published` 将生成产物与固定论文参考记录比较，并要求使用发布 checkpoint。它不能替代对方法适用范围的学术判断，也不对新的数据集或自有图像作出论文同等结论。

从头训练后，在使用该训练权重完整运行评估、测试、推理和分析的输出根上执行：

```powershell
python reproduce.py verify --mode retrained --output runs\retrain_eval
```

`retrained` 检查完整产物和 L1/L2/L3 接受条件；论文峰值参考差异会被记录为信息，不要求新训练模型与历史 peak checkpoint 完全相同。

本仓库的复现范围是论文数值实验和相关表格/数据产物。框架图等论文排版资产没有作为本仓库的复现输入上传；它们不影响检测、DACI 计算或论文数值核验。
