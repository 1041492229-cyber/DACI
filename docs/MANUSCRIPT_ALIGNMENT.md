# 稿件与可执行复现对齐说明

本页记录当前 `main.pdf`/`main.tex` 与仓库可执行配方之间已确认的对齐事项，并作为后续稿件修订清单。论文源文件在本地同步维护，论文 PDF 不上传仓库。

本说明适用于当前仓库源码状态：论文正式发表前仓库保持 Private，发表后再转为 Public；`main` 是维护最新补丁的正式分支，历史 `master` 分支已删除，当前修订 tag 为 `v1.0.4`。数值复现实验以 `configs/`、`daci/` 和 `metadata/` 为可执行事实来源，实际运行证据见 [VALIDATION.md](VALIDATION.md)。

## 处理原则

- 已获确认保留原始 S5/S6 配方与正确结果，将稿件误写的参数和口径更正为实际计算。
- 新一轮全量检测与 CPU 统计重算已通过全部 708 项数值比较；对已确认属于文字误写的项目，可据这些证据修订文字并保留原结果。
- 教程会把“发布 checkpoint 参考核验”和“从头训练的方法再现”分开；后者不被承诺逐位复刻历史峰值。

## 已确认的对齐项

### 1. L1 的 S5/S6 权重

特征顺序为 Roof / Chimney / Window。此前稿件误写的 Table 4 参数与当前已修订稿件、仓库实现对比如下：

| 方案 | 历史误写 | 当前稿件与仓库实际计算 |
| --- | --- | --- |
| S5 Chimney-boosted / dominant | 0.20 / 0.60 / 0.20 | 0.15 / 0.60 / 0.25 |
| S6 Chimney-reduced | 0.325 / 0.35 / 0.325 | 0.25 / 0.35 / 0.40 |

仓库的实际值定义在 `daci/statistics.py` 的 `_build_schemes`，并被 `metadata/reference/` 的 MASI 与 L1 参考产物使用。用户已确认保留右列的原始配方。新一轮重算与历史 MASI、排名及 L1 结果一致，因此稿件 Table 4 的 S5/S6 文字已更正为右列；现有结果可以保留，不需要为了匹配误写的左列而改变算法或数值。

其余四种方案也由同一实现固定：S1 是每个检测器独立计算的 EWM，S2 为等权，S3 为检测器自身 F1 的归一化正比权重，S4 为检测器自身 F1 倒数的归一化权重。

### 2. 公式（2）的建筑数归一化与 EWM 平滑

稿件原公式（2）直接对检测总数 $c_{i,j,\ell}$ 做 Min--Max，而仓库实际先按村落建筑数 $B_i$ 计算 $q_{i,j,\ell}=c_{i,j,\ell}/B_i$，再对 $q$ 做 Min--Max。稿件正文、符号表和附录公式已同步为这一可执行定义；$B_i$ 来自发布的固定村落元数据。EWM 的比例步骤还使用实现中的 $\varepsilon=10^{-6}$，以避免零归一化值造成未定义比例。若按原稿直接对检测总数归一化，三模型烟囱权重范围会改变，L2 最大差约为 0.1135 并超过 0.10 阈值，因此该项不能省略。

### 3. Table 9 的显示精度

Table 9 已按 `metadata/reference/*/ewm_weights.csv` 的原始值重新取三位小数：FRCN Roof `0.145`、RT-DETR Window `0.167`，Window 的最大跨模型差为 `0.020`。此前稿件中的 `0.146`、`0.168` 和 `0.021` 属于舍入不一致，不能继续作为发布表格数值。

### 4. 训练表与 YAML 的学习率/预训练描述

此前稿件的训练表曾将 Faster R-CNN 和 RT-DETR 描述为 Cosine 学习率，并将 RT-DETR 预训练写为 Objects365；该文字已按提交的 YAML 修订。当前可执行配置为：

| 模型 | 仓库实际学习率配置 | 仓库实际预训练配置 |
| --- | --- | --- |
| Faster R-CNN | `PiecewiseDecay`，milestones `[30, 40]`，gamma `0.1`，加 `LinearWarmup` 50 steps，base LR `0.005` | `ResNet50_vd_pretrained` |
| PP-YOLOE+ | `CosineDecay` 300 epochs，`LinearWarmup` 5 epochs，base LR `0.001` | `ppyoloe_crn_m_obj365_pretrained` |
| RT-DETR | `PiecewiseDecay`，milestone `[100]`，gamma `1.0`，加 `LinearWarmup` 2000 steps，base LR `0.0001` | `ResNet50_vd_ssld_v2_pretrained` |

对应文件分别是 `configs/manchu_faster_rcnn.yml`、`configs/manchu_ppyoloe.yml`、`configs/manchu_rtdetr.yml` 及其 `_BASE_` 依赖。重训练教程以 YAML 为准；它不会把当前稿件中的不同文字写成已由 CLI 执行的配置。

PP-YOLOE+ 的实际骨干网络和当前 Table 5 均为 **CSPResNet**。RT-DETR 的 gamma 为 1.0，当前稿件已如实描述其配置，不能仅依据 `PiecewiseDecay` 名称推断该节点会降低学习率；其预训练也已统一为 `ResNet50_vd_ssld_v2_pretrained`。

### 5. PaddlePaddle 与 PaddleDetection 的版本表述

`requirements-gpu.txt` 固定的是 **PaddlePaddle GPU** 包 `3.3.0`，不是可由当前仓库元数据证明的 “PaddleDetection 3.3.0” 发布版本。随仓库带入的 `ppdet/version.py` 当前为生成占位值 `0.0.0`。

因此，环境记录应写成“使用仓库随附的 PaddleDetection 源码，PaddlePaddle GPU 包为 3.3.0”，并同时记录具体 commit；不应把 PaddlePaddle 包版本当作 PaddleDetection 发行版版本。

### 6. CUDA/驱动口径

参考主机的 `nvidia-smi` 报告驱动 `572.96` 和 `CUDA Version: 12.8`；GPU requirements 则使用 Paddle CUDA 12.9 (`cu129`) wheel 索引。两者是不同层级的信息：前者是驱动工具报告的 CUDA 兼容版本，后者是所选 Paddle wheel 的目标构建。

后续稿件或发布说明应分别记录驱动、`nvidia-smi` 报告值和实际安装的 Paddle wheel，避免把它们都概括为一个“CUDA 版本”。安装与运行证据也应分别表述：独立 Windows CPU venv 安装和依赖检查已完成，完整三模型检测来自既有 Windows GPU 环境，详见 [VALIDATION.md](VALIDATION.md)。

### 7. Table 13 的烟囱“密度”定义

此前稿件曾将 Table 13 标为“至少出现一个烟囱的图像比例”；当前稿件已修订为每张图像的烟囱检测数。仓库历史计算用于 `10.34x`、`9.14x`、`5.90x` 的是：

```text
detected chimney boxes / number of images
```

即 `detections_per_image` 的比值。`daci/statistics.py` 同时单独输出 `presence_rate_pct`（含至少一个烟囱的图像比例），但不会用它替换历史比值。因此两种度量不能互换，且当前教程将上述三个数值明确称为“历史检测数/图像比值”。

重新生成的统计已确认当前 Table 13 的表头、定义和正文均使用“每张图像的烟囱检测数”，以及该量的遗址/相邻现代村比值。“至少出现一个烟囱的图像比例”仍作为另一个输出单独保存，不能作为这些现有数值的定义。

### 8. 全部 18 组 Top-3 集合一致性

已核对 3 个模型 × 6 种权重方案的全部 18 组结果，Top-3 集合均为 Liujia、DaqiDongZhangzi、Laocheng。`comparison.top_overlap.all_18.top_3.all_equal` 为 true，因此稿件关于全部 18 组 Top-3 集合一致的结论成立，不需要对此作勘误。集合一致不等于集合内部名次完全相同。

### 9. Table 5 与结论中的数据划分

Table 5 的 `91.11% / 91.30% / 91.31%` 是 84 张**验证集**图像上的 peak VOC 11-point mAP@0.5，用于最佳模型选择。结论若将这组数值称为测试集 mAP，应改为验证集 mAP；83 张独立测试集的 P/R/F1 对应 Table 6，不能与 Table 5 的数据划分混称。

### 10. 数据可用性、代码可见性与引用

论文发表前代码仓库保持 Private；稿件若写成代码“已公开”，应改为“将在论文正式发表后开放”。维护最新补丁的正式分支为 `main`，历史 `master` 分支已删除，当前修订 tag 为 `v1.0.4`，请按此版本引用。最终可用性声明应与实际发布状态一致。当前软件引用来源是 [CITATION.cff](../CITATION.cff)，论文最终 DOI 和正式引文需待发表信息确定后补充。

## 当前状态与发布前核对

1. Table 4、公式（2）、Table 9、Table 13 和 Table 5 已按可执行配置修订，并保留已核验的数值结果。
2. 发布前重新运行 `python reproduce.py test`、`infer`、`analyse` 和 `verify`，确保新产物包含完整来源哈希。
3. 核对学习率、预训练、PP-YOLOE+ 骨干网络、Table 5/结论数据划分，以及 PaddlePaddle/PaddleDetection 和 CUDA/驱动字段。
4. 在修订稿、仓库 README 和最终 release 说明中使用一致的可见性声明及实际 commit/版本标识。

论文排版源和框架图不是本仓库数值复现的输入。本页面只限定论文相关的实验配置与结果口径，不扩展到无关的 PaddleDetection 功能。
