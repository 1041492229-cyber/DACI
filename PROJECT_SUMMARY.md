# DACI 项目摘要

## 研究目标

本项目实现并复现 DACI（Detector-Agnostic Composite Index）论文的核心实验。论文发表前仓库保持 Private，发表后再开放；`main` 是维护最新补丁的正式分支，历史 `master` 分支已删除，当前修订 tag 为 `v1.0.4`，请按该版本引用并记录实际 commit。DACI 将三种架构不同的检测器作为独立见证者，而不是将检测框做融合：

1. Faster R-CNN、PP-YOLOE+ 和 RT-DETR 分别检测三类满族建筑特征；
2. 对 13 个村落的检测计数进行 Min-Max 归一化与熵权法（EWM）加权；
3. 计算各检测器下的村落级综合指数和排名；
4. 使用 L1、L2、L3 检查权重方案与检测器替换下的稳健性。

## 论文实验资产

| 资产 | 当前口径 |
| --- | --- |
| 检测类别 | 独立烟囱、山墙屋顶、装饰性朝南窗。 |
| 标注基准 | 837 张图像、3,598 个目标。 |
| 固定划分 | train 670 / val 84 / test 83，seed 42。 |
| 村落分析 | 13 个村落、1,058 张图像。 |
| 赫图阿拉遗址分析 | 39 张遗址图像；与现代村集合共同构成 1,097 张空间推理图像。 |
| 发布权重 | 三个验证集最佳 checkpoint，下载后位于 `models/`。 |

数据和权重从当前百度网盘链接获取，见 [DATA_DOWNLOAD.md](DATA_DOWNLOAD.md)。代码仓库不提交大体积图像、权重或生成结果；`prepare` 与 `check` 使用 `metadata/` 清单确认资产对应关系，`verify` 在生成完整实验产物后核验结果。

## 论文参考检测结果

| Detector | Validation peak VOC mAP@0.5 | Peak epoch | Test micro F1 (confidence 0.5) |
| --- | ---: | ---: | ---: |
| Faster R-CNN | 91.11% | 51 / 100 | 0.851 |
| PP-YOLOE+ (m) | 91.30% | 244 / 300 | 0.852 |
| RT-DETR (r50vd) | 91.31% | 33 / 100 | 0.849 |

Table 5 的 mAP 来自 84 张验证集；Table 6 的 P/R/F1 来自固定的 83 张测试集。二者不能互换解释。

## DACI 参考检查

| 层级 | 含义 | 论文参考值 | 默认接受阈值 |
| --- | --- | ---: | ---: |
| L1 | 同一检测器下六种权重方案的最小 Kendall tau | 0.590 | >= 0.50 |
| L2 | 三检测器 EWM 权重的最大差值 | 0.036 | <= 0.10 |
| L3 | EWM 村落排名的最小 Spearman rho | 0.764 | >= 0.70 |

三个检测器的烟囱 EWM 权重分别为 `0.7073`、`0.6767`、`0.6710`。赫图阿拉遗址相对邻近现代村的烟囱密度比分别为 `10.34x`、`9.14x`、`5.90x`。

## 运行入口

统一入口为：

```powershell
python reproduce.py prepare --dataset-zip <dataset.zip> --models-zip <models.zip>
python reproduce.py check --runtime --full-hashes --device gpu
python reproduce.py eval --model all --split val --device gpu
python reproduce.py test --model all --device gpu
python reproduce.py infer --model all --device gpu
python reproduce.py analyse --model all
python reproduce.py verify --mode published
```

完整操作顺序和重训练说明见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。运行时与安装说明见 [docs/INSTALL.md](docs/INSTALL.md)。

## 当前范围

- 支持论文数值实验的资产准备、检测、评估、阈值比较、村落推理、DACI 分析与参考核验。
- 使用仓库中已固定的 PaddleDetection 配置，不依赖上游最新克隆。
- 新训练运行应记录环境、随机种子、配置和输出目录；它用于方法再现，不应被描述为对已发布结果的逐位复制。
- 论文框架图和排版源不属于本仓库的数值复现输入；教程不会把它们列为已上传资产。
- 已确认保留原始 L1 S5/S6 计算并据此更正稿件 Table 4 误写；论文源文件已同步修订，其他文字对齐项记录在 [docs/MANUSCRIPT_ALIGNMENT.md](docs/MANUSCRIPT_ALIGNMENT.md)。
- 完整 GPU 检测与 CPU 统计重算已通过 708 项数值核验，三模型短训练及恢复检查通过；完整 100/300/100 epochs 重训未在本轮执行，详见 [docs/VALIDATION.md](docs/VALIDATION.md)。
