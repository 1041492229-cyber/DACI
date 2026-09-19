# 实际验证记录与复现边界

本页记录 2026-09-06 至 2026-09-08 的 GPU/数值实验，以及 2026-09-19 的软件回归复核，而不是运行计划。完整发布权重数值实验已经重跑，训练管线通过短训练和续训检查；**本次没有重新完成三模型 100/300/100 epochs 的完整训练**。仓库继续保持 Private，论文发表后再由作者决定公开。

## 1. 已执行的检查

| 检查范围 | 实际执行量 | 结果 |
| --- | --- | --- |
| 发布数据准备 | 实际 ZIP 解压，固定划分，2,781 个文件的 SHA-256 与类别计数 | 通过 |
| 发布模型检查 | 三个最佳 checkpoint 的 SHA-256 | 全部匹配 |
| 验证集 mAP | 每模型 84 张，GPU | 三模型通过 |
| 测试集 P/R/F1 | 每模型 83 张，GPU；置信度 0.5/0.6/0.7 | 每类和 micro 指标匹配 |
| 村落/遗址推理 | 每模型 1,097 张，GPU；13 村落和 1 遗址 | 42 份集合预测齐全 |
| DACI 统计与最终核验 | CPU 重算 EWM、六方案、L1/L2/L3、Top-3、赫图阿拉分析 | 708 项数值比较通过，0 项不匹配 |
| 训练与验证检查 | 每模型 4 张训练、4 张验证，先 1 epoch，再分两次各续训 1 epoch | 反向传播、优化器、验证、最佳权重与 EMA 状态通过 |
| 新训练权重重载 | 每模型读取短训练生成的 best checkpoint，GPU 推理 2 张 | 三模型通过 |
| 独立 CPU 环境 | 新建 Windows Python 3.10 venv，分步安装两个 requirements 文件 | 安装、Paddle 自检、`pip check` 通过 |
| 独立 CPU 推理 | 发布 checkpoint，每模型 2 张 | 三模型通过 |
| 软件回归测试 | `python -m unittest discover -s tests -v` | 63 项通过（与 `metadata/validation/executed-validation.json` 一致） |
| 2026-09-19 发布回归 | 新增 test split 来源记录、F1 指标/来源哈希分离比较、论文 Table 5 和版本文档核对 | 代码与文档修订完成；需在读者机器上重新生成完整 test/infer 产物后执行最终 `verify` |

完整 GPU 实验采用固定发布权重，而不是短训练生成的低性能权重。短训练中的低 mAP 不参与论文结果或 DACI 计算。CPU 两图推理用于检验独立环境加载与执行能力，不等于完成了 CPU 全量检测。

## 2. 完整检测与 DACI 实测结果

| 模型 | 验证集 VOC 11-point mAP@0.5 | 测试集 micro F1，confidence=0.5 |
| --- | ---: | ---: |
| Faster R-CNN | 91.11% | 0.8514588859 |
| PP-YOLOE+ | 91.30% | 0.8524590164 |
| RT-DETR | 91.31% | 0.8492063492 |

| DACI 层级 | 实测值 | 接受条件 | 结果 |
| --- | ---: | --- | --- |
| L1：最低 Kendall tau | 0.5897435897 | >= 0.50 | 通过 |
| L2：最大 EWM 权重差 | 0.0363039188 | <= 0.10 | 通过 |
| L3：最低 Spearman rho | 0.7637362637 | >= 0.70 | 通过 |

3 个模型 × 6 种方案的全部 18 组 Top-3 集合一致。赫图阿拉的 EWM MASI 分别为 14.8942、20.3048、20.0930，排名为 10、9、11。论文误写的 S5/S6 参数、训练配置描述与 Table 13 度量名称按 [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md) 对齐，不通过改变历史配方来迁就文字误写。

## 3. 可审计的小体积记录

仓库提交以下记录，不提交图像、checkpoint、大型预测文件或论文框架图：

- [executed-validation.json](../metadata/validation/executed-validation.json)：实际运行量、逐阶段成功状态、日志/运行记录哈希、源码指纹、续训输入与输出权重哈希。
- [published-verification.json](../metadata/validation/published-verification.json)：708 项核验的实际值、参考值、容差和判断。
- [clean-cpu-packages.json](../metadata/validation/clean-cpu-packages.json)：独立 CPU 环境的实际已安装包版本；GPU 用户仍按 `requirements-gpu.txt` 安装 Paddle。
- [training-initialization-hashes.json](../metadata/validation/training-initialization-hashes.json)：短训练实际加载的三个上游初始化权重哈希。

这些文件记录维护者已执行的实验，不是读者缺少预测时可填充的结果。读者应自己运行 [REPRODUCE.md](REPRODUCE.md) 的完整命令，再以自己的 `runs/.../verification.json` 为准。

源码指纹对 UTF-8 源码的 CRLF 统一为 LF 后计算 SHA-256，避免 Git 换行转换造成无意义差异；配置和发布数据使用原始字节哈希。`local_artifact` 表示维护者本地日志位置，日志本体不随 Git 上传。可将生成结果的整个输出目录保留在自己的实验归档中，以便后续追溯。

## 4. 环境与尚未验证的范围

GPU 实验环境为 Windows、Python 3.10.20、PaddlePaddle GPU 3.3.0、NumPy 1.23.5、SciPy 1.15.3、RTX 5070 Ti Laptop 12 GB。驱动 572.96，`nvidia-smi` 报告 CUDA 12.8，Paddle GPU runtime 为 CUDA 12.9；这两个 CUDA 字段不是同一含义。RT-DETR 使用仓库自带的便携 Paddle 实现，没有编译或安装自定义 deformable-attention CUDA 扩展。

本次未验证以下事项，不能由前述成功状态推导出这些结论：

- 从初始化权重完整重新训练 100/300/100 epochs 后是否重现同一最佳 epoch、相同权重字节或完全相同指标。
- CPU 上完整重新训练或重跑全部验证/测试/空间图像。
- 任意其他显卡、CUDA、驱动、Python 版本以及 Linux/macOS 的完整模型执行。
- 百度网盘链接永久有效或匿名读者在仓库仍为 Private 时可以获取源码。

仓库的 Windows/Ubuntu CPU 单元测试工作流用于跨平台软件逻辑检查，不替代 GPU 实验或完整训练。工作流状态以 GitHub Actions 实际运行结果为准。

`v1.0.1` 修订版规范化了测试中的 Windows 8.3 短路径别名。初次远程测试发现 `RUNNER~1` 与 `runneradmin` 两种目录写法指向同一位置，而测试预期没有统一路径；此修订仅影响测试和记录，不改变检测器、统计公式、配置或论文参考结果。原 `v1.0.0` 标签保留，后续引用优先采用修订版。

## 5. 适合论文的复现声明

在仍为 Private 时，可表述为：“实验代码、固定数据划分、预训练模型与复现说明将在论文发表后开放。”实际改为 Public 后，可表述为：“本研究提供三模型训练、评估、推理和 DACI 分析代码、固定数据划分与参考权重；使用参考权重可复现报告的数值实验。”

不建议写成“任意电脑重新训练均能得到逐位相同的模型和结果”。代码可用性、发布权重数值核验、完整重训练和科学结论的适用范围应分别说明。
