# DACI 开发与复现说明

本仓库服务于 DACI 论文的 v837 数值实验。优先维护统一 CLI 和清晰、可审计的实验资产路径；不要把历史脚本的路径或旧版实验口径重新引入新教程。

## 研究约束

- 三类标签的顺序为：`detached chimney`、`gable roof`、`ornamental south-facing window`。
- 标注检测基准是 837 张图像、3,598 个对象，固定 split 为 670 train / 84 val / 83 test，seed 42。
- DACI 的空间分析使用 13 个村落（1,058 图像）和赫图阿拉遗址（39 图像）。
- 三个检测器是独立见证者，不做跨模型框融合。
- 论文数值的事实来源是 `metadata/paper_v837.json`、`metadata/assets.json`、`metadata/dataset_manifest.json` 与 `metadata/reference/`。

## 支持的入口

从仓库根目录使用：

```powershell
python reproduce.py prepare --dataset-zip <dataset.zip> --models-zip <models.zip>
python reproduce.py check --runtime --full-hashes --device gpu
python reproduce.py eval --model all --split val --device gpu
python reproduce.py test --model all --device gpu
python reproduce.py infer --model all --device gpu
python reproduce.py analyse --model all
python reproduce.py verify --mode published
```

统一 CLI 使用：

```text
dataset/manchu              # 默认数据根；--data 是 --dataset 的别名
models                      # 默认发布 checkpoint 根
runs/paper                  # 默认发布 checkpoint 评估输出根
runs/retrain/checkpoints    # 推荐的重新训练 checkpoint 根
```

不要在新的文档或代码路径中依赖 `scripts/*/analysis_output`、`output/` 或临时工作目录。`scripts/` 仅保留兼容训练包装器，而非论文 v837 的公共 API。

## 运行时

当前记录的参考环境：Windows、Python 3.10.20、Paddle GPU 3.3.0、Paddle `cu129` wheel、NumPy 1.23.5、SciPy 1.15.3，以及 12 GB NVIDIA GPU。`nvidia-smi` 的驱动报告值和 wheel 目标需分开记录；见 `docs/MANUSCRIPT_ALIGNMENT.md`。安装顺序：

```powershell
python -m pip install -r requirements-gpu.txt   # 或 requirements-cpu.txt
python -m pip install -r requirements.txt
```

项目已经包含需要的 PaddleDetection 代码和基础 YAML；不要要求用户再克隆上游最新 PaddleDetection，也不把 `setup.py install` 写为统一 CLI 的前置条件。

## 模型与输出约定

发布模型的规范路径：

```text
models/faster_rcnn/best_model/model.pdparams
models/ppyoloe/best_model/model.pdparams
models/rtdetr/best_model/model.pdparams
```

`test` 必须生成该模型自己的 `per_class_f1.json` 和
`threshold_ablation.json`。`infer` 默认对 14 个空间集合生成 bbox JSON。
`analyse` 必须要求完整的 42 份 bbox JSON 和三份模型自身 F1 输入，不允许用其他检测器的 F1 作为替代。

常用产物约定：

```text
<output>/evaluation/<model>/<split>/metrics.json
<output>/test/<model>/per_class_f1.json
<output>/test/<model>/threshold_ablation.json
<output>/bboxes/<model>__<collection>.json
<output>/analysis/
<train-output>/checkpoints/<model>/best_model.pdparams
```

## 开发检查

- 修改 CLI、路径解析、指标计算或 DACI 统计前，阅读对应 `metadata/` 定义。
- 对新代码添加或更新 `tests/`，优先运行与修改范围对应的测试。
- 在资产准备完成后使用 `python reproduce.py check --runtime --device gpu`（CPU 为 `--device cpu`）进行低成本接口检查；耗时 GPU 训练或批量推理需明确获得请求范围支持。
- `verify` 仅在已生成评估、测试、推理和分析产物后运行。默认模式核验发布 checkpoint 参考值；重新训练结果使用 `--mode retrained`，检查产物和接受阈值而不是强制与历史峰值完全相等。
- 文档应明确区分“发布 checkpoint 参考核验”和“新训练的方法再现”。

## 文档边界

用户面向的教程为中文优先，入口是 `README.md`、`DATA_DOWNLOAD.md`、`docs/INSTALL.md` 和 `docs/REPRODUCE.md`。教程只涵盖论文相关的数值实验；不要宣传未上传的框架图、论文排版源或无关 PaddleDetection 功能为可复现资产。稿件与实际配方不一致时，维护 `docs/MANUSCRIPT_ALIGNMENT.md`，不要静默改写历史输出或宣称二者完全相同。
