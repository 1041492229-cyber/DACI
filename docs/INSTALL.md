# 安装与运行环境

本页从一台尚未配置项目环境的 Windows 电脑开始说明。仓库已经包含本研究需要的 PaddleDetection 实现和固定配置；**不要**再克隆最新版 PaddleDetection，也不需要执行 `python setup.py install` 才能使用统一复现 CLI。

本文档的统一复现入口始终是 `python reproduce.py`。`scripts/` 目录仅保留三个兼容训练包装器，不是独立实验实现。仓库在论文正式发表前保持 Private；`main` 为维护最新补丁的正式分支，历史 `master` 分支已删除。复现实验应固定到发布 tag（当前修订为 `v1.0.4`）并同时记录完整 commit SHA，不要仅依赖会继续更新的 `main`。

## 证据范围与平台

已在独立的 Windows CPU venv 中先安装 `requirements-cpu.txt`，再单独安装 `requirements.txt`，`pip check` 无依赖错误；截至 2026-09-18，63 项 unittest 全部通过。该环境已通过 Paddle/项目导入、运行时检查，以及 Faster R-CNN、PP-YOLOE+、RT-DETR 各两图 CPU 推理。这里只验证了 CPU 少量图像推理，没有将 CPU 全量检测或 CPU 训练列为已执行实验。

既有 Windows GPU 环境已完成三模型各 84 张验证图像、83 张测试图像和 1,097 张空间图像的完整检测。保存的预测在 CPU 上重新计算统计量并通过全部 708 项数值比较。三模型分别完成了 1 epoch 的 4 张训练/4 张验证短训练、再恢复增加 2 epochs，以及最佳权重重载后的两图推理；本轮没有重新执行 100/300/100 epochs 的完整训练。详细证据见 [VALIDATION.md](VALIDATION.md)。以下是 GPU 参考运行时：

| 项目 | 当前参考值 |
| --- | --- |
| 操作系统 | Windows |
| Python | 3.10.20 |
| PaddlePaddle GPU | 3.3.0 |
| Paddle GPU wheel 目标 | CUDA 12.9 (`cu129`) |
| `nvidia-smi` 的 CUDA 报告值 | 12.8 |
| NumPy | 1.23.5 |
| SciPy | 1.15.3 |
| GPU | NVIDIA RTX 5070 Ti Laptop GPU，12 GB |
| NVIDIA 驱动 | 572.96 |

PaddlePaddle GPU `3.3.0` 是运行时包版本；仓库附带的 PaddleDetection 源码版本占位值为 `0.0.0`，应另行记录仓库 commit，不能称为 PaddleDetection 3.3.0。驱动工具报告的 CUDA 12.8 与 Paddle wheel 的 CUDA 12.9 构建信息应分别保存。

目前仅有 Windows 参考环境的记录；Linux、macOS 和其他 CUDA/驱动组合尚未作为本仓库的安装路径验证。论文数值应使用发布的模型、固定数据划分和统一 CLI 进行核验；重新训练受 GPU 算子和随机性影响，不承诺逐位一致。

## 开始前的资源规划

以下是运行规划信息，不是论文方法要求，也不是经过压力测试得出的最低配置：

| 场景 | 规划建议 | 依据与说明 |
| --- | --- | --- |
| 发布 checkpoint 核验 | 建议 16 GB 以上系统内存、预留至少 20 GiB SSD 空间 | 这是便于下载、解压和保存结果的保守估算，不是已验证下限。 |
| GPU 检测/推理 | 参考环境为 12 GB 显存 | 12 GB 是已记录的参考 GPU，不代表其他显存容量一定不能运行。 |
| 三模型从头训练并保留各 epoch checkpoint | 建议预留 **250–300 GB** SSD 空间 | 权重、优化器、EMA、日志和中间输出会随训练轮数增长；100 GB 不宜作为保留全部 checkpoint 的建议值。 |

已登记的下载归档大小为 `dataset.zip` 3,714,822,327 bytes（约 3.46 GiB）和 `models.zip` 399,603,629 bytes（约 381 MiB）。解压后的文件和运行产物还需要额外空间，因此不要只按 ZIP 文件大小准备磁盘。

若计划用 GPU，请在安装前于 PowerShell 或命令提示符运行：

```powershell
nvidia-smi
```

它应显示 NVIDIA 驱动和 GPU。找不到该命令、没有 GPU，或不希望使用 GPU 时，请走 CPU 安装路径，并在每个检测命令中显式加上 `--device cpu`。

## 1. 获取仓库

任选一种方式。论文发表前需要已获授权的 GitHub 账号访问私有仓库；转为 Public 后才可匿名访问。建议仓库使用 `D:\DACI` 等短路径、Python 环境使用 `C:\envs\daci` 等短路径，避免 Paddle wheel 深层头文件触及 Windows 260 字符路径限制。

### 方式 A：使用 Git

先安装 Git for Windows，然后在 PowerShell（或 Windows Terminal 的 PowerShell 标签页）中执行以下命令。此处使用 Windows 路径语法，不要直接粘贴到 Git Bash：

```powershell
git clone --branch main --single-branch https://github.com/1041492229-cyber/DACI.git D:\DACI
cd D:\DACI
```

### 方式 B：下载 ZIP

在已获访问权限的 GitHub 仓库页面选择 `main`，点击 **Code -> Download ZIP**，解压到短目录，例如：

```powershell
cd D:\DACI
```

无论采用哪种方式，后续命令都必须在包含 `reproduce.py` 的目录运行。

## 2. 安装 Conda 并打开终端

推荐安装 [Miniconda](https://docs.conda.io/projects/miniconda/en/latest/)。安装完成后有两种终端选择：

1. 打开开始菜单中的 **Miniconda Prompt** 或 **Anaconda Prompt**，可直接使用 `conda`；
2. 希望继续在普通 PowerShell 中工作时，先运行一次 `conda init powershell`，关闭并重新打开 PowerShell。该命令会修改 PowerShell 的启动配置；不希望修改配置时，请使用 Conda Prompt。

在已能识别 `conda` 的终端中创建项目环境：

```powershell
conda create --prefix C:\envs\daci python=3.10 -y
conda activate C:\envs\daci
python -m pip install --upgrade pip
```

## 3. 安装 Python 依赖

GPU 路径使用已记录的 Paddle CUDA 12.9 wheel 索引：

```powershell
python -m pip install -r requirements-gpu.txt
python -m pip install -r requirements.txt
```

CPU 路径使用下列命令替代第一行；随后仍需安装通用依赖：

```powershell
python -m pip install -r requirements-cpu.txt
python -m pip install -r requirements.txt
```

`requirements-gpu.txt` 固定 `paddlepaddle-gpu==3.3.0`，而 `requirements-cpu.txt` 固定 CPU 包 `paddlepaddle==3.3.0`。两组安装命令必须分开执行：Paddle 专用索引用于 Paddle wheel，通用依赖随后安装。若你的 GPU、驱动或系统无法安装该 GPU wheel，请按 PaddlePaddle 官方安装矩阵选择兼容构建后，再安装 `requirements.txt`。

统一 CLI 不要求安装外部编译器或编译 CUDA 扩展。RT-DETR 使用仓库中的便携算子回退实现；无需执行 `ppdet/.../ext_op` 下的编译步骤。CPU 的已验证范围以本页开头及 [VALIDATION.md](VALIDATION.md) 为准。

## 4. 在下载资产前检查 Python 环境

此阶段只检查 Python 包，不运行 `reproduce.py check`；后者同时要求数据集和发布模型已经就位。

```powershell
python -m pip check
python -c "import paddle; print('Paddle:', paddle.__version__); print('CUDA build:', paddle.device.is_compiled_with_cuda())"
python -c "import numpy, scipy, yaml; print('NumPy:', numpy.__version__); print('SciPy:', scipy.__version__)"
```

GPU 用户可额外确认 Paddle 能选择 GPU：

```powershell
python -c "import paddle; paddle.set_device('gpu'); print('Device:', paddle.get_device()); print(float(paddle.to_tensor([2.0]).sum().numpy()))"
```

若使用 CPU，则改为：

```powershell
python -c "import paddle; paddle.set_device('cpu'); print('Device:', paddle.get_device()); print(float(paddle.to_tensor([2.0]).sum().numpy()))"
```

## 5. 下载、准备并检查实验资产

按 [DATA_DOWNLOAD.md](../DATA_DOWNLOAD.md) 下载 `dataset.zip` 与 `models.zip`。从仓库根目录运行：

```powershell
python reproduce.py prepare `
  --dataset-zip C:\Users\you\Downloads\dataset.zip `
  --models-zip C:\Users\you\Downloads\models.zip
```

`prepare` 完成后才运行统一资产与运行时检查。GPU 用户执行：

```powershell
python reproduce.py check --full-hashes --runtime --device gpu
```

CPU 用户执行：

```powershell
python reproduce.py check --full-hashes --runtime --device cpu
```

`check` 会检查标准数据集、固定 split、空间图像集合和模型路径；`--full-hashes` 增加完整哈希检查，`--runtime` 增加 Paddle 运行时检查。若失败，请先修复下载或环境问题，再开始耗时实验。

`verify` 不用于资产准备。它只能在评估、测试、空间推理和 DACI 分析都已产生结果后，用于核验这些结果；具体顺序见 [REPRODUCE.md](REPRODUCE.md)。

## 常见问题

### GPU 内存不足或没有可用 GPU

- 已发布权重的评估、测试和推理可逐个运行，例如 `--model frcn`。
- CPU 运行请在每个检测命令中加入 `--device cpu`，例如 `python reproduce.py eval --model frcn --split val --device cpu`。
- 从头训练默认使用论文对应的训练配方；如需调整 batch size 或 YAML，请将该运行标记为扩展实验，不要将它与论文参考值直接等同。

### 不能导入 `paddle` 或 `daci`

- 确认当前终端已执行 `conda activate C:\envs\daci`。
- 确认命令在包含 `reproduce.py` 的仓库根目录运行。
- 重新安装与硬件匹配的 Paddle requirements，然后运行第 4 节的独立导入检查；资产准备完成后再运行 `python reproduce.py check --runtime --device gpu` 或 `--device cpu` 获取完整错误信息。

### Windows 路径

如果安装 Paddle 时出现 `WinError 206`、路径过长或深层头文件无法创建，请使用上文的短环境路径重新创建环境；仅缩短仓库路径不能缩短 Python 环境内部的 Paddle 头文件路径。

PowerShell 中带空格或中文的路径请加引号：

```powershell
python reproduce.py prepare `
  --dataset-zip "D:\下载目录\dataset.zip" `
  --models-zip "D:\下载目录\models.zip"
```

### 首次训练下载预训练权重

三个 YAML 各自指定预训练 URL。首次训练需要联网；这些预训练权重与百度网盘提供的论文最佳模型用途不同。若需要断网训练，请将对应 `.pdparams` 文件保存到本地，并在训练命令中使用 `--pretrain-weights <本地文件>` 覆盖 URL（见 [REPRODUCE.md](REPRODUCE.md)）；仅把文件放入缓存目录不能保证 PaddleDetection 跳过 URL 元数据校验。

### `numba` / PPTracking 警告

导入时若出现缺少 `numba` 导致 PPTracking 不可用的警告，它涉及跟踪模块，不属于本研究的目标检测和 DACI 流程；可忽略该警告。应根据命令退出码、`run.json` 和实际产物判断是否成功。

下一步请阅读 [REPRODUCE.md](REPRODUCE.md)，按“准备、检查、评估、测试、推理、分析、核验”的顺序完成论文相关实验。
