# `scripts/` 的定位

本目录保留项目演进中的历史辅助代码，便于追溯早期分析、可视化和实验准备过程。它**不是**论文 v837 的公开复现 API，也不是用户教程的运行入口。

论文相关的公开工作流一律从仓库根目录调用：

```powershell
python reproduce.py prepare --dataset-zip <dataset.zip> --models-zip <models.zip>
python reproduce.py check
python reproduce.py eval --model all --split val --device gpu
python reproduce.py test --model all --device gpu
python reproduce.py infer --model all --device gpu
python reproduce.py analyse --model all
```

完整顺序、输入和输出约定见 [../docs/REPRODUCE.md](../docs/REPRODUCE.md)。不要把历史脚本的硬编码路径、旧结果目录或旧数据口径当作 v837 教程支持的输入。

## 训练包装器

`scripts/training/` 中的三个 Bash 文件是兼容包装器，而非独立训练实现：

```text
scripts/training/train_faster_rcnn.sh  -> python reproduce.py train --model frcn
scripts/training/train_ppyoloe.sh      -> python reproduce.py train --model ppyoloe
scripts/training/train_rtdetr.sh       -> python reproduce.py train --model rtdetr
```

它们默认请求 GPU；附加参数会原样传递给统一 CLI。例如，在 Git Bash、WSL 或其他 Bash 环境中可运行：

```bash
bash scripts/training/train_faster_rcnn.sh --output runs/retrain --seed 42
bash scripts/training/train_faster_rcnn.sh --device cpu --dry-run
```

普通 Windows PowerShell 用户应直接运行 `python reproduce.py train ...`，无需依赖 Bash 包装器。

## 历史脚本的限制

- 不承诺所有历史脚本都能复现论文 v837 数值、目录布局或当前配置。
- 不以 `scripts/` 的单独输出作为发布 checkpoint 参考核验的依据；`verify` 只读取统一 CLI 已生成的 `runs/` 产物。
- 新增或修复论文相关实验时，应优先扩展 `reproduce.py` 与 `daci/`，并更新对应测试和公开教程，而不是把新的公共行为隐藏在历史脚本中。
