# `scripts/` 目录说明

正式复现入口是仓库根目录的 `python reproduce.py`。本目录只保留三个兼容训练包装器：

```text
training/train_faster_rcnn.sh  -> python reproduce.py train --model frcn
training/train_ppyoloe.sh      -> python reproduce.py train --model ppyoloe
training/train_rtdetr.sh       -> python reproduce.py train --model rtdetr
```

它们默认请求 GPU，并将附加参数传给统一 CLI；Windows PowerShell 用户可直接运行 `python reproduce.py train ...`，无需 Bash 包装器。早期分析、评估、推理、可视化和数据准备脚本已从正式发布分支移除，以免旧路径和旧实验口径被误用。
