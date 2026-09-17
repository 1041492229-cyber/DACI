# DACI 项目结构

仓库只包含论文实验所需的复现入口、配置、统计代码和验证元数据；数据集与训练权重通过网盘提供，不纳入 Git 历史。

```text
reproduce.py              # 统一 CLI：prepare/check/split/train/eval/test/infer/analyse/verify
daci/
  detection.py            # 三个检测器的训练、评估、测试和推理封装
  pipeline.py             # CLI 编排与阶段运行记录
  splits.py               # 固定 seed 的 Pascal-VOC 分层划分生成器
  statistics.py           # DACI 的 L1/L2/L3、空间统计和表格输出
  verify.py               # 结果、哈希和阶段来源验证
configs/                  # 论文使用的三个 YAML 配置及其依赖
metadata/                 # 固定划分、论文期望值和验证记录
docs/                     # 安装、复现、验证和论文对齐说明
tests/                    # CPU-only 单元测试（不需要下载模型）
```

`analyse` 默认启用严格 provenance 检查：bbox JSON 必须有匹配的 `.meta.json`，F1 文件必须绑定同一份预测、checkpoint 和 split 哈希。历史结果若缺少这些 sidecar，必须重新运行 `test`/`infer` 生成，不能手工伪造元数据。
