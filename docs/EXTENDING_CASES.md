# 扩展 DACI 案例：检测其他建筑类型

本指南说明如何将另一种建筑或新的建筑构件纳入独立案例。新案例不能直接复用满族/徽州的标签映射或村落分母；先固定标签定义与数据，再接入模型和统计流程。数据集、模型权重及大文件仍按仓库的网盘政策保存，不提交到 GitHub。

## 修改位置速查

若要让项目检测另一类建筑，至少需要同步处理以下位置；漏改类别映射会导致模型输出的类别 ID 被解释成错误的建筑特征。

1. **标注与标签表**：`dataset/<case>/Annotations/*.xml` 中的对象名必须与 `labels.txt` 逐字一致；`labels.txt` 行序定义从 0 开始的类别 ID。
2. **推理类别表**：`dataset/<case>/infer_labels.json` 的 `categories` 必须使用相同 ID 和名称。
3. **模型配置**：创建 `configs/<case>_{faster_rcnn,ppyoloe,rtdetr}.yml`，设置正确的 `num_classes`、数据目录、split 文件和标签表。当前案例注册器要求三个配置键都存在且文件可读；实际只运行单个模型时，该模型的 YAML 必须正确，其他两个仍需保留有效配置文件。
4. **案例元数据**：新增 `metadata/cases/<case>.json`，声明类别顺序、ID 到 DACI 特征的映射、模型配置、模型名/训练轮数、split 样本数和验证参数。当前加载器即使在 detector-only 模式也要求焦点特征与 S5/S6 权重字段；它们是接口校验要求，不代表已执行空间分析。
5. **案例注册与 CLI**：在 `daci/cases.py` 注册新案例文件，并在 `daci/pipeline.py`、`daci/detection.py` 的 `--case` 选项中加入新 ID。当前支持列表是显式写在代码中的。
6. **回归检查与教程**：在 `tests/` 覆盖标签映射、配置闭包、数据检查和新案例 CLI；更新 README、数据准备说明及本案例操作教程。

数据准备阶段还应抽查 XML 的 `<size>` 与图像实际尺寸/方向一致，并确认所有 bounding box 有效且处于图像边界内。`reproduce.py check` 核验配对文件、split、类别名和案例图像清单，但不代替完整的框坐标质检。

## A. 仅训练并检测新类别

若目标只是得到新类别的检测模型和图像预测（训练、验证、测试、单图/目录推理），至少需要
以下一致配置。当前 CLI 在载入任何案例时也会校验 `focus_feature` 和 S5/S6 权重；因此即使
暂不执行空间统计，案例 JSON 也必须提供这些字段，但不应据此声称已运行完整 DACI。

| 修改位置 | 必须保持一致的内容 |
| --- | --- |
| `dataset/<case>/Annotations/*.xml` | 每个 XML 的 `<object><name>` 必须精确匹配标签名称；框坐标必须对应 JPEG 实际方向和像素尺寸。 |
| `dataset/<case>/labels.txt` | 每行一个类别，行序就是模型类别 ID：第 1 行为 ID 0，第 2 行为 ID 1，依此类推。 |
| `dataset/<case>/infer_labels.json` | `categories[].id` 与 `labels.txt` 的 0-based 类别 ID 一致，`name` 完全相同。 |
| `configs/<case>_{faster_rcnn,ppyoloe,rtdetr}.yml` | 三份配置键都必须登记且文件可读取；实际运行的模型配置须设置正确的 `num_classes`，并在训练集和验证集使用该案例的 `dataset_dir`、split 文件和 `label_list: labels.txt`。测试/推理类别表也要对应。只运行一种模型时，可以只训练/评估/推理该模型，但不能省略其余两个注册配置键。 |
| split 文件 | `train_list.txt`、`val_list.txt`、`test_list.txt` 只列出该案例中配对且已核验的图像与 XML。使用固定 seed 生成并保留报告。 |
| `metadata/cases/<case>.json` | `load_case` 要求 `labels`、`class_id_to_feature`、完整的三项 `configs`、`focus_feature` 和 `sensitivity_weights`。统一 CLI 的数据检查及训练/评估/测试还需要 `splits`（train/val/test 样本数）；训练某模型时还需要该模型的 `models`（显示名称和训练轮数）。`villages` 必须存在：detector-only 可设为空列表并用 `infer --infer-dir`，使用案例清单推理或进行完整 DACI 时则需逐村登记。 |
| CLI 案例注册 | 在 `daci/cases.py` 注册案例文件；并将新 ID 加入 `daci/pipeline.py` 与 `daci/detection.py` 的 `--case` 选项。当前这两个 CLI 的案例选项是显式列出的。 |

类别顺序必须在 XML 名称、`labels.txt`、`infer_labels.json`、三份 YAML 及案例统计映射之间保持一致。不能只改 `num_classes` 或仅更名预测标签，否则模型输出 ID 会被解释成错误的建筑特征。

仅完成检测时，可运行 `check`、`train`、`eval`、`test` 和 `infer --infer-dir <照片目录>`。
案例 JSON 中将 `villages` 设为空列表，不创建建筑数量分母，也不运行 EWM/L1/L2/L3；当前
`verify --mode retrained` 是完整案例验证器，要求三个模型、村落推理及完整 DACI 输出，因此
不能用于 detector-only 运行。即使不做空间分析，仍须提供类别映射、三项配置键、焦点特征、
S5/S6 权重及 split 数量等 CLI 所需元数据。若要让 `infer` 按案例清单自动遍历村落照片，
需在 `villages` 中列出每个照片目录、准确图像数和图像清单；只有完整 DACI 的特征率计算
才进一步需要经研究者确认的 `n_buildings`。

## B. 运行完整 DACI 空间分析

除 A 节要求的最小字段外，完整 L1/L2/L3 还必须在 `metadata/cases/<case>.json` 声明案例的完整分析口径：

- `labels`、`class_id_to_feature`：检测类别 ID 到 DACI 特征名称的映射；ID 必须从 0 连续编号。
- `feature_order`：可选；若省略，按类别 ID 顺序推导。若显式提供，必须包含每个特征且不重复。
- `configs`、`models`、`splits`：三模型 YAML 文件名、模型标识/训练轮数以及固定 train/val/test 样本数。
- `villages`：完整 DACI 才需声明每个村落的 `folder`、显示名、精确图像数、`expected_image_keys` 和经核实的 `n_buildings`。`n_buildings` 是特征率的建筑分母，必须由研究者提供，不能用图片数替代。
- `focus_feature`、`sensitivity_weights`、`thresholds`：预先确定焦点特征、各方案权重与接受阈值。代码当前要求 S5 焦点权重为 0.60、S6 为 0.35，且每套权重非负并合计为 1；若研究设计需要不同的固定值，应同步修改 `daci/cases.py`、`daci/case_statistics.py` 中的校验和相应测试，不可只改 JSON。
- `known_historical_leakage`：如有已知重复、泄漏或非独立观测限制，需如实记录；统计层通过不能替代独立性证据。

同时应在 `tests/` 添加案例定义、类别映射、split、村落清单/分母、统计输出及来源验证测试；更新 README 与案例操作教程。先跑数据检查与三模型 smoke 测试，通过后再执行正式训练。只有完整 DACI 案例才应运行 `analyse` 和 `verify --mode retrained`；若统计阈值未通过，应如实报告失败，而不是通过调整阈值使其通过。

## C. 新案例的运行顺序

以下先把 `$case`、`$data`、`$out` 和权重变量改成真实值；`$case` 必须先在前述注册文件中添加。
`$out` 必须是一个新的空目录；每次独立实验建议使用新的输出名。在仓库根目录使用
[安装教程](INSTALL.md) 配好的 Python 环境：

```powershell
$py = (Get-Command python).Source
$case = "new_case"
$data = "D:\data\new_case"
$out = "runs\new_case_daci_run1"  # 每个新运行使用未占用的目录
if (Test-Path $out) { throw "输出目录已存在，请换一个新目录：$out" }
function Invoke-Daci {
  & $py reproduce.py @args
  if ($LASTEXITCODE -ne 0) { throw "DACI 命令失败，退出码：$LASTEXITCODE" }
}

Invoke-Daci split --case $case --dataset $data --output $data --seed 42
Invoke-Daci check --case $case --dataset $data --runtime --device gpu

# 每个模型分别训练，填入与该模型架构兼容的预训练 .pdparams。
Invoke-Daci train --case $case --model frcn --dataset $data --output $out --device gpu --seed 42 --pretrain-weights "D:\weights\frcn.pdparams"
Invoke-Daci train --case $case --model ppyoloe --dataset $data --output $out --device gpu --seed 42 --pretrain-weights "D:\weights\ppyoloe.pdparams"
Invoke-Daci train --case $case --model rtdetr --dataset $data --output $out --device gpu --seed 42 --pretrain-weights "D:\weights\rtdetr.pdparams"

$models = Join-Path $out "checkpoints"
Invoke-Daci eval --case $case --model all --dataset $data --models $models --output $out --device gpu --split val
Invoke-Daci test --case $case --model all --dataset $data --models $models --output $out --device gpu
Invoke-Daci infer --case $case --model all --dataset $data --models $models --output $out --device gpu
Invoke-Daci analyse --case $case --model all --dataset $data --output $out
Invoke-Daci verify --case $case --mode retrained --dataset $data --output $out
```

不要在有失败的命令后继续把旧结果当作当前结果。每个阶段均应检查退出码及其 `run.json`/来源元数据；只有最终 `verification.json` 通过，才可称该案例的训练、验证、测试、推理与统计来源闭环。新案例结果属于新域辅助实例化，不自动等同于论文主数据集的验证结果，也不能据此宣称普遍有效或因果关系。
