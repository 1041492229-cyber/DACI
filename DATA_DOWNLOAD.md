# 数据集与模型下载

本仓库只保存代码、配置、元数据和教程。论文复现实验所需的图像与模型权重体积较大，保留在以下当前百度网盘链接中。请下载后使用 `python reproduce.py prepare` 完成解压、目录规范化与哈希核验；不要手工把旧目录复制到 `scripts/` 下。

## 当前下载链接

| 资产 | 百度网盘链接 | 提取码 | 用途 |
| --- | --- | --- | --- |
| `dataset.zip` | [下载数据集](https://pan.baidu.com/s/1jz9WLAvoZHW-iCcOpKoLzQ?pwd=cc7i) | `cc7i` | v837 检测基准、固定划分和村落/遗址空间分析图像。 |
| `models.zip` | [下载模型](https://pan.baidu.com/s/1D6gJhHjKKE-_466K89XmPQ?pwd=ptxx) | `ptxx` | Faster R-CNN、PP-YOLOE+、RT-DETR 的论文参考最佳权重。 |

下载后保留 ZIP 原文件，以便 `prepare` 根据 `metadata/assets.json` 和
`metadata/dataset_manifest.json` 检查其内容与哈希。若网盘端更新了文件，先更新相应元数据和发布说明，再把它作为新的论文复现资产使用。

当前发布包的登记值如下。`prepare` 会检查归档，`check --full-hashes` 会对解压资产执行更完整的检查：

| Archive | Bytes | SHA-256 |
| --- | ---: | --- |
| `dataset.zip` | 3,714,822,327 | `794d8014dc3c5fd21adba3ebb705f3c4e0c1d77a2f77fd6f5e6c628bb75e9414` |
| `models.zip` | 399,603,629 | `779a6ff89a49f6a75a109becf02b5001106c616d4adf2f0949760f1b777b9ae3` |

## 数据包内容

`dataset.zip` 应在整理后提供以下两类数据。

### 1. v837 检测基准

```text
dataset/manchu/
  JPEGImages/                 # 837 张已标注图像
  Annotations/                # Pascal VOC XML 标注
  labels.txt                  # 3 类标签
  infer_labels.json
  train_list.txt              # 670 张，seed=42
  val_list.txt                # 84 张，模型选择与论文 Table 5
  test_list.txt               # 83 张，论文 Table 6 和 Table 7
  split_report.txt
```

基准共有 3,598 个目标：独立烟囱 1,010、山墙屋顶 668、装饰性朝南窗 1,920。训练、验证、测试划分固定为 `670 / 84 / 83`，因此请勿自行改变列表后再将结果与论文数值比较。

### 2. DACI 空间分析图像

```text
dataset/manchu/
  hetuala（laochengchaoxian)_country/
  hetuala_country/
  shengli_country/
  yaozhan_country/
  dalishu_country/
  hekou_country/
  wangjia_country/
  zhengbaiqi_country/
  dingziyu_country/
  liujia_country/
  daqidongzhangzi_country/
  xiashaoguo_country/
  xitai_country/
  hetualagucheng_country/
```

前 13 个目录是村落图像集合，共 1,058 张；`hetualagucheng_country` 是赫图阿拉遗址集合，含 39 张。两者合计 1,097 张图像，是 DACI 排名、L1/L2/L3 和赫图阿拉比较的输入，不等同于 837 张标注检测基准。

## 模型包内容

`models.zip` 解压并规范化后必须得到下列规范路径：

```text
models/
  faster_rcnn/best_model/model.pdparams
  ppyoloe/best_model/model.pdparams
  rtdetr/best_model/model.pdparams
```

这三项是论文报告指标所使用的验证集最佳 checkpoint。自行训练的 checkpoint 位于 `<train-output>/checkpoints/<model>/best_model.pdparams`；推荐以 `--output runs/retrain` 隔离它们。随后将 `--models` 指向 `runs/retrain/checkpoints` 即可，不必重新命名或移动文件。

## 推荐准备流程

在仓库根目录运行：

```powershell
# 将实际下载位置替换为自己的路径。
python reproduce.py prepare `
  --dataset-zip C:\Users\you\Downloads\dataset.zip `
  --models-zip C:\Users\you\Downloads\models.zip

# 检查目录、文件清单和已登记哈希。
python reproduce.py check
python reproduce.py check --full-hashes
```

`prepare` 会将包内常见的顶层目录形式统一到 `dataset/manchu` 与 `models`。请不要假定 ZIP 解压根目录名称固定，也不要把模型放到旧的 `output/` 或 `analysis_output/` 目录。

`verify` 不用于资产准备；它在评估、测试、推理和 DACI 分析均完成后核验生成结果与论文参考记录。

## 手工检查（可选）

如果需要先检查文件是否存在，可使用：

```powershell
Get-Item dataset\manchu\train_list.txt, dataset\manchu\val_list.txt, dataset\manchu\test_list.txt
Get-Item models\faster_rcnn\best_model\model.pdparams
Get-Item models\ppyoloe\best_model\model.pdparams
Get-Item models\rtdetr\best_model\model.pdparams
```

资产完整性应以 CLI 的 `prepare`、`check` 和 `metadata/` 中的清单为准，而不是仅以压缩包文件大小为准。`verify` 不检查刚下载的 ZIP；它只在评估、测试、推理和分析产物齐全后核验生成结果。

## 下载或解压失败

- 使用百度网盘客户端或支持断点续传的工具下载大文件。
- 确认磁盘有足够空间同时容纳 ZIP 与解压后的资产。
- 若 `prepare` 报告缺少 `test_list.txt`、空间图像目录或某个模型权重，请重新下载完整包，而不是用旧版实验目录补齐。
- 若哈希校验失败，停止运行论文对照实验，保留错误输出并确认下载文件是否完整。

后续安装、GPU 运行时和复现实验命令见 [docs/INSTALL.md](docs/INSTALL.md) 与 [docs/REPRODUCE.md](docs/REPRODUCE.md)。
