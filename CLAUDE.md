# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a customized fork of **PaddleDetection** (Baidu's PaddlePaddle-based detection toolkit) adapted for **Manchu Architecture** detection. The model detects 3 architectural element classes:
- `detached chimney`
- `gable roof`
- `ornamental south-facing window`

The active model is **Faster R-CNN (ResNet50-vd + FPN)** trained on a VOC-format dataset.

## Common Commands

```bash
# Install dependencies
pip install -r requirements.txt
python setup.py install

# Train
python tools/train.py -c configs/manchu_faster_rcnn.yml

# Resume training from checkpoint
python tools/train.py -c configs/manchu_faster_rcnn.yml -r output/manchu_faster_rcnn/

# Evaluate (VOC mAP, 11-point interpolation)
python tools/eval.py -c configs/manchu_faster_rcnn.yml -o weights=output/best_model/best_model.pdparams

# Infer via the custom wrapper (single image or folder)
python my_infer.py

# Infer via PaddleDetection CLI
python tools/infer.py -c configs/manchu_faster_rcnn.yml \
  -o weights=output/best_model/best_model.pdparams \
  --infer_dir ./dataset/manchu/JPEGImages/

# Export model for deployment
python tools/export_model.py -c configs/manchu_faster_rcnn.yml \
  -o weights=output/best_model/best_model.pdparams
```

## Architecture

```
ppdet/
├── core/workspace.py      # Config loading (load_config) and object factory (create())
├── engine/trainer.py      # Trainer: orchestrates train/eval/predict loops
├── modeling/
│   ├── architectures/     # Full model definitions (FasterRCNN, YOLO, DETR, etc.)
│   ├── backbones/         # Feature extractors (ResNet, ViT, DarkNet, ...)
│   ├── necks/             # FPN, PAN, etc.
│   └── heads/             # Detection/classification heads
├── data/
│   ├── source/            # Dataset readers: VOCDataSet, COCODataSet, ImageFolder
│   └── transform/         # Augmentation pipeline
├── metrics/               # VOC mAP, COCO AP, MOT metrics
└── utils/
    ├── visualizer.py      # draw_bbox() — bbox drawing + label text rendering
    └── colormap.py        # Color palette used by visualizer
```

**Config system:** All experiments are driven by YAML configs with `_BASE_` inheritance. The active config is `configs/manchu_faster_rcnn.yml`, which inherits from `configs/faster_rcnn/faster_rcnn_r50_vd_fpn_1x_coco.yml`.

**Factory pattern:** Models, datasets, and transforms are instantiated via `ppdet.core.workspace.create()` — every registered class can be referenced by name in YAML.

## Project-Specific Files

| File | Purpose |
|------|---------|
| `my_infer.py` | `ManchuInferrer` wrapper around `Trainer.predict()` for easy inference |
| `configs/manchu_faster_rcnn.yml` | Active training/eval/infer config (VOC metric, 3 classes, batch=2) |
| `dataset/manchu/` | VOC-format dataset; split files: `train_list.txt`, `val_list.txt`; class list: `labels.txt` |
| `custom_voc_eval.py` | Custom VOC evaluation utilities |
| `ppdet/utils/visualizer.py` | Visualization entry point — modify `draw_bbox()` here to change colors or label rendering |

## Visualization Customization

To change detection box colors or label text, edit `ppdet/utils/visualizer.py`:
- **Color assignment**: `draw_bbox()` function, around line 107–110 — currently random per category
- **Label text**: line ~135, format `"{} {:.2f}".format(catid2name[catid], score)`
- **Font**: downloads `simfang.ttf` from BOS on first run (~line 91–94); supports UTF-8 (Chinese/English labels)

## Dataset & Config Notes

- Dataset format: **VOC XML** annotations
- Metric: **VOC mAP (11-point)**
- `TestDataset` uses `ImageFolder` with `dataset/manchu/infer_labels.json` (category ID mapping for inference)
- Training uses `batch_size=2` (tuned for 10 GB VRAM)
- Best model saved to `output/best_model/best_model.pdparams`
