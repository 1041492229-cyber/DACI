#!/bin/bash
# Train RT-DETR model for Manchu Architecture Detection
# 训练RT-DETR模型用于满族建筑检测

python tools/train.py -c configs/manchu_rtdetr.yml

# Resume training from checkpoint (取消注释以从检查点恢复训练)
# python tools/train.py -c configs/manchu_rtdetr.yml -r output/RT-DETR/
