#!/bin/bash
# Train Faster R-CNN model for Manchu Architecture Detection
# 训练Faster R-CNN模型用于满族建筑检测

python tools/train.py -c configs/manchu_faster_rcnn.yml

# Resume training from checkpoint (取消注释以从检查点恢复训练)
# python tools/train.py -c configs/manchu_faster_rcnn.yml -r output/manchu_faster_rcnn/
