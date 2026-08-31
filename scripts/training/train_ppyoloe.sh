#!/bin/bash
# Train PP-YOLOE+ model for Manchu Architecture Detection
# 训练PP-YOLOE+模型用于满族建筑检测

python tools/train.py -c configs/manchu_ppyoloe.yml

# Resume training from checkpoint (取消注释以从检查点恢复训练)
# python tools/train.py -c configs/manchu_ppyoloe.yml -r output/PP-YOLOE/
