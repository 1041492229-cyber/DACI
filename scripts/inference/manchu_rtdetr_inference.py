# -*- coding: utf-8 -*-
"""
manchu_rtdetr_inference.py

Run the trained RT-DETR model on every village folder under dataset/manchu/,
count detections per (village, feature) at confidence >= 0.5, and write a
JSON file that mirrors the hardcoded `village_data` dict in manchu_analysis.py.

This gives us a detector-swapped copy of the per-village counts so the
downstream MASI / sensitivity / Hetu-Ala analyses can be re-run on top of
RT-DETR outputs.

Output:
  analysis_output/RT-DETR_MASI/village_counts_rtdetr.json
  analysis_output/RT-DETR_MASI/inference_report.txt
"""

import os
import sys
import json
import warnings
import logging
import io
from pathlib import Path
from collections import defaultdict

# silence Windows GBK console + Paddle init spam BEFORE importing paddle
if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['FLAGS_cudnn_skip_version_check'] = '1'
warnings.filterwarnings('ignore')
logging.getLogger('paddle').setLevel(logging.ERROR)

import paddle
from ppdet.core.workspace import load_config, create
from ppdet.engine import Trainer

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw): return x

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset' / 'manchu'
OUT_DIR = ROOT / 'analysis_output' / 'RT-DETR_MASI'
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG  = 'configs/manchu_rtdetr.yml'
WEIGHTS = str(ROOT / 'output' / 'RT-DETR' / 'best_model.pdparams')
CONF_THRESH = 0.5

# ── Village -> folder mapping (must match manchu_analysis.py village list) ──
# Each entry: (CN name, EN name, region CN, folder name under dataset/manchu/)
VILLAGES = [
    ('老城朝鲜村',   'Laocheng',         '辽宁东北', 'hetuala（laochengchaoxian)_country'),
    ('赫图阿拉村',   'Hetu Ala',         '辽宁东北', 'hetuala_country'),
    ('胜利村',       'Shengli',          '辽宁东北', 'shengli_country'),
    ('腰站村',       'Yaozhan',          '辽宁东北', 'yaozhan_country'),
    ('大梨树村',     'Dalishu',          '辽宁东南', 'dalishu_country'),
    ('河口村',       'Hekou',            '辽宁东南', 'hekou_country'),
    ('王家村',       'Wangjia',          '辽宁东南', 'wangjia_country'),
    ('正白旗村',     'Zhengbaiqi',       '辽宁东南', 'zhengbaiqi_country'),
    ('丁字峪村',     'Dingziyu',         '辽宁中部', 'dingziyu_country'),
    ('刘家村',       'Liujia',           '辽宁中部', 'liujia_country'),
    ('大齐东杖子村', 'DaqiDongZhangzi',  '辽宁西部', 'daqidongzhangzi_country'),
    ('下烧锅村',     'Xishaoguo',        '辽宁西部', 'xiashaoguo_country'),
    ('戏台村',       'Xitai',            '辽宁西部', 'xitai_country'),
]

# Hetu Ala paired comparison: ruins (inside scenic area) vs residential
HETU_ALA_RUINS = ('hetualagucheng_country', 'Hetu Ala Ruins')

# Building counts are field-measured constants (same as manchu_analysis.py)
BUILDING_COUNT = {
    '老城朝鲜村': 23, '赫图阿拉村': 53, '胜利村': 60, '腰站村': 67,
    '大梨树村': 18, '河口村': 82, '王家村': 16, '正白旗村': 16,
    '丁字峪村': 36, '刘家村': 21,
    '大齐东杖子村': 24, '下烧锅村': 17, '戏台村': 30,
}

# Label order MUST match dataset/manchu/labels.txt:
#   0: detached chimney  1: gable roof  2: ornamental south-facing window
CLASS_NAMES_CN = ['分离式烟囱', '硬山顶', '装饰性南窗']


# ════════════════════════════════════════════════════════════════
# Model loader
# ════════════════════════════════════════════════════════════════
def build_trainer():
    cfg = load_config(CONFIG)
    cfg.weights = WEIGHTS

    trainer = Trainer(cfg, mode='test')
    trainer.load_weights(WEIGHTS)

    # patch like custom_voc_eval.py — avoid dataset attribute errors
    def fallback_getattr(instance, name):
        if 'epoch' in name or 'scheduler' in name:
            return 0
        raise AttributeError(f"'{type(instance).__name__}' has no attribute '{name}'")
    trainer.dataset.__class__.__getattr__ = fallback_getattr

    return trainer, cfg


# ════════════════════════════════════════════════════════════════
# Inference + counting on one folder
# ════════════════════════════════════════════════════════════════
def count_folder(trainer, folder_path, conf_thresh=CONF_THRESH):
    """
    Return dict {class_idx: count} aggregating high-confidence detections
    over all .jpg/.png images in folder_path.
    """
    img_paths = sorted([str(p) for p in folder_path.glob('*.jpg')] +
                       [str(p) for p in folder_path.glob('*.png')] +
                       [str(p) for p in folder_path.glob('*.jpeg')])
    if not img_paths:
        return {}, 0

    trainer.dataset.set_images(img_paths)
    trainer.model.eval()
    data_loader = create('TestReader')(trainer.dataset, 0)

    counts = defaultdict(int)

    with paddle.no_grad():
        for data in data_loader:
            outs = trainer.model(data)
            bboxes = outs['bbox'].numpy()
            for box in bboxes:
                cid = int(box[0])
                score = float(box[1])
                if score >= conf_thresh and 0 <= cid < len(CLASS_NAMES_CN):
                    counts[cid] += 1

    return dict(counts), len(img_paths)


# ════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════
def main():
    print(f">> Loading RT-DETR (weights: {WEIGHTS})")
    if not Path(WEIGHTS).exists():
        print(f"[error] weights not found at {WEIGHTS}")
        sys.exit(1)

    trainer, cfg = build_trainer()
    print(f"   model: RT-DETR (ResNet50-vd)  conf_thresh: {CONF_THRESH}")

    report_lines = []
    report_lines.append(f"RT-DETR village-level detection counts (conf >= {CONF_THRESH})")
    report_lines.append("=" * 88)
    report_lines.append(f"{'Village (CN)':<14} {'Folder':<38} {'#img':>5} "
                       f"{'Roof':>6} {'Chim':>6} {'Wind':>6}")
    report_lines.append("-" * 88)

    # ── 13 study-area villages ──
    village_records = []
    for cn_name, en_name, region_cn, folder_name in tqdm(VILLAGES, desc='Villages'):
        folder = DATASET / folder_name
        if not folder.is_dir():
            print(f"[warn] missing village folder: {folder}")
            continue
        counts, n_imgs = count_folder(trainer, folder)
        # labels.txt order: 0=chimney, 1=roof, 2=window
        chim = counts.get(0, 0)
        roof = counts.get(1, 0)
        wind = counts.get(2, 0)
        record = {
            'village_cn': cn_name,
            'village_en': en_name,
            'region_cn':  region_cn,
            'folder':     folder_name,
            'n_images':   n_imgs,
            'n_buildings': BUILDING_COUNT[cn_name],
            'gable_roof':       roof,
            'detached_chimney': chim,
            'orn_s_window':     wind,
        }
        village_records.append(record)
        report_lines.append(
            f"{cn_name:<14} {folder_name:<38} {n_imgs:>5} {roof:>6} {chim:>6} {wind:>6}"
        )

    # ── Hetu Ala ruins (special set for paired comparison) ──
    ruins_folder = DATASET / HETU_ALA_RUINS[0]
    ruins_record = None
    if ruins_folder.is_dir():
        counts, n_imgs = count_folder(trainer, ruins_folder)
        # labels.txt order: 0=chimney, 1=roof, 2=window
        chim = counts.get(0, 0); roof = counts.get(1, 0); wind = counts.get(2, 0)
        ruins_record = {
            'name_en':    HETU_ALA_RUINS[1],
            'folder':     HETU_ALA_RUINS[0],
            'n_images':   n_imgs,
            'gable_roof':       roof,
            'detached_chimney': chim,
            'orn_s_window':     wind,
        }
        report_lines.append("-" * 88)
        report_lines.append(
            f"{'Hetu Ala Ruins':<14} {HETU_ALA_RUINS[0]:<38} {n_imgs:>5} {roof:>6} {chim:>6} {wind:>6}"
        )

    report_lines.append("=" * 88)
    report = "\n".join(report_lines)
    print("\n" + report)

    # ── Save ──
    counts_json = {
        'detector':    'RT-DETR (ResNet50-vd)',
        'weights':     str(Path(WEIGHTS).relative_to(ROOT)),
        'conf_thresh': CONF_THRESH,
        'villages':    village_records,
        'hetu_ala_ruins': ruins_record,
    }
    out_json = OUT_DIR / 'village_counts_rtdetr.json'
    out_json.write_text(json.dumps(counts_json, indent=2, ensure_ascii=False),
                       encoding='utf-8')
    print(f"\n[saved] {out_json}")

    out_report = OUT_DIR / 'inference_report.txt'
    out_report.write_text(report, encoding='utf-8')
    print(f"[saved] {out_report}")


if __name__ == '__main__':
    main()
