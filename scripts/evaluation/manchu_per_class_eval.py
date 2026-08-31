# -*- coding: utf-8 -*-
"""
manchu_per_class_eval.py

Compute per-class P / R / F1 (IoU=0.5, conf>=0.5) for one or all of the
three trained detectors (FRCN / PP-YOLOE+ / RT-DETR), using the SAME
matching methodology as custom_voc_eval.py for apples-to-apples comparison.

Outputs (per detector):
    analysis_output/{Detector}_MASI/per_class_f1.json
    analysis_output/{Detector}_MASI/per_class_f1.png

Aggregated outputs:
    analysis_output/three_detector_comparison/per_class_f1_all.csv
    analysis_output/three_detector_comparison/Fig_per_class_f1.png

Usage:
    python manchu_per_class_eval.py                 # run all 3 detectors
    python manchu_per_class_eval.py frcn            # one detector
    python manchu_per_class_eval.py rtdetr ppyoloe  # subset
"""

import os, sys, io, json, warnings, logging
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

# silence Paddle init noise BEFORE import paddle
if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['FLAGS_cudnn_skip_version_check'] = '1'
warnings.filterwarnings('ignore')
logging.getLogger('paddle').setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import paddle
from ppdet.core.workspace import load_config, create
from ppdet.engine import Trainer

mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['figure.dpi'] = 120


# ════════════════════════════════════════════════════════════════
# Config
# ════════════════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / 'dataset' / 'manchu'
CONF_THRESH = 0.5
IOU_THRESH  = 0.5

DETECTORS = {
    'frcn': {
        'name':    'Faster R-CNN',
        'config':  'configs/manchu_faster_rcnn.yml',
        'weights': 'output/best_model/model.pdparams',
        'out_dir': 'analysis_output/FRCN_MASI',
        'color':   '#1F77B4',
    },
    'ppyoloe': {
        'name':    'PP-YOLOE+',
        'config':  'configs/manchu_ppyoloe.yml',
        'weights': 'output/PP-YOLOE/best_model.pdparams',
        'out_dir': 'analysis_output/PP-YOLOE_MASI',
        'color':   '#FF7F0E',
    },
    'rtdetr': {
        'name':    'RT-DETR',
        'config':  'configs/manchu_rtdetr.yml',
        'weights': 'output/RT-DETR/best_model.pdparams',
        'out_dir': 'analysis_output/RT-DETR_MASI',
        'color':   '#2CA02C',
    },
}

# Use the held-out test set for final paper-reportable metrics
EVAL_SPLIT_FILE = 'test_list.txt'

# labels.txt order: 0=chimney, 1=roof, 2=window
CLASS_ID_TO_FEAT = {0: 'Chimney', 1: 'Roof', 2: 'Window'}
CLASS_ID_TO_CN   = {0: '分离式烟囱', 1: '硬山顶', 2: '装饰性南窗'}
FEATURES = ['Roof', 'Chimney', 'Window']   # canonical order in MASI output


# ════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════
def compute_iou(box1, box2):
    x1, y1, x2, y2 = box1
    gx1, gy1, gx2, gy2 = box2
    ix1, iy1 = max(x1, gx1), max(y1, gy1)
    ix2, iy2 = min(x2, gx2), min(y2, gy2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = (x2 - x1) * (y2 - y1) + (gx2 - gx1) * (gy2 - gy1) - inter
    return inter / union if union > 0 else 0.0


def parse_val_set():
    """Return img_paths and gt_dict[img_path] = list of (cid, x1, y1, x2, y2)."""
    with open(DATASET_DIR / 'labels.txt', 'r', encoding='utf-8') as f:
        labels = [line.strip() for line in f if line.strip()]
    name_to_id = {n: i for i, n in enumerate(labels)}

    img_paths = []
    gt_dict = defaultdict(list)
    with open(DATASET_DIR / EVAL_SPLIT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            img_p = str(DATASET_DIR / parts[0])
            xml_p = DATASET_DIR / parts[1]
            img_paths.append(img_p)
            root = ET.parse(xml_p).getroot()
            for obj in root.findall('object'):
                name = obj.find('name').text
                if name in name_to_id:
                    box = obj.find('bndbox')
                    gt_dict[img_p].append((
                        name_to_id[name],
                        float(box.find('xmin').text),
                        float(box.find('ymin').text),
                        float(box.find('xmax').text),
                        float(box.find('ymax').text),
                    ))
    return img_paths, gt_dict


def build_trainer(config_path, weights_path):
    cfg = load_config(config_path)
    cfg.weights = weights_path
    trainer = Trainer(cfg, mode='test')
    trainer.load_weights(weights_path)
    # Patch dataset attribute access
    def fallback(instance, name):
        if 'epoch' in name or 'scheduler' in name:
            return 0
        raise AttributeError(f"no attribute '{name}'")
    trainer.dataset.__class__.__getattr__ = fallback
    return trainer


def predict_all(trainer, img_paths):
    """Return pred_dict[img_path] = list of (cid, score, x1, y1, x2, y2),
    only entries with score >= CONF_THRESH."""
    trainer.dataset.set_images(img_paths)
    trainer.model.eval()
    data_loader = create('TestReader')(trainer.dataset, 0)

    pred_dict = defaultdict(list)
    img_idx = 0
    with paddle.no_grad():
        for data in data_loader:
            outs = trainer.model(data)
            bboxes = outs['bbox'].numpy()
            bbox_nums = outs['bbox_num'].numpy()
            start = 0
            for num in bbox_nums:
                if img_idx >= len(img_paths):
                    break
                curr = img_paths[img_idx]
                if num > 0:
                    for box in bboxes[start:start + num]:
                        cid, score, x1, y1, x2, y2 = box
                        if score >= CONF_THRESH:
                            pred_dict[curr].append(
                                (int(cid), float(score),
                                 float(x1), float(y1), float(x2), float(y2)))
                start += num
                img_idx += 1
    return pred_dict


def match_and_count(img_paths, gt_dict, pred_dict, iou_thresh=IOU_THRESH):
    """Per-class TP/FP/FN using greedy IoU-based matching (same as custom_voc_eval.py)."""
    metrics = {cid: {'TP': 0, 'FP': 0, 'FN': 0} for cid in CLASS_ID_TO_FEAT}

    for p in img_paths:
        gts = list(gt_dict.get(p, []))
        preds = sorted(pred_dict.get(p, []), key=lambda x: x[1], reverse=True)
        matched_gt = set()

        for pr in preds:
            pcid, _, px1, py1, px2, py2 = pr
            best_iou, best_idx = 0, -1
            for idx, gt in enumerate(gts):
                gcid, gx1, gy1, gx2, gy2 = gt
                if gcid == pcid and idx not in matched_gt:
                    iou = compute_iou((px1, py1, px2, py2), (gx1, gy1, gx2, gy2))
                    if iou > best_iou:
                        best_iou, best_idx = iou, idx
            if best_iou >= iou_thresh:
                metrics[pcid]['TP'] += 1
                matched_gt.add(best_idx)
            else:
                metrics[pcid]['FP'] += 1

        for idx, gt in enumerate(gts):
            if idx not in matched_gt:
                metrics[gt[0]]['FN'] += 1
    return metrics


def compute_prf1(metrics):
    """Return per-class and overall P/R/F1 (micro-averaged)."""
    rows = {}
    t_tp = t_fp = t_fn = 0
    for cid, feat in CLASS_ID_TO_FEAT.items():
        tp = metrics[cid]['TP']
        fp = metrics[cid]['FP']
        fn = metrics[cid]['FN']
        t_tp += tp; t_fp += fp; t_fn += fn
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows[feat] = {'P': p, 'R': r, 'F1': f1, 'TP': tp, 'FP': fp, 'FN': fn}
    ap = t_tp / (t_tp + t_fp) if t_tp + t_fp else 0.0
    ar = t_tp / (t_tp + t_fn) if t_tp + t_fn else 0.0
    af1 = 2 * ap * ar / (ap + ar) if ap + ar else 0.0
    rows['Overall (micro)'] = {'P': ap, 'R': ar, 'F1': af1,
                                'TP': t_tp, 'FP': t_fp, 'FN': t_fn}
    return rows


# ════════════════════════════════════════════════════════════════
# Per-detector eval driver
# ════════════════════════════════════════════════════════════════
def evaluate_detector(det_key):
    d = DETECTORS[det_key]
    wpath = ROOT / d['weights']
    if not wpath.exists():
        print(f'[skip] {d["name"]}: weights not found at {wpath}')
        return None

    print(f'\n>>> Loading {d["name"]} ({wpath})')
    trainer = build_trainer(d['config'], str(wpath))

    img_paths, gt_dict = parse_val_set()
    print(f'    val set: {len(img_paths)} images, '
          f'{sum(len(v) for v in gt_dict.values())} GT objects')

    pred_dict = predict_all(trainer, img_paths)
    metrics = match_and_count(img_paths, gt_dict, pred_dict)
    rows = compute_prf1(metrics)

    print(f'\n    Per-class metrics (IoU>={IOU_THRESH}, conf>={CONF_THRESH})')
    print(f'    {"Class":<18} {"P":>6} {"R":>6} {"F1":>6} {"TP":>5} {"FP":>5} {"FN":>5}')
    for feat, m in rows.items():
        print(f'    {feat:<18} {m["P"]:>6.3f} {m["R"]:>6.3f} {m["F1"]:>6.3f}'
              f' {m["TP"]:>5} {m["FP"]:>5} {m["FN"]:>5}')

    out_dir = ROOT / d['out_dir']
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save per-class JSON
    json_path = out_dir / 'per_class_f1.json'
    json_path.write_text(json.dumps({
        'detector':    det_key,
        'detector_name': d['name'],
        'conf_thresh': CONF_THRESH,
        'iou_thresh':  IOU_THRESH,
        'per_class':   rows,
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n    [saved] {json_path}')

    # Per-detector F1 figure
    plot_per_detector(det_key, rows, out_dir)

    # Free GPU before next detector
    del trainer
    paddle.device.cuda.empty_cache()
    return rows


def plot_per_detector(det_key, rows, out_dir):
    d = DETECTORS[det_key]
    classes = list(rows.keys())
    p_vals = [rows[c]['P'] for c in classes]
    r_vals = [rows[c]['R'] for c in classes]
    f_vals = [rows[c]['F1'] for c in classes]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(classes))
    w = 0.27
    ax.bar(x - w, p_vals, w, label='Precision', color='#4472C4', edgecolor='white')
    ax.bar(x,     r_vals, w, label='Recall',    color='#ED7D31', edgecolor='white')
    ax.bar(x + w, f_vals, w, label='F1 Score',  color='#70AD47', edgecolor='white')

    for i, c in enumerate(classes):
        for k, v in zip([-w, 0, w], [p_vals[i], r_vals[i], f_vals[i]]):
            ax.text(x[i] + k, v + 0.01, f'{v:.3f}',
                    ha='center', fontsize=8, fontweight='bold')

    ax.set_xticks(x); ax.set_xticklabels(classes, rotation=0)
    ax.set_ylim(0.6, 1.05)
    ax.axhline(0.9, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title(f'{d["name"]} — per-class P/R/F1 '
                 f'(IoU={IOU_THRESH}, conf>={CONF_THRESH})',
                 fontweight='bold')
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    out_path = out_dir / 'per_class_f1.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'    [saved] {out_path}')


# ════════════════════════════════════════════════════════════════
# Aggregate 3-detector comparison
# ════════════════════════════════════════════════════════════════
def aggregate_three(results):
    """results[det_key] -> rows dict"""
    comp_dir = ROOT / 'analysis_output' / 'three_detector_comparison'
    comp_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_rows = []
    for det_key, rows in results.items():
        if rows is None:
            continue
        for cls, m in rows.items():
            csv_rows.append({
                'detector': DETECTORS[det_key]['name'],
                'class':    cls,
                'P':        round(m['P'], 4),
                'R':        round(m['R'], 4),
                'F1':       round(m['F1'], 4),
                'TP':       m['TP'], 'FP': m['FP'], 'FN': m['FN'],
            })
    pd.DataFrame(csv_rows).to_csv(comp_dir / 'per_class_f1_all.csv',
                                  index=False, encoding='utf-8-sig')
    print(f'\n[saved] {comp_dir / "per_class_f1_all.csv"}')

    # Side-by-side per-class F1 bar chart
    valid_dets = [k for k, v in results.items() if v is not None]
    if len(valid_dets) < 2:
        return

    classes = FEATURES + ['Overall (micro)']
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(classes))
    width = 0.8 / len(valid_dets)

    for i, det_key in enumerate(valid_dets):
        rows = results[det_key]
        vals = [rows[c]['F1'] for c in classes]
        offset = (i - len(valid_dets) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width,
                      label=DETECTORS[det_key]['name'],
                      color=DETECTORS[det_key]['color'], edgecolor='white')
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                    f'{v:.3f}', ha='center', fontsize=8, fontweight='bold')

    ax.set_xticks(x); ax.set_xticklabels(classes, fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel('F1 Score', fontsize=11, fontweight='bold')
    ax.set_title('Per-class F1 — three-detector comparison',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='lower left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    fig_path = comp_dir / 'Fig_per_class_f1.png'
    plt.savefig(fig_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'[saved] {fig_path}')


# ════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════
def _load_saved_results(targets):
    """Load per-detector results from saved per_class_f1.json files."""
    out = {}
    for det_key in targets:
        jp = ROOT / DETECTORS[det_key]['out_dir'] / 'per_class_f1.json'
        if jp.exists():
            data = json.loads(jp.read_text(encoding='utf-8'))
            out[det_key] = data['per_class']
    return out


def main():
    import subprocess

    args = sys.argv[1:]
    # Internal flag --single means we're a subprocess invoked for one detector.
    if args and args[0] == '--single':
        det_key = args[1]
        evaluate_detector(det_key)
        return

    targets = args if args else list(DETECTORS)
    invalid = [t for t in targets if t not in DETECTORS]
    if invalid:
        print(f'[error] unknown detectors: {invalid}')
        print(f'        valid: {list(DETECTORS.keys())}')
        sys.exit(1)

    # Run each detector in its own subprocess: paddle's TestReader factory caches
    # input-size config across detectors and contaminates sequential evals
    # (e.g. PP-YOLOE+ 640x640 settings break RT-DETR predictions).
    for det_key in targets:
        print(f'\n###  Spawning subprocess for {DETECTORS[det_key]["name"]}  ###')
        ret = subprocess.run(
            [sys.executable, __file__, '--single', det_key],
            cwd=str(ROOT))
        if ret.returncode != 0:
            print(f'[warn] subprocess for {det_key} exited with {ret.returncode}')

    # Aggregate from saved JSONs
    results = _load_saved_results(targets)
    if len(results) >= 2:
        aggregate_three(results)

    print('\n=== DONE ===')


if __name__ == '__main__':
    main()
