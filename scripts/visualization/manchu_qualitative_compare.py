# -*- coding: utf-8 -*-
"""
manchu_qualitative_compare.py — qualitative side-by-side detection comparison.

Mirrors CWADE-Net Fig 5 layout:
    rows    = representative scenes (challenging cases for Manchu detection)
    columns = Original | Faster R-CNN | PP-YOLOE+ | RT-DETR

For each (model, scene) pair this script invokes PaddleDetection's
`tools/infer.py` to write a visualized PNG, then composes everything
into a single multi-panel figure suitable for direct paper inclusion.

Usage:
    # First-time use: edit the SCENES list below to your validation images
    python manchu_qualitative_compare.py --models all
    python manchu_qualitative_compare.py --models frcn,rtdetr  # subset

    # Skip re-running inference if the per-cell PNGs already exist:
    python manchu_qualitative_compare.py --skip-infer
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / 'dataset' / 'manchu' / 'JPEGImages'

# Per-model qualitative folders (rendered detection PNGs land in each model's folder).
# The combined grid figure goes to a shared benchmark folder for paper inclusion.
EVAL_DIR = {
    'frcn':    ROOT / 'analysis_output' / 'FRCN_eval',
    'ppyoloe': ROOT / 'analysis_output' / 'PP-YOLOE_eval',
    'rtdetr':  ROOT / 'analysis_output' / 'RT-DETR_eval',
}
FIG_DIR = ROOT / 'analysis_output'
for d in list(EVAL_DIR.values()) + [FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ════════════════════════════════════════════════════════════════
# Models — mirrors manchu_benchmark.py registry
# ════════════════════════════════════════════════════════════════
MODELS = {
    'frcn': {
        'display':   'Faster R-CNN',
        'config':    'configs/manchu_faster_rcnn.yml',
        'weights':   'output/best_model/best_model.pdparams',
    },
    'ppyoloe': {
        'display':   'PP-YOLOE+',
        'config':    'configs/manchu_ppyoloe.yml',
        'weights':   'output/PP-YOLOE/best_model.pdparams',
    },
    'rtdetr': {
        'display':   'RT-DETR',
        'config':    'configs/manchu_rtdetr.yml',
        'weights':   'output/RT-DETR/best_model.pdparams',
    },
}

# ════════════════════════════════════════════════════════════════
# Scenes — representative test images for the qualitative panel.
#
# Edit this list to match validation images that EXPOSE differences
# between detectors. Reviewers will probe these cases:
#   (a) easy case — well-lit gable roof, clear pose
#   (b) chimney behind tree / occluded
#   (c) crowded south-window facade
#   (d) Hetu Ala ruins — heritage quality, intact features
#   (e) Hetu Ala village — degraded chimney case
#   (f) failure-prone — modern hybrid building
# ════════════════════════════════════════════════════════════════
SCENES = [
    {'label': '(a) Clear façade',          'image': 'liujia_01.jpg'},
    {'label': '(b) Occluded chimney',      'image': 'daqidongzhangzi_05.jpg'},
    {'label': '(c) Multiple S-windows',    'image': 'xitai_03.jpg'},
    {'label': '(d) Hetu Ala ruins',        'image': 'hetualagucheng_07.jpg'},
    {'label': '(e) Hetu Ala village',      'image': 'hetuala_12.jpg'},
    {'label': '(f) Hybrid / modern',       'image': 'shengli_09.jpg'},
]


# ════════════════════════════════════════════════════════════════
# Per-cell inference
# ════════════════════════════════════════════════════════════════
def cell_path(model_key, image_name):
    """Where to save the visualized PNG for (model, image) — per-model folder."""
    return EVAL_DIR[model_key] / 'cells' / image_name


def run_infer(model_key, image_name, dry_run=False):
    """Invoke `tools/infer.py` once and move its output to a known path."""
    m = MODELS[model_key]
    img_src = DATASET_DIR / image_name
    if not img_src.exists():
        print(f"  [missing] {img_src}")
        return False

    tmp_dir = EVAL_DIR[model_key] / '_tmp'
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, 'tools/infer.py',
           '-c', m['config'],
           '-o', f"weights={m['weights']}",
           '--infer_img', str(img_src),
           '--output_dir', str(tmp_dir),
           '--draw_threshold', '0.5']

    print(f"  >>> {model_key} | {image_name}")
    if dry_run:
        print(f"      [dry-run] {' '.join(cmd)}")
        return True

    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        print(f"      [warn] infer returned {rc}")
        return False

    # tools/infer.py saves the visualized image with the same basename
    produced = tmp_dir / image_name
    if not produced.exists():
        # Sometimes saved with .png extension
        produced = tmp_dir / (Path(image_name).stem + '.png')
    if not produced.exists():
        print(f"      [warn] expected visualization not found in {tmp_dir}")
        return False

    dst = cell_path(model_key, image_name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    produced.replace(dst)
    return True


# ════════════════════════════════════════════════════════════════
# Compose the final figure
# ════════════════════════════════════════════════════════════════
def compose_grid(models, scenes, out_path):
    """Make a grid: rows = scenes, columns = Original + models."""
    n_rows = len(scenes)
    n_cols = 1 + len(models)
    col_titles = ['Original'] + [MODELS[k]['display'] for k in models]

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.6 * n_cols, 3.0 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    # Column headers (top row)
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=14, fontweight='bold', pad=8)

    for i, scene in enumerate(scenes):
        img_name = scene['image']

        # Column 0: original
        orig = DATASET_DIR / img_name
        ax = axes[i, 0]
        if orig.exists():
            ax.imshow(mpimg.imread(orig))
        else:
            ax.text(0.5, 0.5, f'(missing)\n{img_name}',
                    ha='center', va='center', fontsize=9,
                    transform=ax.transAxes, color='red')
        ax.set_ylabel(scene['label'], fontsize=11, fontweight='bold',
                      rotation=0, ha='right', va='center', labelpad=40)
        ax.set_xticks([]); ax.set_yticks([])

        # Detector columns
        for j, mk in enumerate(models, start=1):
            ax = axes[i, j]
            p = cell_path(mk, img_name)
            if p.exists():
                ax.imshow(mpimg.imread(p))
            else:
                ax.text(0.5, 0.5, f'(no result)\n{mk}',
                        ha='center', va='center', fontsize=9,
                        transform=ax.transAxes, color='gray')
            ax.set_xticks([]); ax.set_yticks([])

    # Trim borders slightly
    for ax in axes.ravel():
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle(
        'Qualitative Comparison — Manchu Architectural Feature Detection',
        fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0.04, 0, 1, 0.985])
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\n[Saved] {out_path}")


# ════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', default='all',
                  help='comma-separated subset of {frcn,ppyoloe,rtdetr} or "all"')
    p.add_argument('--skip-infer', action='store_true',
                  help='do not re-run inference; just re-compose the grid '
                       'from existing per-cell PNGs')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    if args.models == 'all':
        models = list(MODELS)
    else:
        models = [m.strip() for m in args.models.split(',') if m.strip() in MODELS]
        if not models:
            print(f"[error] no valid models in --models {args.models}")
            sys.exit(1)

    # Step 1: ensure every (model, scene) cell PNG exists
    if not args.skip_infer:
        print(f"\n=== Running inference ({len(models)} models × {len(SCENES)} scenes) ===")
        for mk in models:
            print(f"\n--- {mk} ---")
            for sc in SCENES:
                run_infer(mk, sc['image'], dry_run=args.dry_run)
    else:
        print("[skip-infer] using existing per-cell PNGs")

    if args.dry_run:
        return

    # Step 2: compose the grid
    print("\n=== Composing grid ===")
    out = FIG_DIR / 'Fig5_qualitative_comparison.png'
    compose_grid(models, SCENES, out)


if __name__ == '__main__':
    main()
