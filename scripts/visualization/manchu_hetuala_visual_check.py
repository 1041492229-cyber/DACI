# -*- coding: utf-8 -*-
"""
manchu_hetuala_visual_check.py

Side-by-side visual verification for the FRCN/RT-DETR chimney
disagreement on the Hetu Ala residential village.

For N randomly-sampled images from dataset/manchu/hetuala_country/,
runs both detectors via tools/infer.py and saves:
  (1) Per-image full-resolution side-by-side comparisons
      (you can open and zoom each one to see detection boxes clearly).
  (2) A small overview grid (low-res, for quick browsing).

The goal is the eye test: are chimneys actually present in the village?
- If RT-DETR shows boxes around real chimneys -> RT-DETR correct.
- If RT-DETR shows boxes around non-chimneys -> FRCN correct.

Output (in analysis_output/RT-DETR_MASI/visual_check/):
    pair_01_<img_stem>.png
    pair_02_<img_stem>.png
    ...
    overview.png
"""

import os
import sys
import io
import shutil
import random
import subprocess
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg

if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent
PY = 'C:/Users/pc/miniconda3/envs/test1/python.exe'

SAMPLE_FOLDER = ROOT / 'dataset' / 'manchu' / 'hetuala_country'
OUT_DIR       = ROOT / 'analysis_output' / 'RT-DETR_MASI' / 'visual_check'
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_FRCN  = OUT_DIR / '_tmp_frcn'
TMP_RTDETR = OUT_DIR / '_tmp_rtdetr'
TMP_FRCN.mkdir(parents=True, exist_ok=True)
TMP_RTDETR.mkdir(parents=True, exist_ok=True)

N_SAMPLES = 10
DRAW_THRESH = 0.5
SEED = 42

MODELS = {
    'frcn': {
        'display': 'Faster R-CNN',
        'config':  'configs/manchu_faster_rcnn.yml',
        'weights': 'output/best_model/best_model.pdparams',
        'out_dir': TMP_FRCN,
    },
    'rtdetr': {
        'display': 'RT-DETR',
        'config':  'configs/manchu_rtdetr.yml',
        'weights': 'output/RT-DETR/best_model.pdparams',
        'out_dir': TMP_RTDETR,
    },
}


def sample_images():
    all_imgs = sorted(SAMPLE_FOLDER.glob('*.jpg')) + sorted(SAMPLE_FOLDER.glob('*.png'))
    print(f'>> Found {len(all_imgs)} images in {SAMPLE_FOLDER.name}')
    rng = random.Random(SEED)
    chosen = rng.sample(all_imgs, min(N_SAMPLES, len(all_imgs)))
    chosen.sort()
    return chosen


def run_inference(model_key, image_paths):
    m = MODELS[model_key]
    print(f'\n>> Running {m["display"]} on {len(image_paths)} images...')
    for i, img in enumerate(image_paths, 1):
        cmd = [PY, 'tools/infer.py',
               '-c', m['config'],
               '-o', f'weights={m["weights"]}',
               '--infer_img', str(img),
               '--output_dir', str(m['out_dir']),
               '--draw_threshold', str(DRAW_THRESH)]
        print(f'   [{i}/{len(image_paths)}] {img.name}')
        subprocess.call(cmd, cwd=str(ROOT),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)


def find_result(out_dir, img):
    for cand in [out_dir / img.name,
                 out_dir / (img.stem + '.png'),
                 out_dir / (img.stem + '.jpg')]:
        if cand.exists():
            return cand
    return None


def save_pair(i, img):
    """One file per image: side-by-side FRCN vs RT-DETR, high resolution."""
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    axes[0].imshow(mpimg.imread(img))
    axes[0].set_title(f'Original — {img.name}', fontsize=14, fontweight='bold')

    for j, mk in enumerate(['frcn', 'rtdetr'], start=1):
        ax = axes[j]
        ax.set_title(MODELS[mk]['display'], fontsize=14, fontweight='bold')
        r = find_result(MODELS[mk]['out_dir'], img)
        if r:
            ax.imshow(mpimg.imread(r))
        else:
            ax.text(0.5, 0.5, '(no result)', ha='center', va='center',
                    color='red', transform=ax.transAxes, fontsize=14)

    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    plt.tight_layout()
    out = OUT_DIR / f'pair_{i:02d}_{img.stem}.png'
    plt.savefig(out, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'   [saved] {out.name}')


def save_overview(image_paths):
    """Low-res overview grid for quick browsing."""
    n = len(image_paths)
    fig, axes = plt.subplots(n, 3, figsize=(18, 5.0 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for j, t in enumerate(['Original', 'Faster R-CNN', 'RT-DETR']):
        axes[0, j].set_title(t, fontsize=18, fontweight='bold', pad=12)

    for i, img in enumerate(image_paths):
        axes[i, 0].imshow(mpimg.imread(img))
        axes[i, 0].set_ylabel(f'#{i+1}\n{img.name}', fontsize=12,
                              rotation=0, ha='right', va='center', labelpad=80)
        for j, mk in enumerate(['frcn', 'rtdetr'], start=1):
            r = find_result(MODELS[mk]['out_dir'], img)
            if r:
                axes[i, j].imshow(mpimg.imread(r))
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)

    fig.suptitle(
        'Hetu Ala Residential Village — FRCN vs RT-DETR overview\n'
        '(Open the individual pair_*.png files to zoom in)',
        fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0.05, 0, 1, 0.99])
    out = OUT_DIR / 'overview.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'\n[saved] {out}')


def main():
    images = sample_images()
    print(f'>> Sampled {len(images)} images (seed={SEED})')

    for mk in MODELS:
        run_inference(mk, images)

    print('\n>> Saving per-image full-res pairs...')
    for i, img in enumerate(images, 1):
        save_pair(i, img)

    print('\n>> Saving low-res overview...')
    save_overview(images)

    shutil.rmtree(TMP_FRCN, ignore_errors=True)
    shutil.rmtree(TMP_RTDETR, ignore_errors=True)
    print(f'\n=> All results in: {OUT_DIR}')


if __name__ == '__main__':
    main()
