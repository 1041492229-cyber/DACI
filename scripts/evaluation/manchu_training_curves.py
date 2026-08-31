# -*- coding: utf-8 -*-
"""
manchu_training_curves.py

Parse PaddleDetection training logs and plot loss + mAP curves.

Two modes:
  Single-model: write {ModelName}_eval/training_curves.png for each model.
  Combined:    write analysis_output/training_curves_comparison.png
               with all three models overlaid in distinct colors.

All figure text is English so the figures are paper-ready.

Usage:
  python manchu_training_curves.py                # generate everything
  python manchu_training_curves.py ppyoloe        # single model
  python manchu_training_curves.py combined       # combined figure only
"""

import os
import re
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import warnings
warnings.filterwarnings('ignore')

mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['figure.dpi'] = 120

ROOT = Path(__file__).resolve().parent

# ------------------------------------------------------------
# Model registry
# ------------------------------------------------------------
MODELS = {
    'frcn': {
        'display': 'Faster R-CNN',
        'log':     ROOT / 'analysis_output' / 'benchmark' / 'train_frcn_v837.log',
        'out_dir': ROOT / 'analysis_output' / 'FRCN_eval',
        'color':   '#1F77B4',   # blue
    },
    'ppyoloe': {
        'display': 'PP-YOLOE+ (m)',
        'log':     ROOT / 'analysis_output' / 'benchmark' / 'train_ppyoloe_v837.log',
        'out_dir': ROOT / 'analysis_output' / 'PP-YOLOE_eval',
        'color':   '#FF7F0E',   # orange
    },
    'rtdetr': {
        'display': 'RT-DETR (r50vd)',
        'log':     ROOT / 'analysis_output' / 'benchmark' / 'train_rtdetr_v837.log',
        'out_dir': ROOT / 'analysis_output' / 'RT-DETR_eval',
        'color':   '#2CA02C',   # green
    },
}

# Y-axis range for mAP panel — all three v837 detectors peak >90%
MAP_YLIM = (0, 100)
MAP_YTICKS = list(range(0, 101, 10))

# ------------------------------------------------------------
# Log line regexes
# ------------------------------------------------------------
RE_EPOCH = re.compile(
    r'Epoch:\s*\[(\d+)\]\s*\[\s*(\d+)/\s*(\d+)\].*?\bloss:\s*([\d\.]+)'
)
RE_MAP = re.compile(r'mAP\([\d\.]+,\s*11point\)\s*=\s*([\d\.]+)%')


def parse_log(log_path):
    """Return (epoch_losses dict, epoch_maps list) from a training log."""
    if not log_path.exists():
        print(f'[skip] log file missing: {log_path}')
        return None, None

    epoch_losses = defaultdict(list)
    epoch_maps = []
    last_epoch_seen = -1

    with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
        for raw in f:
            # progress bars are inlined with \r — split them out
            for line in raw.split('\r'):
                m = RE_EPOCH.search(line)
                if m:
                    epoch = int(m.group(1))
                    loss = float(m.group(4))
                    epoch_losses[epoch].append(loss)
                    last_epoch_seen = epoch
                    continue

                m = RE_MAP.search(line)
                if m:
                    epoch_maps.append((last_epoch_seen, float(m.group(1))))

    return dict(epoch_losses), epoch_maps


def avg_per_epoch(epoch_losses):
    epochs = sorted(epoch_losses.keys())
    avg = [float(np.mean(epoch_losses[e])) for e in epochs]
    return epochs, avg


def find_best(epoch_maps):
    if not epoch_maps:
        return None, None, [], []
    map_epochs = [e for e, _ in epoch_maps]
    map_vals = [v for _, v in epoch_maps]
    best_idx = int(np.argmax(map_vals))
    return map_epochs[best_idx], map_vals[best_idx], map_epochs, map_vals


# ============================================================
# Single-model figure (mirrors FRCN reference layout)
# ============================================================
def plot_single(model_key):
    m = MODELS[model_key]
    epoch_losses, epoch_maps = parse_log(m['log'])
    if not epoch_losses:
        print(f'[fail] no epoch lines parsed from {m["log"]}')
        return

    epochs, avg_loss = avg_per_epoch(epoch_losses)
    best_epoch, best_map, map_epochs, map_vals = find_best(epoch_maps)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Left — training loss
    axes[0].plot(epochs, avg_loss, color=m['color'], lw=2,
                 label='Avg training loss')
    axes[0].set_title(f'{m["display"]} — Training Loss (per-epoch mean)',
                      fontsize=12)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].set_xlim(0, max(max(epochs), 100))

    # Right — mAP trend (y-axis aligned for cross-model comparison)
    ax2 = axes[1]
    if map_vals:
        ax2.plot(map_epochs, map_vals, '-o', color='#D62728', lw=2,
                 markersize=4, label='mAP')
        ax2.axhline(best_map, color='green', linestyle='--', alpha=0.7,
                    label=f'Peak: {best_map:.2f}%')
        ax2.plot(best_epoch, best_map, '*', color='green', markersize=22,
                 label=f'Best: Epoch {best_epoch}')
        ax2.set_title(
            f'{m["display"]} — mAP Trend (Peak {best_map:.2f}%, '
            f'Best Epoch {best_epoch})', fontsize=12)
    else:
        ax2.text(0.5, 0.5, 'no mAP lines parsed', ha='center', va='center',
                 transform=ax2.transAxes)
        ax2.set_title(f'{m["display"]} — mAP Trend (no data)', fontsize=12)

    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('mAP (%)')
    ax2.set_ylim(*MAP_YLIM)
    ax2.set_yticks(MAP_YTICKS)
    ax2.set_xlim(0, max(max(epochs), 100))
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='lower right')

    plt.tight_layout()
    m['out_dir'].mkdir(parents=True, exist_ok=True)
    out_path = m['out_dir'] / 'training_curves.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'[saved] {out_path}')
    if best_map is not None:
        print(f'        best mAP = {best_map:.2f}% @ Epoch {best_epoch}')


# ============================================================
# Combined figure — all three models overlaid
# ============================================================
def plot_combined(model_keys=None):
    """
    Single 2-panel figure overlaying loss and mAP for all available models.
    Loss panel uses log scale because different detectors aggregate different
    loss components (FRCN ~1.0, PP-YOLOE+ ~3.5, RT-DETR ~25). Log scale
    preserves shape comparison without compressing the small-magnitude curve.
    """
    if model_keys is None:
        model_keys = list(MODELS)

    parsed = {}
    for k in model_keys:
        epoch_losses, epoch_maps = parse_log(MODELS[k]['log'])
        if epoch_losses:
            epochs, avg_loss = avg_per_epoch(epoch_losses)
            best_epoch, best_map, map_epochs, map_vals = find_best(epoch_maps)
            parsed[k] = {
                'epochs':     epochs,
                'loss':       avg_loss,
                'map_epochs': map_epochs,
                'map_vals':   map_vals,
                'best_epoch': best_epoch,
                'best_map':   best_map,
            }

    if not parsed:
        print('[fail] no parsable logs')
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

    # --- Left: loss (log scale to keep all three readable) ---
    for k, d in parsed.items():
        m = MODELS[k]
        axes[0].plot(d['epochs'], d['loss'], color=m['color'], lw=2,
                     label=m['display'])

    axes[0].set_yscale('log')
    axes[0].set_title('Training Loss (per-epoch mean, log scale)',
                      fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (log)')
    axes[0].grid(True, which='both', alpha=0.3)
    axes[0].legend(loc='upper right', framealpha=0.9)
    max_e_left = max((max(d['epochs']) for d in parsed.values() if d['epochs']),
                     default=100)
    axes[0].set_xlim(0, max_e_left)

    # --- Right: mAP (linear, aligned y-range with FRCN reference) ---
    for k, d in parsed.items():
        m = MODELS[k]
        if not d['map_vals']:
            continue
        axes[1].plot(d['map_epochs'], d['map_vals'], '-o', color=m['color'],
                     lw=2, markersize=3,
                     label=f"{m['display']} (peak {d['best_map']:.2f}% "
                           f"@ Ep {d['best_epoch']})")
        axes[1].plot(d['best_epoch'], d['best_map'], '*',
                     color=m['color'], markersize=20,
                     markeredgecolor='black', markeredgewidth=0.6)

    axes[1].set_title('mAP Trend — Three-Model Comparison',
                      fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('mAP (%)')
    axes[1].set_ylim(*MAP_YLIM)
    axes[1].set_yticks(MAP_YTICKS)
    max_e_right = max((max(d['map_epochs']) for d in parsed.values()
                       if d['map_epochs']), default=100)
    axes[1].set_xlim(0, max(max_e_right, max_e_left))
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc='lower right', framealpha=0.9, fontsize=10)

    fig.suptitle('Manchu Architecture Detection — Three-Model Training Comparison',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    out_dir = ROOT / 'analysis_output'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'training_curves_comparison.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'[saved] {out_path}')
    for k, d in parsed.items():
        if d['best_map'] is not None:
            print(f"        {MODELS[k]['display']:>16}: "
                  f"peak mAP = {d['best_map']:.2f}% @ Epoch {d['best_epoch']}")


def main():
    args = sys.argv[1:]
    if not args:
        # Default: regenerate every per-model fig + the combined fig
        for k in MODELS:
            print(f'\n=== {k} (single) ===')
            plot_single(k)
        print('\n=== combined ===')
        plot_combined()
        return

    for arg in args:
        if arg == 'combined':
            print('\n=== combined ===')
            plot_combined()
        elif arg in MODELS:
            print(f'\n=== {arg} (single) ===')
            plot_single(arg)
        else:
            print(f'[skip] unknown target: {arg}')


if __name__ == '__main__':
    main()
