# -*- coding: utf-8 -*-
"""
Fig 1 — MASI-Net Framework Overview

Schematic showing the full pipeline:
  Stage 1: Detection (Faster R-CNN)
  Stage 2-4: MASI construction (rate -> normalize -> weighted fusion)
  Stage 5: Weight robustness validation (6-scheme Kendall tau)
  Outputs: village ranking + Hetu Ala Heritage Boundary Spillover discovery

Mirrors the layout of CWADE-Net Fig 1 (npj Heritage Science, 2026).
"""

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'analysis_output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ════════════════════════════════════════════════════════════════
# Color palette (mirrors CWADE-Net Fig 1 zones)
# ════════════════════════════════════════════════════════════════
COL_STUDY     = '#EAF2F8'   # light blue — study area panel
COL_DETECT_BG = '#F4F6F7'   # grey — detection zone (like CWADE backbone)
COL_DETECT    = '#FADBD8'   # soft red — detection sub-boxes
COL_MASI_BG   = '#FDEDEC'   # rose — MASI construction zone
COL_MASI      = '#F5B7B1'   # peach — MASI sub-boxes
COL_MASI_CORE = '#C0392B'   # deep red — MASI core highlight
COL_VAL_BG    = '#FEF9E7'   # cream — validation zone (like CWADE head)
COL_VAL       = '#F9E79F'   # yellow — validation sub-boxes
COL_OUTPUT_BG = '#E8F8F5'   # mint — output panel
COL_OUTPUT    = '#A3E4D7'   # teal — output sub-boxes
COL_REGION    = ['#1F618D', '#2874A6', '#6C3483', '#7D6608']  # 4 regions on map

EDGE = '#566573'
ARROW = '#34495E'

# ════════════════════════════════════════════════════════════════
# Figure setup — 0..100 in both axes for easy layout
# ════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 10))
ax = fig.add_subplot(111)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')


def rbox(x, y, w, h, text, fc=COL_DETECT, ec=EDGE, fs=9, fw='normal',
         tc='black', lw=1.0, pad=0.3, rounding=0.4):
    """Rounded box with centered text."""
    box = FancyBboxPatch((x, y), w, h,
                        boxstyle=f"round,pad={pad},rounding_size={rounding}",
                        linewidth=lw, edgecolor=ec, facecolor=fc)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fs, fontweight=fw, color=tc)
    return box


def arrow(x1, y1, x2, y2, color=ARROW, lw=1.8, style='-|>', mut=15):
    """Directed arrow between two points."""
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        arrowstyle=style, mutation_scale=mut,
                        color=color, lw=lw, zorder=5)
    ax.add_patch(a)


def zone(x, y, w, h, fc, label=None, label_fs=11, label_fw='bold',
        label_color='#1B2631', alpha=0.55, ec='#85929E', lw=0.6):
    """Background zone for a stage group, with optional title at top-left."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, alpha=alpha,
                           edgecolor=ec, lw=lw, zorder=1))
    if label:
        ax.text(x + 0.6, y + h - 1.2, label, ha='left', va='top',
                fontsize=label_fs, fontweight=label_fw, color=label_color,
                style='italic')


# ════════════════════════════════════════════════════════════════
# Title bar
# ════════════════════════════════════════════════════════════════
ax.text(50, 97.5,
        'MASI-Net — A Quantitative Framework for Manchu Architectural Style Assessment',
        ha='center', va='center', fontsize=15, fontweight='bold', color='#1B2631')
ax.text(50, 94.7,
        'Deep Learning Detection  →  Composite Index Construction  →  Weight Robustness Validation',
        ha='center', va='center', fontsize=10.5, style='italic', color='#566573')

# ════════════════════════════════════════════════════════════════
# Three main columns: Study Area (left), Pipeline (middle), Outputs (right)
# ════════════════════════════════════════════════════════════════
zone(1.0, 5, 22.5, 87, COL_STUDY, alpha=0.4)
zone(25.0, 5, 50.0, 87, '#FBFCFC', alpha=0.6)
zone(76.5, 5, 22.5, 87, COL_OUTPUT_BG, alpha=0.5)

# ════════════════════════════════════════════════════════════════
# LEFT COLUMN — Study Area
# ════════════════════════════════════════════════════════════════
ax.text(12.25, 90, 'Study Area', ha='center', va='center',
        fontsize=13, fontweight='bold', color='#1B2631')
ax.text(12.25, 87.5, 'Manchu Vernacular Architecture', ha='center', va='center',
        fontsize=9.5, style='italic', color='#566573')

# Stylized NE China map (a simple region grouping)
map_x, map_y, map_w, map_h = 3, 64, 18.5, 20
ax.add_patch(Rectangle((map_x, map_y), map_w, map_h,
                       facecolor='white', edgecolor='#85929E', lw=1))
ax.text(map_x + map_w/2, map_y + map_h + 1.0, 'NE China — 4 Regions, 13 Villages',
        ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#1B2631')

# 4 region dots and labels
regions = [
    ('LN-W',  6.5, 70, '#1F618D'),
    ('LN-E',  9.5, 73, '#2874A6'),
    ('JL',   14.5, 76, '#6C3483'),
    ('HLJ',  18.5, 80, '#7D6608'),
]
for name, rx, ry, rc in regions:
    ax.add_patch(Circle((rx, ry), 0.65, facecolor=rc, edgecolor='white', lw=1.0, zorder=4))
    ax.text(rx + 1.1, ry, name, ha='left', va='center', fontsize=8, color=rc, fontweight='bold')

# Connecting lines (a simple coastline hint)
ax.plot([map_x+1.5, map_x+5, map_x+10, map_x+15, map_x+17.5],
        [map_y+2, map_y+5, map_y+9, map_y+13, map_y+18],
        color='#AEB6BF', lw=0.7, linestyle='--', zorder=2)

# Region counts box
rbox(3, 53, 18.5, 8,
     'Regions:\n LN-W (n=3)  |  LN-E (n=4)\n JL (n=3)    |  HLJ (n=3)',
     fc='white', ec='#85929E', fs=8.5, fw='normal')

# Sample images placeholders (4 thumbnails)
ax.text(12.25, 49.5, 'Representative Villages', ha='center', va='center',
        fontsize=9.5, fontweight='bold', color='#1B2631')
thumb_names = ['Hetu Ala\n(ruins)', 'DaqiZhangzi\n(MASI #1)', 'Liujia\n(MASI #2)', 'Laocheng\n(MASI #3)']
thumb_colors = ['#C0392B', '#229954', '#229954', '#229954']
for i, (tn, tc) in enumerate(zip(thumb_names, thumb_colors)):
    col, row = i % 2, i // 2
    tx = 3.5 + col * 9.5
    ty = 38 - row * 9.5
    ax.add_patch(Rectangle((tx, ty), 7.5, 7,
                           facecolor='#F8F9F9', edgecolor=tc, lw=1.5))
    ax.text(tx + 3.75, ty + 3.5, tn, ha='center', va='center',
            fontsize=7.8, fontweight='bold', color=tc)

# Hetu Ala spillover annotation
rbox(3, 11, 18.5, 12,
     'Hetu Ala Paired Test\n39 ruin imgs (inside scenic)\n112 village imgs (outside)\n< 1 km · same cultural origin',
     fc='#FADBD8', ec=COL_MASI_CORE, fs=8, fw='normal', tc='#641E16', lw=1.2)

# ════════════════════════════════════════════════════════════════
# MIDDLE COLUMN — Pipeline
# ════════════════════════════════════════════════════════════════

# ───── STAGE 1: DETECTION zone ─────
zone(26, 69, 48, 21, COL_DETECT_BG, label='STAGE 1 — Deep Learning Detection',
     alpha=0.7)

# Input images
rbox(28.5, 76, 11, 6.5, 'Village\nImages\n(VOC fmt)', fc='white',
     ec=EDGE, fs=8.5, fw='bold')

# FRCN core box
rbox(43, 76, 16, 6.5, 'Faster R-CNN\nResNet50-vd + FPN', fc=COL_DETECT,
     ec=COL_MASI_CORE, fs=9.5, fw='bold', tc='#641E16', lw=1.3)

# Three feature outputs
rbox(62, 76, 10.5, 6.5, '3 Architectural\nFeatures', fc='white',
     ec=EDGE, fs=8.5, fw='bold')

# Arrows in Stage 1
arrow(39.5, 79.3, 43.0, 79.3)
arrow(59.0, 79.3, 62.0, 79.3)

# Three feature class boxes below
rbox(27.5, 70.5, 13.5, 4.5, 'Gable Roof\nF1 = 0.879',
     fc='#FCF3CF', ec='#7D6608', fs=8, fw='bold', tc='#7D6608')
rbox(43.0, 70.5, 13.5, 4.5, 'Det. Chimney\nF1 = 0.935',
     fc='#FCF3CF', ec='#7D6608', fs=8, fw='bold', tc='#7D6608')
rbox(58.5, 70.5, 13.5, 4.5, 'Orn. S-Window\nF1 = 0.894',
     fc='#FCF3CF', ec='#7D6608', fs=8, fw='bold', tc='#7D6608')

# Inter-stage arrow (Stage 1 -> Stage 2)
arrow(50, 69.0, 50, 65.0, lw=2.2, mut=18)

# ───── STAGE 2-4: MASI CONSTRUCTION zone ─────
zone(26, 38, 48, 27, COL_MASI_BG, label='STAGE 2-4 — MASI Construction',
     alpha=0.6)

# Stage 2: per-bldg rate
rbox(28, 55, 13, 7,
     'Stage 2: Per-Bldg Rate\n' + r'$R_{f,v} = N_{f,v} / B_v$',
     fc=COL_MASI, ec=EDGE, fs=8.5, fw='bold', tc='#641E16')

# Stage 3: Min-Max norm
rbox(43.5, 55, 13, 7,
     'Stage 3: Min-Max Norm\n' + r'$\tilde{R} = (R - R_{\min}) / \Delta R$',
     fc=COL_MASI, ec=EDGE, fs=8.5, fw='bold', tc='#641E16')

# Stage 4: Expert weights
rbox(59, 55, 13, 7,
     'Stage 4: Expert Weights\n' + r'$w = (0.20, 0.50, 0.30)$',
     fc=COL_MASI, ec=EDGE, fs=8.5, fw='bold', tc='#641E16')

arrow(41.2, 58.5, 43.5, 58.5)
arrow(56.7, 58.5, 59.0, 58.5)

# Stage 4 -> MASI core
arrow(65.5, 55.0, 55.0, 49.5, lw=2.0, mut=16)

# MASI CORE highlight
rbox(38, 43, 24, 6.5,
     r'MASI$_v = w_1 \tilde{R}_{\rm roof} + w_2 \tilde{R}_{\rm chim} + w_3 \tilde{R}_{\rm wind}$',
     fc=COL_MASI_CORE, ec='black', fs=11, fw='bold', tc='white', lw=1.6,
     rounding=0.6)
ax.text(50, 50.5, 'Manchu Architecture Style Index', ha='center', va='bottom',
        fontsize=8.5, style='italic', color=COL_MASI_CORE, fontweight='bold')

# Note on data range
rbox(28, 39, 44, 3.5,
     r'Features span different orders of magnitude — Roof: 0.33–3.30  |  Chimney: 0.00–2.54  |  Window: 2.75–8.70',
     fc='#FBFCFC', ec='#85929E', fs=7.8, fw='normal', tc='#566573', lw=0.6,
     rounding=0.3)

# Inter-stage arrow (Stage 2-4 -> Stage 5)
arrow(50, 38.0, 50, 33.5, lw=2.2, mut=18)

# ───── STAGE 5: VALIDATION zone (weight robustness only) ─────
zone(26, 7.5, 48, 25, COL_VAL_BG, label='STAGE 5 — Weight Robustness Validation',
     alpha=0.7)

# Stage 5a: 6-scheme Kendall tau (left half)
rbox(28, 14, 21, 15,
     'Six Weighting Schemes\n\n'
     r'$S_1$: Expert (0.20, 0.50, 0.30)' + '\n'
     r'$S_2$: Equal (1/3, 1/3, 1/3)' + '\n'
     r'$S_3, S_4$: Roof-/Window-led' + '\n'
     r'$S_5, S_6$: Boundary cases',
     fc=COL_VAL, ec='#7D6608', fs=8.2, fw='bold', tc='#7D6608', lw=1.2)

# Stage 5b: Kendall tau result (right half)
rbox(51, 14, 21, 15,
     'Kendall ' + r'$\tau$' + ' Matrix (6×6)\n\n'
     r'$\tau_{\min}(S_1) = 0.872$' + '\n'
     r'mean $\tau = 0.884$' + '\n'
     r'max $\tau = 1.000$' + '\n\n'
     r'$S_1$ is minimax-optimal',
     fc=COL_VAL, ec='#7D6608', fs=8.5, fw='bold', tc='#7D6608', lw=1.2)

# Arrow between the two halves
arrow(49.2, 21.5, 51.0, 21.5, lw=1.6, mut=13)

# Outbound arrows to right column outputs
arrow(72.5, 79.3, 76.5, 79.3, lw=1.8, mut=14, color='#229954')  # Stage 1 -> ranking? actually MASI -> ranking
arrow(72.5, 46.0, 76.5, 46.0, lw=1.8, mut=14, color=COL_MASI_CORE)  # MASI -> Hetu Ala
arrow(72.5, 21.5, 76.5, 21.5, lw=1.8, mut=14)  # Validation -> output

# ════════════════════════════════════════════════════════════════
# RIGHT COLUMN — Outputs
# ════════════════════════════════════════════════════════════════
ax.text(87.75, 90, 'Outputs & Findings', ha='center', va='center',
        fontsize=13, fontweight='bold', color='#1B2631')

# Output 1: Top ranking (taller now that LISA is gone)
rbox(78, 66, 19, 21,
     'Village Ranking\n\n'
     '  ① DaqiZhangzi\n'
     '  ② Liujia\n'
     '  ③ Laocheng\n'
     '  ④ Xitai\n'
     '  ⑤ Yongling\n'
     '   ...\n'
     '  ⑬ Hetu Ala village*',
     fc=COL_OUTPUT, ec='#117864', fs=9, fw='bold', tc='#0E6251', lw=1.2)
ax.text(87.75, 64.5, '*outlier ruled out via Z-test',
        ha='center', va='top', fontsize=7.5, style='italic', color='#566573')

# Output 2: Heritage Boundary Spillover discovery (BIG one)
rbox(78, 30, 19, 30,
     'HETU ALA\nANOMALY',
     fc=COL_MASI_CORE, ec='black', fs=11, fw='bold', tc='white', lw=1.4,
     pad=0.4, rounding=0.6)
ax.text(87.75, 51,
        'Z = −4.56',
        ha='center', va='center', fontsize=15, fontweight='bold', color='white')
ax.text(87.75, 47,
        '36×  chimney spillover',
        ha='center', va='center', fontsize=9.5, fontweight='bold', color='white')
ax.text(87.75, 43,
        'Ruins:    97.4%\nVillage:    2.68%',
        ha='center', va='center', fontsize=9, color='white', fontweight='bold')
ax.text(87.75, 38,
        '────────────────',
        ha='center', va='center', fontsize=8, color='white')
ax.text(87.75, 34.5,
        'Heritage Boundary\nSpillover Effect\n— Feature-Selective —',
        ha='center', va='center', fontsize=9, color='white',
        style='italic', fontweight='bold')

# Output 3: Application
rbox(78, 8, 19, 19,
     'Heritage Decision Support\n\n'
     '• Conservation priority\n'
     '• Style monitoring\n'
     '• Policy targeting\n\n'
     'Method transferable to:\n'
     '   Hui / Tibetan / Hakka\n'
     '   vernacular architecture',
     fc='white', ec='#117864', fs=8.5, fw='normal', tc='#0E6251', lw=1.0)

# ════════════════════════════════════════════════════════════════
# Legend at bottom
# ════════════════════════════════════════════════════════════════
legend_items = [
    ('Detection',  COL_DETECT),
    ('MASI Construction', COL_MASI),
    ('Validation', COL_VAL),
    ('Output',     COL_OUTPUT),
    ('Discovery',  COL_MASI_CORE),
]
lx = 30
for name, c in legend_items:
    ax.add_patch(Rectangle((lx, 1.5), 1.6, 1.8, facecolor=c, edgecolor=EDGE, lw=0.6))
    ax.text(lx + 2.0, 2.4, name, ha='left', va='center', fontsize=8.5, color='#1B2631')
    lx += len(name) * 0.85 + 6

# ════════════════════════════════════════════════════════════════
# Save
# ════════════════════════════════════════════════════════════════
out_path = os.path.join(OUTPUT_DIR, 'Fig1_MASI_Net_Framework.png')
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f'[Saved] {out_path}')
plt.close()
