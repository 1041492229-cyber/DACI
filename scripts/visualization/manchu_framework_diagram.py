# -*- coding: utf-8 -*-
"""
manchu_framework_diagram.py

Generate a publication-quality PNG flowchart of the MASI framework.
Output: analysis_output/Fig_Framework.png
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib as mpl
import warnings
warnings.filterwarnings('ignore')

mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
mpl.rcParams['font.size'] = 9
mpl.rcParams['axes.unicode_minus'] = False

# Colors for each phase (consistent academic palette)
COLORS = {
    'P1': '#E3F2FD',  # Light blue - Dataset
    'P2': '#FFF3E0',  # Light orange - Training
    'P3': '#E8F5E9',  # Light green - Inference
    'P4': '#FFEBEE',  # Light red - MASI
    'P5': '#F3E5F5',  # Light purple - Validation
    'P6': '#ECEFF1',  # Light gray - Output
}
BORDERS = {
    'P1': '#1976D2',
    'P2': '#F57C00',
    'P3': '#388E3C',
    'P4': '#C62828',
    'P5': '#7B1FA2',
    'P6': '#455A64',
}

fig, ax = plt.subplots(figsize=(13, 16))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

def add_phase_box(x, y, w, h, color, border, label):
    """Phase container box."""
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.4,rounding_size=0.8",
                         facecolor=color, edgecolor=border, linewidth=1.5)
    ax.add_patch(box)
    # Phase label as a small pill in the top-left corner
    pill = FancyBboxPatch((x + 0.5, y + h - 2.2), 7, 1.6,
                          boxstyle="round,pad=0.1,rounding_size=0.4",
                          facecolor=border, edgecolor=border)
    ax.add_patch(pill)
    ax.text(x + 4, y + h - 1.4, label, fontsize=8.5, fontweight='bold',
            color='white', ha='center', va='center')

def add_sub_box(x, y, w, h, text, fontsize=8, fc='white', ec='#888',
                fontweight='normal', text_color='#222'):
    """A sub-box inside a phase."""
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.2,rounding_size=0.3",
                         facecolor=fc, edgecolor=ec, linewidth=0.8)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, fontsize=fontsize, ha='center',
            va='center', fontweight=fontweight, color=text_color,
            wrap=True)

def add_arrow(x1, y1, x2, y2, lw=1.6, color='#444', style='->'):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle=style, mutation_scale=15,
                          color=color, linewidth=lw,
                          connectionstyle='arc3,rad=0')
    ax.add_patch(arr)


# =====================  PHASE 1  =====================
add_phase_box(5, 86, 90, 11, COLORS['P1'], BORDERS['P1'], 'PHASE 1')
ax.text(50, 95.3, 'Dataset Construction',
        fontsize=11.5, fontweight='bold', ha='center', color=BORDERS['P1'])
add_sub_box(7, 87.5, 27, 6,
            '837 Manchu\narchitecture images\n(VOC XML, 3 classes)',
            fontsize=8.5, fontweight='bold')
add_sub_box(36, 87.5, 27, 6,
            'Multi-annotator labelling\n+ cross-validation\n(quality assurance)',
            fontsize=8.5)
add_sub_box(65, 87.5, 28, 6,
            'Stratified 8:1:1 (seed=42)\nTrain 670 | Val 84 | Test 83\n(Chim 27% / Roof 19% / Wind 54%)',
            fontsize=8.5)
add_arrow(34, 90.5, 36, 90.5)
add_arrow(63, 90.5, 65, 90.5)

# =====================  PHASE 2  =====================
add_phase_box(5, 65, 90, 19, COLORS['P2'], BORDERS['P2'], 'PHASE 2')
ax.text(50, 82.3, 'Detector Training  (3 SOTA architectures, identical splits & hyperparams)',
        fontsize=11.5, fontweight='bold', ha='center', color=BORDERS['P2'])
# 3 detector mini-boxes
add_sub_box(8, 73, 25, 7,
            'Faster R-CNN\nResNet50-vd + FPN\n100 epoch\nVal mAP = 91.11%',
            fontsize=8.5, fontweight='bold', fc='#FFF8E1')
add_sub_box(37, 73, 26, 7,
            'PP-YOLOE+ (m)\nCSP-RepResNet\n300 ep + Mosaic\nVal mAP = 91.30%',
            fontsize=8.5, fontweight='bold', fc='#FFF8E1')
add_sub_box(67, 73, 25, 7,
            'RT-DETR\nResNet50-vd + Hybrid\n100 epoch\nVal mAP = 91.31%',
            fontsize=8.5, fontweight='bold', fc='#FFF8E1')
# Test-set F1 row
add_sub_box(8, 66.3, 84, 5.5,
            'Held-out TEST set (n=83) per-class F1: '
            'FRCN 0.851 | PP-YOLOE+ 0.852 | RT-DETR 0.849   '
            '(spread = 0.003  -->  cross-architecture parity)',
            fontsize=9, fontweight='bold', fc='#FFFDE7', ec=BORDERS['P2'])
# Arrows from 3 boxes down to F1 row
for x in [20, 50, 79]:
    add_arrow(x, 73, x, 71.8, lw=1.2)

# Phase 1 -> Phase 2 connector
add_arrow(50, 86, 50, 84.5, lw=2)

# =====================  PHASE 3  =====================
add_phase_box(5, 51, 90, 12, COLORS['P3'], BORDERS['P3'], 'PHASE 3')
ax.text(50, 61.2, 'Village-Scale Inference  (conf >= 0.5)',
        fontsize=11.5, fontweight='bold', ha='center', color=BORDERS['P3'])
add_sub_box(7, 52.5, 42, 7,
            '13 Manchu villages\n1058 photos in total\n(across NE, SE, W, Central Liaoning)',
            fontsize=8.5, fontweight='bold')
add_sub_box(51, 52.5, 42, 7,
            'Each of 3 detectors -> per-village counts\nC_chim_v, C_roof_v, C_wind_v\n(subprocess isolation across detectors)',
            fontsize=8.5)
add_arrow(49, 56, 51, 56)

# Phase 2 -> Phase 3
add_arrow(50, 65, 50, 63, lw=2)

# =====================  PHASE 4  =====================
add_phase_box(5, 32, 90, 18, COLORS['P4'], BORDERS['P4'], 'PHASE 4')
ax.text(50, 48.3, 'MASI Construction  (per detector, parallel)',
        fontsize=11.5, fontweight='bold', ha='center', color=BORDERS['P4'])
add_sub_box(7, 41, 25, 5.5,
            'Rate\n$R_{v,f}$ = $C_{v,f}$ / $n^{\\,bldg}_v$',
            fontsize=9, fontweight='bold', fc='#FFEBEE')
add_sub_box(34, 41, 30, 5.5,
            'Min-Max normalization\n$\\widetilde{R}_{v,f}$ = $(R_{v,f} - R^{min}_f) / (R^{max}_f - R^{min}_f)$',
            fontsize=9, fontweight='bold', fc='#FFEBEE')
add_sub_box(66, 41, 27, 5.5,
            'Entropy Weight Method (Shannon 1948)\n$\\omega_f$ = $(1-e_f) / \\Sigma_j (1-e_j)$',
            fontsize=9, fontweight='bold', fc='#FFEBEE')
add_arrow(32, 43.7, 34, 43.7)
add_arrow(64, 43.7, 66, 43.7)
# MASI formula
add_sub_box(20, 33.5, 60, 6,
            r'$\mathbf{MASI}_v \, = \, \omega_{chim}\cdot\widetilde{R}_{v,chim} \, + \, \omega_{roof}\cdot\widetilde{R}_{v,roof} \, + \, \omega_{wind}\cdot\widetilde{R}_{v,wind}$',
            fontsize=11.5, fontweight='bold', fc='#FFF', ec=BORDERS['P4'])

# Phase 3 -> Phase 4
add_arrow(50, 51, 50, 50, lw=2)

# =====================  PHASE 5  =====================
add_phase_box(5, 13, 90, 18, COLORS['P5'], BORDERS['P5'], 'PHASE 5')
ax.text(50, 29.3, 'Robustness Validation  (3 orthogonal layers)',
        fontsize=11.5, fontweight='bold', ha='center', color=BORDERS['P5'])
add_sub_box(7, 16, 27, 11,
            'L1: within-detector\n\n6 weight schemes\n(S1-S6)\n\nKendall $\\tau_{min}$ >= 0.59\nTop-3 identical 18/18',
            fontsize=8.5, fontweight='bold', fc='#FFF', ec=BORDERS['P5'])
add_sub_box(37, 16, 26, 11,
            'L2: across-detector\nEWM weight\nconvergence\n\n$\\Delta\\omega_{chim}$ < 0.04\n$\\Delta\\omega_{roof}$ < 0.02\n$\\Delta\\omega_{wind}$ < 0.03',
            fontsize=8.5, fontweight='bold', fc='#FFF', ec=BORDERS['P5'])
add_sub_box(66, 16, 27, 11,
            'L3: cross-detector\nS1-EWM ranking\nSpearman $\\rho$\n\nFRCN vs PP : 0.967\nFRCN vs RT : 0.830\nPP   vs RT : 0.764',
            fontsize=8.5, fontweight='bold', fc='#FFF', ec=BORDERS['P5'])

# Phase 4 -> Phase 5
add_arrow(50, 32, 50, 31, lw=2)

# =====================  PHASE 6  =====================
add_phase_box(5, 0.5, 90, 11, COLORS['P6'], BORDERS['P6'], 'PHASE 6')
ax.text(50, 9.8, 'Output',
        fontsize=11.5, fontweight='bold', ha='center', color=BORDERS['P6'])
add_sub_box(7, 2, 86, 6.3,
            '13-village MASI ranking   (Top-3 identical across all 3 detectors)\n'
            r'Top-3:  Liujia    |    DaqiDongZhangzi    |    Laocheng' '\n'
            'Methodological contribution: reproducible, detector-agnostic, expert-prior-free quantification of Manchu architectural style',
            fontsize=8.5, fontweight='bold', fc='#FFF', ec=BORDERS['P6'])

# Phase 5 -> Phase 6
add_arrow(50, 13, 50, 11.5, lw=2)

# Title
fig.suptitle('Framework: Quantitative Manchu Architecture Style Index (MASI)\n'
             'via SOTA Object Detection and Entropy Weighting',
             fontsize=13, fontweight='bold', y=0.985)

plt.tight_layout(rect=[0, 0, 1, 0.965])

out_path = 'analysis_output/Fig_Framework.png'
plt.savefig(out_path, dpi=240, bbox_inches='tight', facecolor='white')
plt.close()
print(f'[saved] {out_path}')