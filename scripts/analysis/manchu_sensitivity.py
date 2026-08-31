# -*- coding: utf-8 -*-
"""
MASI Weight Sensitivity Analysis + Model Performance Visualization
Data: 13 villages, 4 regions (NE/SE/Central/W. Liaoning)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import kendalltau, spearmanr
import os, warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'analysis_output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════
# 1. Data
# ══════════════════════════════════════════════════════════════

village_data = {
    '村落':    ['老城朝鲜村', '赫图阿拉村', '胜利村',   '腰站村',
                '大梨树村',   '河口村',     '王家村',   '正白旗村',
                '丁字峪村',   '刘家村',
                '大齐东杖子村', '下烧锅村', '戏台村'],
    '地区':    ['辽宁东北', '辽宁东北', '辽宁东北', '辽宁东北',
                '辽宁东南', '辽宁东南', '辽宁东南', '辽宁东南',
                '辽宁中部', '辽宁中部',
                '辽宁西部', '辽宁西部', '辽宁西部'],
    '建筑数':  [23, 53, 60, 67,  18,  82, 16, 16,  36, 21,  24, 17, 30],
    '硬山顶':  [76, 115, 135, 129, 41, 115, 51, 31,  83, 49,  63,  7, 10],
    '分离式烟囱': [10,  3,  26,  21,  0,   4,  3,  0,   0, 41,  61,  0,  3],
    '装饰性南窗': [112, 190, 298, 245, 121, 292, 76, 44, 194, 104, 126, 84, 261],
}

# Faster R-CNN performance (IoU=0.5)
model_perf = {
    'Category':   ['Det. Chimney', 'Gable Roof', 'Orn. S-Window', 'Overall'],
    'Precision':  [0.9149, 0.7841, 0.8449, 0.8478],
    'Recall':     [0.9556, 1.0000, 0.9495, 0.9602],
    'F1 Score':   [0.9348, 0.8790, 0.8942, 0.9005],
}
F1_BY_FEAT = {'分离式烟囱': 0.9348, '硬山顶': 0.8790, '装饰性南窗': 0.8942}

df = pd.DataFrame(village_data)
FEATURES = ['硬山顶', '分离式烟囱', '装饰性南窗']

REGION_EN = {
    '辽宁东北': 'NE Liaoning',
    '辽宁东南': 'SE Liaoning',
    '辽宁中部': 'Central Liaoning',
    '辽宁西部': 'W. Liaoning',
}
FEAT_EN = {
    '硬山顶': 'Gable Roof',
    '分离式烟囱': 'Det. Chimney',
    '装饰性南窗': 'Orn. S-Window',
}
VILLAGE_EN = {
    '老城朝鲜村': 'Laocheng', '赫图阿拉村': 'Hetu Ala',
    '胜利村': 'Shengli', '腰站村': 'Yaozhan',
    '大梨树村': 'Dalishu', '河口村': 'Hekou',
    '王家村': 'Wangjia', '正白旗村': 'Zhengbaiqi',
    '丁字峪村': 'Dingziyu', '刘家村': 'Liujia',
    '大齐东杖子村': 'DaqiDongZhangzi', '下烧锅村': 'Xishaoguo', '戏台村': 'Xitai',
}
REGION_COLOR = {
    '辽宁东北': '#E07B5C',
    '辽宁东南': '#5C7EE0',
    '辽宁中部': '#5CBE5C',
    '辽宁西部': '#9B59B6',
}

for f in FEATURES:
    df[f'{f}_栋率'] = df[f] / df['建筑数']

norm_df = df.copy()
for f in FEATURES:
    col = f'{f}_栋率'
    mn, mx = df[col].min(), df[col].max()
    norm_df[f'{f}_norm'] = (df[col] - mn) / (mx - mn) if mx > mn else 0.0

# ══════════════════════════════════════════════════════════════
# 2. Weight schemes (6 variants)
# ══════════════════════════════════════════════════════════════

total_f1 = sum(F1_BY_FEAT.values())
w_f1 = {f: F1_BY_FEAT[f] / total_f1 for f in FEATURES}

inv_f1 = {f: 1 / F1_BY_FEAT[f] for f in FEATURES}
total_inv = sum(inv_f1.values())
w_inv_f1 = {f: inv_f1[f] / total_inv for f in FEATURES}

SCHEMES = {
    'S1\nExpert\n(current)':   {'硬山顶': 0.20, '分离式烟囱': 0.50, '装饰性南窗': 0.30},
    'S2\nEqual\nWeight':       {'硬山顶': 1/3,  '分离式烟囱': 1/3,  '装饰性南窗': 1/3},
    'S3\nF1-Prop.\nWeight':    w_f1,
    'S4\nF1-Inv.\nWeight':     w_inv_f1,
    'S5\nChimney\nDom.(0.60)': {'硬山顶': 0.15, '分离式烟囱': 0.60, '装饰性南窗': 0.25},
    'S6\nChimney\nRed.(0.35)': {'硬山顶': 0.25, '分离式烟囱': 0.35, '装饰性南窗': 0.40},
}

SCHEME_KEYS = list(SCHEMES.keys())
N_S = len(SCHEME_KEYS)
N_V = len(df)

masi_scores = {}
masi_ranks  = {}
for sname, weights in SCHEMES.items():
    masi = sum(weights[f] * norm_df[f'{f}_norm'] for f in FEATURES).values * 100
    masi_scores[sname] = masi
    masi_ranks[sname]  = pd.Series(masi).rank(ascending=False, method='min').astype(int).values

villages = df['村落'].tolist()
regions  = df['地区'].tolist()
villages_en = [VILLAGE_EN[v] for v in villages]

# ══════════════════════════════════════════════════════════════
# 3. Print summary table
# ══════════════════════════════════════════════════════════════

SEP = '=' * 78
print(SEP)
print('  MASI Weight Sensitivity — Village Rankings (1=best style, 13 villages)')
print(SEP)
print(f"{'Village':<16} {'Region':<14}" + ''.join([f'  S{i+1}' for i in range(N_S)]))
print('-' * 64)
for j in range(N_V):
    row = f'{VILLAGE_EN[villages[j]]:<16} {REGION_EN[regions[j]]:<14}'
    for sname in SCHEME_KEYS:
        row += f'  {masi_ranks[sname][j]:>3}'
    print(row)

print(f'\n{"Scheme":<6}  {"Gable Roof":>10}  {"Det. Chimney":>12}  {"Orn. S-Window":>13}')
print('-' * 44)
for i, (sname, w) in enumerate(SCHEMES.items()):
    sname_clean = sname.replace('\n', ' ')
    print(f'S{i+1:<4}  {w["硬山顶"]:>10.3f}  {w["分离式烟囱"]:>12.3f}  {w["装饰性南窗"]:>13.3f}  {sname_clean}')

tau_matrix = np.zeros((N_S, N_S))
for i, s1 in enumerate(SCHEME_KEYS):
    for j, s2 in enumerate(SCHEME_KEYS):
        tau, _ = kendalltau(masi_ranks[s1], masi_ranks[s2])
        tau_matrix[i, j] = tau

upper = tau_matrix[np.triu_indices(N_S, k=1)]
print(f'\n  Kendall τ  min={upper.min():.3f}  mean={upper.mean():.3f}  max={upper.max():.3f}')
print(f'  → {"All scheme rankings highly consistent — expert weight selection is robust" if upper.min() > 0.70 else "Some ranking divergence — discuss in paper"}')

# ══════════════════════════════════════════════════════════════
# 4. Fig A: Model performance (dual panel)
# ══════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Faster R-CNN (ResNet50-vd + FPN) — Manchu Architecture Detection Performance (IoU=0.5)',
             fontsize=12, fontweight='bold')

# Left: grouped bar chart
ax = axes[0]
perf_df = pd.DataFrame(model_perf)
x = np.arange(len(perf_df))
w_bar = 0.24
bar_colors = ['#4472C4', '#ED7D31', '#70AD47']

for k, (metric, color) in enumerate(zip(['Precision', 'Recall', 'F1 Score'], bar_colors)):
    bars = ax.bar(x + (k - 1) * w_bar, perf_df[metric], w_bar,
                  label=metric, color=color, alpha=0.88, edgecolor='white')
    for bar, val in zip(bars, perf_df[metric]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(perf_df['Category'], rotation=0, ha='center', fontsize=10)
ax.set_ylim(0.72, 1.10)
ax.set_ylabel('Score', fontsize=11)
ax.set_title('Per-Class and Overall Detection Metrics', fontsize=11, fontweight='bold')
ax.axhline(y=0.9, color='gray', linestyle='--', alpha=0.35, linewidth=1)
ax.text(3.65, 0.901, '0.90', color='gray', fontsize=8)
ax.legend(fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Right: horizontal bar chart
ax2 = axes[1]
cn = ['Det. Chimney', 'Gable Roof', 'Orn. S-Window']
prec_v = [0.9149, 0.7841, 0.8449]
rec_v  = [0.9556, 1.0000, 0.9495]
f1_v   = [0.9348, 0.8790, 0.8942]
y_pos  = np.arange(len(cn))

ax2.barh(y_pos + 0.20, prec_v, 0.22, label='Precision', color='#4472C4', alpha=0.85)
ax2.barh(y_pos + 0.00, rec_v,  0.22, label='Recall',    color='#ED7D31', alpha=0.85)
ax2.barh(y_pos - 0.20, f1_v,   0.22, label='F1 Score',  color='#70AD47', alpha=0.85)

for i, (p, r, f) in enumerate(zip(prec_v, rec_v, f1_v)):
    ax2.text(p + 0.003, i + 0.20, f'{p:.3f}', va='center', fontsize=9)
    ax2.text(r + 0.003, i + 0.00, f'{r:.3f}', va='center', fontsize=9)
    ax2.text(f + 0.003, i - 0.20, f'{f:.3f}', va='center', fontsize=9)

ax2.set_yticks(y_pos)
ax2.set_yticklabels(cn, fontsize=10)
ax2.set_xlim(0.72, 1.12)
ax2.axvline(x=0.9, color='gray', linestyle='--', alpha=0.35, linewidth=1)
ax2.set_xlabel('Score', fontsize=11)
ax2.set_title('Precision / Recall / F1 Score per Class', fontsize=11, fontweight='bold')
ax2.legend(fontsize=10, loc='lower right')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.tight_layout()
out_perf = os.path.join(OUTPUT_DIR, 'FigA_Model_Performance.png')
plt.savefig(out_perf, dpi=300, bbox_inches='tight')
print(f'\n[Saved] {out_perf}')
plt.close()

# ══════════════════════════════════════════════════════════════
# 5. Fig B: MASI line chart + rank heatmap (13 villages)
# ══════════════════════════════════════════════════════════════

v_colors_list = [
    '#C0392B', '#E74C3C', '#F1948A', '#CB4335',
    '#1A5276', '#2980B9', '#7FB3D3', '#5DADE2',
    '#1E8449', '#27AE60',
    '#6C3483', '#9B59B6', '#A569BD',
]
v_styles = ['-o', '-s', '-^', '-D', '--o', '--s', '--^', '--D', ':P', ':*', '-.o', '-.s', '-.^']
x_s = np.arange(N_S)
scheme_short_names = [
    'S1\nExpert', 'S2\nEqual', 'S3\nF1-Prop.',
    'S4\nF1-Inv.', 'S5\nCh.0.60', 'S6\nCh.0.35'
]
rank_matrix = np.array([masi_ranks[s] for s in SCHEME_KEYS])

# FigB1: MASI line chart
fig, ax = plt.subplots(figsize=(18, 7))
fig.suptitle('MASI Weight Sensitivity Analysis — Village MASI across Weight Schemes',
             fontsize=13, fontweight='bold')

for i, (village, region) in enumerate(zip(villages, regions)):
    scores = [masi_scores[s][i] for s in SCHEME_KEYS]
    ax.plot(x_s, scores, v_styles[i], color=v_colors_list[i],
            label=f'{VILLAGE_EN[village]} ({REGION_EN[region][:2]})',
            linewidth=2.0, markersize=7, alpha=0.9)

ax.set_xticks(x_s)
ax.set_xticklabels(scheme_short_names, fontsize=10)
ax.set_ylabel('MASI Index (%)', fontsize=11)
ax.set_title('(Flat lines = robust conclusions; crossing lines = rank instability)',
             fontsize=10)
ax.legend(loc='upper right', bbox_to_anchor=(1.18, 1.02), fontsize=8.5, ncol=1)
ax.grid(axis='y', alpha=0.25, linestyle='--')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
out_b1 = os.path.join(OUTPUT_DIR, 'FigB1_MASI_Lines.png')
plt.savefig(out_b1, dpi=300, bbox_inches='tight')
print(f'[Saved] {out_b1}')
plt.close()

# FigB2: Rank heatmap
fig, ax2 = plt.subplots(figsize=(18, 7))
fig.suptitle('MASI Weight Sensitivity Analysis — Village MASI Rank Heatmap across Weight Schemes',
             fontsize=13, fontweight='bold')

im = ax2.imshow(rank_matrix, cmap='RdYlGn_r', aspect='auto', vmin=1, vmax=N_V)
ax2.set_xticks(range(N_V))
ax2.set_xticklabels(villages_en, rotation=0, ha='center', fontsize=9)
ax2.set_yticks(range(N_S))
ax2.set_yticklabels([f'S{i+1}' for i in range(N_S)], fontsize=11)
ax2.set_title('(Green=high rank; Red=low rank; Consistent color=stable conclusion)',
              fontsize=10)

for i in range(N_S):
    for j in range(N_V):
        r = rank_matrix[i, j]
        ax2.text(j, i, str(r), ha='center', va='center',
                 fontsize=11, fontweight='bold',
                 color='white' if r <= 2 or r >= N_V - 1 else 'black')

plt.colorbar(im, ax=ax2, label='Rank (1=best)', shrink=0.75, pad=0.02)

rank_std = np.std(rank_matrix, axis=0)
for j, std_v in enumerate(rank_std):
    ax2.text(j, -0.18, f'σ={std_v:.1f}',
             ha='center', va='top', fontsize=9.5, fontweight='bold', color='black',
             transform=ax2.get_xaxis_transform())

plt.tight_layout(rect=[0, 0.06, 1, 0.97])
out_b2 = os.path.join(OUTPUT_DIR, 'FigB2_MASI_Ranks.png')
plt.savefig(out_b2, dpi=300, bbox_inches='tight')
print(f'[Saved] {out_b2}')
plt.close()

# ══════════════════════════════════════════════════════════════
# 6. Fig C: Kendall τ matrix + S1 vs S2–S6 (6 separate figures)
# ══════════════════════════════════════════════════════════════

scheme_short_map = {1: 'Equal', 2: 'F1-Prop.', 3: 'F1-Inv.',
                    4: 'Ch. Dom.', 5: 'Ch. Red.'}
patches_r = [mpatches.Patch(color=v, label=REGION_EN[k]) for k, v in REGION_COLOR.items()]
s1_key = SCHEME_KEYS[0]

# FigC1: Kendall τ heatmap
fig, ax_tau = plt.subplots(figsize=(8, 7))
im = ax_tau.imshow(tau_matrix, cmap='Blues', vmin=0.4, vmax=1.0)
short_labels = [f'S{i+1}' for i in range(N_S)]
ax_tau.set_xticks(range(N_S))
ax_tau.set_xticklabels(short_labels, fontsize=12)
ax_tau.set_yticks(range(N_S))
ax_tau.set_yticklabels(short_labels, fontsize=12)
ax_tau.set_title("Kendall's τ Ranking Consistency Matrix\n"
                 "(τ > 0.80 = highly consistent)",
                 fontsize=12, fontweight='bold')
for i in range(N_S):
    for j in range(N_S):
        color = 'white' if tau_matrix[i, j] > 0.82 else 'black'
        ax_tau.text(j, i, f'{tau_matrix[i,j]:.2f}', ha='center', va='center',
                    fontsize=12, fontweight='bold', color=color)
plt.colorbar(im, ax=ax_tau, shrink=0.85, label="Kendall's τ")
plt.tight_layout()
out_c1 = os.path.join(OUTPUT_DIR, 'FigC1_Kendall_Tau.png')
plt.savefig(out_c1, dpi=300, bbox_inches='tight')
print(f'[Saved] {out_c1}')
plt.close()

# FigC2–FigC6: S1 vs S2 through S1 vs S6
for idx2 in range(1, N_S):
    sk2 = SCHEME_KEYS[idx2]
    s_num = idx2 + 1
    scheme_short = scheme_short_map[idx2]

    sc1 = masi_scores[s1_key]
    sc2 = masi_scores[sk2]
    tau_12, _ = kendalltau(masi_ranks[s1_key], masi_ranks[sk2])
    rs_12, _  = spearmanr(sc1, sc2)

    fig, ax_s = plt.subplots(figsize=(10, 8))

    x_range = max(sc1.max() - sc1.min(), 1e-9)
    y_range = max(sc2.max() - sc2.min(), 1e-9)

    for j in range(N_V):
        region = regions[j]
        ax_s.scatter(sc1[j], sc2[j],
                     color=REGION_COLOR[region], s=110, zorder=5,
                     edgecolors='white', linewidth=1.2)
        # Repulsion: push label away from all other points
        fx, fy = 0.0, 0.0
        for k in range(N_V):
            if k != j:
                ddx = (sc1[j] - sc1[k]) / x_range
                ddy = (sc2[j] - sc2[k]) / y_range
                d2 = ddx**2 + ddy**2 + 1e-9
                fx += ddx / d2
                fy += ddy / d2
        mag = np.sqrt(fx**2 + fy**2)
        off_x = int(fx / mag * 30) if mag > 0 else 10
        off_y = int(fy / mag * 20) if mag > 0 else 8
        ha = 'left' if off_x >= 0 else 'right'
        va = 'bottom' if off_y >= 0 else 'top'
        ax_s.annotate(VILLAGE_EN[villages[j]], (sc1[j], sc2[j]),
                      textcoords='offset points', xytext=(off_x, off_y),
                      fontsize=8, color=REGION_COLOR[region], fontweight='bold',
                      ha=ha, va=va)

    lim_lo = min(sc1.min(), sc2.min()) - 5
    lim_hi = max(sc1.max(), sc2.max()) + 5
    ax_s.plot([lim_lo, lim_hi], [lim_lo, lim_hi], 'k--', alpha=0.35, linewidth=1.2)
    ax_s.set_xlabel('S1 Expert MASI (%)', fontsize=11)
    ax_s.set_ylabel(f'S{s_num} {scheme_short} MASI (%)', fontsize=11)
    ax_s.set_title(f'Weight Scheme Ranking Consistency\n'
                   f'S1 Expert vs S{s_num} {scheme_short}  '
                   f'(τ={tau_12:.3f},  rs={rs_12:.3f})',
                   fontsize=12, fontweight='bold')
    ax_s.legend(handles=patches_r, fontsize=9, loc='upper left')
    ax_s.spines['top'].set_visible(False)
    ax_s.spines['right'].set_visible(False)

    plt.tight_layout()
    out_cn = os.path.join(OUTPUT_DIR, f'FigC{s_num}_S1_vs_S{s_num}.png')
    plt.savefig(out_cn, dpi=300, bbox_inches='tight')
    print(f'[Saved] {out_cn}')
    plt.close()

# ══════════════════════════════════════════════════════════════
# 7. Fig D: Rank standard deviation — per-village rank stability
# ══════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(14, 5))
rank_std  = np.std(rank_matrix, axis=0)
rank_mean = rank_matrix.mean(axis=0)
bar_colors_v = [REGION_COLOR[r] for r in regions]

bars = ax.bar(villages_en, rank_std, color=bar_colors_v,
              edgecolor='white', width=0.6, alpha=0.85)
for bar, std_v, mean_v in zip(bars, rank_std, rank_mean):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'σ={std_v:.2f}\n(avg rank {mean_v:.1f})',
            ha='center', va='bottom', fontsize=8.5, fontweight='bold')

ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, linewidth=1.2)
ax.text(12.5, 1.02, 'σ=1.0', color='gray', fontsize=9)
ax.set_ylabel('Cross-Scheme Rank SD (σ)', fontsize=11)
ax.set_title('Village MASI Rank Stability across 6 Weight Schemes\n'
             '(Lower σ = more stable rank = more reliable conclusion)',
             fontsize=12, fontweight='bold')
ax.set_xticks(range(N_V))
ax.set_xticklabels(villages_en, rotation=0, ha='center', fontsize=8.5)
ax.set_ylim(0, rank_std.max() * 1.5)

patches_r = [mpatches.Patch(color=v, label=REGION_EN[k]) for k, v in REGION_COLOR.items()]
ax.legend(handles=patches_r, fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
out_std = os.path.join(OUTPUT_DIR, 'FigD_Rank_Stability.png')
plt.savefig(out_std, dpi=300, bbox_inches='tight')
print(f'[Saved] {out_std}')
plt.close()

print(f'\n{"="*60}')
print('  Sensitivity analysis complete! 4 figures saved:')
print('  FigA_Model_Performance.png  — Precision/Recall/F1')
print('  FigB_MASI_Sensitivity.png   — MASI lines + rank heatmap')
print('  FigC_Weight_Consistency.png — Kendall τ + S1 vs S2–S6 scatter')
print('  FigD_Rank_Stability.png     — Rank stability bar chart')
print(f'{"="*60}')
