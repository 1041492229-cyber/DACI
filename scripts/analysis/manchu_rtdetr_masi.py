# -*- coding: utf-8 -*-
"""
manchu_rtdetr_masi.py

Recompute MASI on top of RT-DETR detection counts and compare to the
FRCN-based MASI.

Inputs (already produced):
    analysis_output/RT-DETR_MASI/village_counts_rtdetr.json   (corrected labels)

Outputs (all in analysis_output/RT-DETR_MASI/):
    masi_table_rtdetr.csv                  village x scheme MASI scores
    masi_ranks_rtdetr.csv                  village x scheme ranks
    Fig1_MASI_S1_ranking.png              S1 (expert) ranking bar
    Fig2_kendall_tau_matrix.png            6x6 weight robustness
    Fig3_FRCN_vs_RTDETR_MASI.png           Spearman cross-detector consistency
    Fig4_HetuAla_zscore.png                z-score anomaly check
    summary_report.txt                     console output
"""

import io, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import kendalltau, spearmanr

if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['figure.dpi'] = 120

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / 'analysis_output' / 'RT-DETR_MASI'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ════════════════════════════════════════════════════════════════
# 1. Load RT-DETR counts (corrected labels) + FRCN hardcoded counts
# ════════════════════════════════════════════════════════════════
counts_json = json.load(
    open(OUT_DIR / 'village_counts_rtdetr.json', encoding='utf-8'))

VILLAGE_EN_ORDER = ['Laocheng', 'Hetu Ala', 'Shengli', 'Yaozhan',
                    'Dalishu', 'Hekou', 'Wangjia', 'Zhengbaiqi',
                    'Dingziyu', 'Liujia', 'DaqiDongZhangzi',
                    'Xishaoguo', 'Xitai']
REGION_EN_ORDER = ['NE Liaoning'] * 4 + ['SE Liaoning'] * 4 + \
                  ['Central Liaoning'] * 2 + ['W. Liaoning'] * 3

# FRCN baseline counts (from manchu_analysis.py)
FRCN = {
    'Roof':    [76, 115, 135, 129, 41, 115, 51, 31, 83, 49, 63, 7, 10],
    'Chimney': [10, 3, 26, 21, 0, 4, 3, 0, 0, 41, 61, 0, 3],
    'Window':  [112, 190, 298, 245, 121, 292, 76, 44, 194, 104, 126, 84, 261],
}

# Field-measured constants
BLDG = [23, 53, 60, 67, 18, 82, 16, 16, 36, 21, 24, 17, 30]

# RT-DETR counts in same village order
v_by_en = {v['village_en']: v for v in counts_json['villages']}
RTDETR = {
    'Roof':    [v_by_en[en]['gable_roof']       for en in VILLAGE_EN_ORDER],
    'Chimney': [v_by_en[en]['detached_chimney'] for en in VILLAGE_EN_ORDER],
    'Window':  [v_by_en[en]['orn_s_window']     for en in VILLAGE_EN_ORDER],
}
n_imgs = [v_by_en[en]['n_images'] for en in VILLAGE_EN_ORDER]

FEATURES = ['Roof', 'Chimney', 'Window']
FEAT_FULL = {'Roof': 'Gable Roof', 'Chimney': 'Det. Chimney',
             'Window': 'Orn. S-Window'}
FEAT_COLOR = {'Roof': '#C0392B', 'Chimney': '#F39C12', 'Window': '#27AE60'}

# F1 per feature from FRCN custom_voc_eval (used by S3/S4 derivation)
F1_FRCN = {'Roof': 0.8790, 'Chimney': 0.9348, 'Window': 0.8942}


# ════════════════════════════════════════════════════════════════
# 2. Compute per-bldg rate, Min-Max normalize, apply 6 weight schemes
# ════════════════════════════════════════════════════════════════
def compute_masi(counts_dict, bldg):
    df = pd.DataFrame({'Village': VILLAGE_EN_ORDER,
                       'Region':  REGION_EN_ORDER,
                       'Bldg':    bldg})
    for f in FEATURES:
        df[f'{f}_count'] = counts_dict[f]
        df[f'{f}_rate']  = df[f'{f}_count'] / df['Bldg']
        mn, mx = df[f'{f}_rate'].min(), df[f'{f}_rate'].max()
        df[f'{f}_norm']  = (df[f'{f}_rate'] - mn) / (mx - mn) if mx > mn else 0.0
    return df


# Schemes — same six as manchu_sensitivity.py
total_f1 = sum(F1_FRCN.values())
S3 = {f: F1_FRCN[f] / total_f1 for f in FEATURES}
inv = {f: 1 / F1_FRCN[f] for f in FEATURES}
S4 = {f: inv[f] / sum(inv.values()) for f in FEATURES}

SCHEMES = {
    'S1 Expert (0.20,0.50,0.30)':
        {'Roof': 0.20, 'Chimney': 0.50, 'Window': 0.30},
    'S2 Equal (1/3,1/3,1/3)':
        {'Roof': 1/3,  'Chimney': 1/3,  'Window': 1/3},
    'S3 F1-Proportional':
        S3,
    'S4 F1-Inverse':
        S4,
    'S5 Chimney-Dominant (0.60)':
        {'Roof': 0.15, 'Chimney': 0.60, 'Window': 0.25},
    'S6 Chimney-Reduced (0.35)':
        {'Roof': 0.25, 'Chimney': 0.35, 'Window': 0.40},
}
SCHEME_LABELS = list(SCHEMES.keys())


def apply_schemes(df):
    scores = {}
    ranks  = {}
    for sname, w in SCHEMES.items():
        s = sum(w[f] * df[f'{f}_norm'] for f in FEATURES).values * 100
        scores[sname] = s
        ranks[sname]  = pd.Series(s).rank(ascending=False,
                                          method='min').astype(int).values
    return scores, ranks


df_frcn   = compute_masi(FRCN,   BLDG)
df_rtdetr = compute_masi(RTDETR, BLDG)

scores_frcn,   ranks_frcn   = apply_schemes(df_frcn)
scores_rtdetr, ranks_rtdetr = apply_schemes(df_rtdetr)


# ════════════════════════════════════════════════════════════════
# 3. Save tables
# ════════════════════════════════════════════════════════════════
def write_csv_scores(scores, ranks, name):
    rows = []
    for j, v in enumerate(VILLAGE_EN_ORDER):
        row = {'Village': v, 'Region': REGION_EN_ORDER[j]}
        for s in SCHEME_LABELS:
            row[f'{s} MASI']  = round(float(scores[s][j]), 2)
            row[f'{s} Rank']  = int(ranks[s][j])
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT_DIR / name, index=False, encoding='utf-8-sig')
    print(f'[saved] {OUT_DIR / name}')


write_csv_scores(scores_rtdetr, ranks_rtdetr, 'masi_table_rtdetr.csv')
write_csv_scores(scores_frcn,   ranks_frcn,   'masi_table_frcn.csv')


# Save raw per-village counts side-by-side for both detectors
side_by_side = pd.DataFrame({
    'Village': VILLAGE_EN_ORDER,
    'Region':  REGION_EN_ORDER,
    'Bldg':    BLDG,
    'n_imgs':  n_imgs,
    'Roof_FRCN':    FRCN['Roof'],    'Roof_RTDETR':    RTDETR['Roof'],
    'Chim_FRCN':    FRCN['Chimney'], 'Chim_RTDETR':    RTDETR['Chimney'],
    'Window_FRCN':  FRCN['Window'],  'Window_RTDETR':  RTDETR['Window'],
    'MASI_S1_FRCN':   [round(float(s), 2) for s in scores_frcn[SCHEME_LABELS[0]]],
    'MASI_S1_RTDETR': [round(float(s), 2) for s in scores_rtdetr[SCHEME_LABELS[0]]],
    'Rank_S1_FRCN':   [int(r) for r in ranks_frcn[SCHEME_LABELS[0]]],
    'Rank_S1_RTDETR': [int(r) for r in ranks_rtdetr[SCHEME_LABELS[0]]],
})
side_by_side.to_csv(OUT_DIR / 'counts_and_masi_side_by_side.csv',
                    index=False, encoding='utf-8-sig')
print(f'[saved] {OUT_DIR / "counts_and_masi_side_by_side.csv"}')


# ════════════════════════════════════════════════════════════════
# 4. Console summary
# ════════════════════════════════════════════════════════════════
report = []

def out(line=''):
    report.append(line)
    print(line)


out('=' * 86)
out(f'  MASI Recomputation on RT-DETR detections (detector: RT-DETR ResNet50-vd)')
out('=' * 86)
out('')

out('--- Weight scheme reference ---')
out(f"{'Scheme':<32}  {'Roof':>7}  {'Chim':>7}  {'Wind':>7}")
out('-' * 60)
for s, w in SCHEMES.items():
    out(f"{s:<32}  {w['Roof']:>7.3f}  {w['Chimney']:>7.3f}  {w['Window']:>7.3f}")
out('')

# RT-DETR S1 ranking
s1 = SCHEME_LABELS[0]
order = np.argsort(-scores_rtdetr[s1])
out(f'--- RT-DETR village ranking under S1 (Expert weight) ---')
out(f"{'Rank':>4}  {'Village':<18} {'Region':<18} {'MASI':>7}")
out('-' * 56)
for i, j in enumerate(order, 1):
    out(f"{i:>4}  {VILLAGE_EN_ORDER[j]:<18} {REGION_EN_ORDER[j]:<18} "
        f"{scores_rtdetr[s1][j]:>7.2f}")
out('')

# 6x6 Kendall τ for RT-DETR
N_S = len(SCHEME_LABELS)
tau_rtdetr = np.zeros((N_S, N_S))
for i, s1 in enumerate(SCHEME_LABELS):
    for j, s2 in enumerate(SCHEME_LABELS):
        tau_rtdetr[i, j], _ = kendalltau(ranks_rtdetr[s1], ranks_rtdetr[s2])

upper_rt = tau_rtdetr[np.triu_indices(N_S, k=1)]
out(f'--- RT-DETR weight robustness (6x6 Kendall tau, upper triangle) ---')
out(f"  min={upper_rt.min():.3f}   mean={upper_rt.mean():.3f}   max={upper_rt.max():.3f}")
s1_min = min(tau_rtdetr[0, j] for j in range(N_S) if j != 0)
out(f"  S1 (expert) min tau vs any other scheme = {s1_min:.3f}")
out('')

# FRCN baseline for reference
tau_frcn = np.zeros((N_S, N_S))
for i, s1 in enumerate(SCHEME_LABELS):
    for j, s2 in enumerate(SCHEME_LABELS):
        tau_frcn[i, j], _ = kendalltau(ranks_frcn[s1], ranks_frcn[s2])
upper_fr = tau_frcn[np.triu_indices(N_S, k=1)]
out(f'--- FRCN weight robustness (for comparison) ---')
out(f"  min={upper_fr.min():.3f}   mean={upper_fr.mean():.3f}   max={upper_fr.max():.3f}")
out('')

# Cross-detector consistency under S1
s1 = SCHEME_LABELS[0]
rho, p = spearmanr(ranks_frcn[s1], ranks_rtdetr[s1])
tau_cross, _ = kendalltau(ranks_frcn[s1], ranks_rtdetr[s1])
out('--- Cross-detector ranking consistency (S1 Expert weight) ---')
out(f"  Spearman rho(FRCN, RT-DETR) = {rho:.3f}  (p = {p:.4f})")
out(f"  Kendall  tau(FRCN, RT-DETR) = {tau_cross:.3f}")
out('')

out(f"{'Village':<18} {'FRCN_rank':>9} {'RT_rank':>9} {'delta':>6}")
out('-' * 48)
for j in range(13):
    fr = ranks_frcn[s1][j]
    rt = ranks_rtdetr[s1][j]
    out(f"{VILLAGE_EN_ORDER[j]:<18} {fr:>9d} {rt:>9d} {rt-fr:>+6d}")
out('')

# Hetu Ala z-score (RT-DETR-based)
hetu_idx = VILLAGE_EN_ORDER.index('Hetu Ala')
masi_arr = scores_rtdetr[s1]
mu, sigma = masi_arr.mean(), masi_arr.std(ddof=1)
z_rt = (masi_arr[hetu_idx] - mu) / sigma
masi_arr_f = scores_frcn[s1]
mu_f, sigma_f = masi_arr_f.mean(), masi_arr_f.std(ddof=1)
z_f = (masi_arr_f[hetu_idx] - mu_f) / sigma_f

out('--- Hetu Ala z-score (anomaly check) ---')
out(f"  FRCN:    MASI={masi_arr_f[hetu_idx]:.2f}, mean={mu_f:.2f}, "
    f"sd={sigma_f:.2f}, Z = {z_f:+.2f}")
out(f"  RT-DETR: MASI={masi_arr[hetu_idx]:.2f}, mean={mu:.2f}, "
    f"sd={sigma:.2f}, Z = {z_rt:+.2f}")
out('')


# ════════════════════════════════════════════════════════════════
# 5. Figures
# ════════════════════════════════════════════════════════════════

# Fig 1 — S1 MASI ranking bar (RT-DETR)
fig, ax = plt.subplots(figsize=(12, 5.5))
s1 = SCHEME_LABELS[0]
order = np.argsort(-scores_rtdetr[s1])
colors = ['#E74C3C' if r == 'NE Liaoning' else
          '#3498DB' if r == 'SE Liaoning' else
          '#2ECC71' if r == 'Central Liaoning' else '#9B59B6'
          for r in [REGION_EN_ORDER[j] for j in order]]
bars = ax.bar(range(13), scores_rtdetr[s1][order], color=colors,
              edgecolor='white', linewidth=0.7)
ax.set_xticks(range(13))
ax.set_xticklabels([VILLAGE_EN_ORDER[j] for j in order],
                  rotation=30, ha='right')
ax.set_ylabel('MASI (S1 Expert weight)', fontsize=11, fontweight='bold')
ax.set_title('Village MASI ranking (RT-DETR detector, S1 expert weights)',
             fontsize=13, fontweight='bold')
ax.axhline(masi_arr.mean(), color='gray', linestyle='--', alpha=0.6,
           label=f'Mean = {masi_arr.mean():.1f}')
for i, j in enumerate(order):
    ax.text(i, scores_rtdetr[s1][j] + 1.5,
            f'{scores_rtdetr[s1][j]:.1f}',
            ha='center', va='bottom', fontsize=9, fontweight='bold')
from matplotlib.patches import Patch
legend_handles = [Patch(facecolor='#E74C3C', label='NE Liaoning'),
                  Patch(facecolor='#3498DB', label='SE Liaoning'),
                  Patch(facecolor='#2ECC71', label='Central Liaoning'),
                  Patch(facecolor='#9B59B6', label='W. Liaoning')]
ax.legend(handles=legend_handles, loc='upper right', fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(OUT_DIR / 'Fig1_MASI_S1_ranking.png', dpi=200, bbox_inches='tight')
plt.close()
print(f'[saved] Fig1_MASI_S1_ranking.png')


# Fig 2 — 6x6 Kendall tau matrix (RT-DETR)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, mat, title in [(axes[0], tau_frcn,   'FRCN'),
                       (axes[1], tau_rtdetr, 'RT-DETR')]:
    im = ax.imshow(mat, cmap='RdYlGn', vmin=0.6, vmax=1.0)
    ax.set_xticks(range(N_S))
    ax.set_yticks(range(N_S))
    short = [s.split(' ')[0] for s in SCHEME_LABELS]
    ax.set_xticklabels(short, rotation=45, ha='right')
    ax.set_yticklabels(short)
    for i in range(N_S):
        for j in range(N_S):
            color = 'white' if mat[i, j] < 0.85 else 'black'
            ax.text(j, i, f'{mat[i, j]:.2f}', ha='center', va='center',
                    fontsize=9, color=color, fontweight='bold')
    ax.set_title(f"{title}  (tau_min={mat[np.triu_indices(N_S, k=1)].min():.3f}, "
                 f"mean={mat[np.triu_indices(N_S, k=1)].mean():.3f})",
                 fontsize=11, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8, label='Kendall tau')

fig.suptitle('MASI Weight Robustness — Kendall tau across 6 weighting schemes',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(OUT_DIR / 'Fig2_kendall_tau_matrix.png', dpi=200, bbox_inches='tight')
plt.close()
print(f'[saved] Fig2_kendall_tau_matrix.png')


# Fig 3 — FRCN vs RT-DETR consistency scatter (under S1)
fig, ax = plt.subplots(figsize=(8, 8))
s1 = SCHEME_LABELS[0]
ax.scatter(scores_frcn[s1], scores_rtdetr[s1], s=110,
           c=['#E74C3C' if r == 'NE Liaoning' else
              '#3498DB' if r == 'SE Liaoning' else
              '#2ECC71' if r == 'Central Liaoning' else '#9B59B6'
              for r in REGION_EN_ORDER],
           edgecolor='black', linewidth=1, alpha=0.85, zorder=3)
for j, v in enumerate(VILLAGE_EN_ORDER):
    ax.annotate(v, (scores_frcn[s1][j], scores_rtdetr[s1][j]),
                xytext=(6, 6), textcoords='offset points', fontsize=9)
lo = min(scores_frcn[s1].min(), scores_rtdetr[s1].min()) - 5
hi = max(scores_frcn[s1].max(), scores_rtdetr[s1].max()) + 5
ax.plot([lo, hi], [lo, hi], 'k--', alpha=0.4, label='y = x')
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel('MASI score (FRCN-based)', fontsize=11, fontweight='bold')
ax.set_ylabel('MASI score (RT-DETR-based)', fontsize=11, fontweight='bold')
ax.set_title(f'Cross-detector MASI consistency (S1 Expert weights)\n'
             f'Spearman ρ(rank) = {rho:.3f},  Kendall τ(rank) = {tau_cross:.3f}',
             fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.legend(handles=legend_handles + [plt.Line2D([0], [0], color='k', linestyle='--',
          alpha=0.4, label='y = x')], loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig(OUT_DIR / 'Fig3_FRCN_vs_RTDETR_MASI.png', dpi=200, bbox_inches='tight')
plt.close()
print(f'[saved] Fig3_FRCN_vs_RTDETR_MASI.png')


# Fig 4 — Hetu Ala z-score
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, scores, mu, sd, z, title in [
    (axes[0], scores_frcn[s1],   mu_f, sigma_f, z_f,  'FRCN'),
    (axes[1], scores_rtdetr[s1], mu,    sigma,   z_rt, 'RT-DETR'),
]:
    sorted_idx = np.argsort(-scores)
    cols = ['#C0392B' if i == hetu_idx else '#95A5A6' for i in sorted_idx]
    ax.bar(range(13), scores[sorted_idx], color=cols, edgecolor='white')
    ax.set_xticks(range(13))
    ax.set_xticklabels([VILLAGE_EN_ORDER[i] for i in sorted_idx],
                       rotation=30, ha='right', fontsize=8.5)
    ax.axhline(mu,        color='black', lw=1.3, label=f'mean = {mu:.2f}')
    ax.axhline(mu - sd,   color='gray', lw=0.8, linestyle='--', alpha=0.6,
               label=f'-1σ = {mu - sd:.2f}')
    ax.axhline(mu - 2*sd, color='gray', lw=0.8, linestyle='--', alpha=0.6,
               label=f'-2σ = {mu - 2*sd:.2f}')
    ax.set_ylabel('MASI (S1)', fontsize=10)
    ax.set_title(f'{title}  -  Hetu Ala Z = {z:+.2f}',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
fig.suptitle('Hetu Ala anomaly check  (red = Hetu Ala village)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'Fig4_HetuAla_zscore.png', dpi=200, bbox_inches='tight')
plt.close()
print(f'[saved] Fig4_HetuAla_zscore.png')


# Save the console report
(OUT_DIR / 'summary_report.txt').write_text('\n'.join(report), encoding='utf-8')
print(f'\n[saved] {OUT_DIR / "summary_report.txt"}')
print('\n=== DONE ===')
