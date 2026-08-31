# -*- coding: utf-8 -*-
"""
manchu_entropy_weight.py

Compute Entropy Weight Method (EWM) weights for MASI on both FRCN and
RT-DETR detection outputs.  Compare with the current author-assumed weights.

Outputs to analysis_output/RT-DETR_MASI/entropy_weights/:
    ewm_weights.csv
    ewm_vs_current_comparison.csv
    Fig_ewm_weights.png
    Fig_ewm_masi_ranking.png
    summary_report.txt
"""

import io, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import spearmanr, kendalltau

if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
mpl.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / 'analysis_output' / 'RT-DETR_MASI' / 'entropy_weights'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ════════════════════════════════════════════════════════════════
# Data — same as manchu_rtdetr_masi.py
# ════════════════════════════════════════════════════════════════
counts_json = json.load(open(ROOT / 'analysis_output' / 'RT-DETR_MASI'
                             / 'village_counts_rtdetr.json', encoding='utf-8'))

VILLAGES = ['Laocheng', 'Hetu Ala', 'Shengli', 'Yaozhan',
           'Dalishu', 'Hekou', 'Wangjia', 'Zhengbaiqi',
           'Dingziyu', 'Liujia', 'DaqiDongZhangzi',
           'Xishaoguo', 'Xitai']
REGIONS  = ['NE Liaoning']*4 + ['SE Liaoning']*4 + \
          ['Central Liaoning']*2 + ['W. Liaoning']*3
BLDG     = [23, 53, 60, 67, 18, 82, 16, 16, 36, 21, 24, 17, 30]

FRCN = {
    'Roof':    [76, 115, 135, 129, 41, 115, 51, 31, 83, 49, 63, 7, 10],
    'Chimney': [10, 3, 26, 21, 0, 4, 3, 0, 0, 41, 61, 0, 3],
    'Window':  [112, 190, 298, 245, 121, 292, 76, 44, 194, 104, 126, 84, 261],
}

v_by_en = {v['village_en']: v for v in counts_json['villages']}
RTDETR = {
    'Roof':    [v_by_en[en]['gable_roof']       for en in VILLAGES],
    'Chimney': [v_by_en[en]['detached_chimney'] for en in VILLAGES],
    'Window':  [v_by_en[en]['orn_s_window']     for en in VILLAGES],
}

FEATURES = ['Roof', 'Chimney', 'Window']
CURRENT = {'Roof': 0.20, 'Chimney': 0.50, 'Window': 0.30}


# ════════════════════════════════════════════════════════════════
# Min-Max normalization (matches MASI pipeline)
# ════════════════════════════════════════════════════════════════
def per_bldg_rates(counts, bldg):
    return {f: np.array(counts[f]) / np.array(bldg) for f in FEATURES}


def min_max(arr):
    mn, mx = arr.min(), arr.max()
    return (arr - mn) / (mx - mn) if mx > mn else np.zeros_like(arr)


# ════════════════════════════════════════════════════════════════
# Entropy Weight Method
#   - Operates on the (already Min-Max normalized) rates
#   - p_ij = x_ij / sum_i(x_ij)  for each feature j
#   - e_j  = -1/ln(n) * sum_i(p_ij * ln(p_ij))    with 0*ln(0)=0
#   - d_j  = 1 - e_j
#   - w_j  = d_j / sum_j(d_j)
#
# Tiny epsilon added to avoid log(0) issues (some villages get 0 after
# Min-Max), which is the standard practice in Chinese EWM literature.
# ════════════════════════════════════════════════════════════════
def entropy_weights(rates, eps=1e-6):
    n = len(VILLAGES)
    k = 1.0 / np.log(n)
    weights = {}
    entropies = {}
    info_utils = {}
    for f in FEATURES:
        x = min_max(rates[f]) + eps
        p = x / x.sum()
        e = -k * np.sum(p * np.log(p))
        d = 1 - e
        entropies[f]  = e
        info_utils[f] = d
    total_d = sum(info_utils.values())
    for f in FEATURES:
        weights[f] = info_utils[f] / total_d
    return weights, entropies, info_utils


# ════════════════════════════════════════════════════════════════
# MASI scoring
# ════════════════════════════════════════════════════════════════
def masi_scores(rates, weights):
    norm = {f: min_max(rates[f]) for f in FEATURES}
    return 100 * sum(weights[f] * norm[f] for f in FEATURES)


# ════════════════════════════════════════════════════════════════
# Pipeline
# ════════════════════════════════════════════════════════════════
def analyze(name, counts):
    print('\n' + '=' * 76)
    print(f'  EWM on {name} counts')
    print('=' * 76)

    rates = per_bldg_rates(counts, BLDG)
    w_ewm, e, d = entropy_weights(rates)

    print(f"  {'Feature':<10} {'Entropy e':>11} {'Info d':>9} {'Weight':>9}")
    for f in FEATURES:
        print(f"  {f:<10} {e[f]:>11.4f} {d[f]:>9.4f} {w_ewm[f]:>9.4f}")
    print(f"  Sum of weights = {sum(w_ewm.values()):.4f}")

    # MASI under EWM weights vs Current weights
    m_ewm     = masi_scores(rates, w_ewm)
    m_current = masi_scores(rates, CURRENT)
    rank_ewm     = pd.Series(m_ewm).rank(ascending=False, method='min').astype(int).values
    rank_current = pd.Series(m_current).rank(ascending=False, method='min').astype(int).values

    rho, p = spearmanr(rank_ewm, rank_current)
    tau, _ = kendalltau(rank_ewm, rank_current)
    print(f"\n  MASI ranking consistency (EWM vs Current):")
    print(f"     Spearman rho = {rho:.4f}  (p = {p:.4f})")
    print(f"     Kendall  tau = {tau:.4f}")

    return {
        'name': name, 'rates': rates, 'weights': w_ewm,
        'entropies': e, 'info': d,
        'masi_ewm': m_ewm, 'masi_current': m_current,
        'rank_ewm': rank_ewm, 'rank_current': rank_current,
        'rho': rho, 'tau': tau, 'p': p,
    }


frcn_res   = analyze('FRCN',    FRCN)
rtdetr_res = analyze('RT-DETR', RTDETR)


# ════════════════════════════════════════════════════════════════
# Save tables
# ════════════════════════════════════════════════════════════════
weights_table = pd.DataFrame({
    'feature':        FEATURES,
    'EWM_FRCN':       [frcn_res['weights'][f]   for f in FEATURES],
    'EWM_RT-DETR':    [rtdetr_res['weights'][f] for f in FEATURES],
    'current':        [CURRENT[f] for f in FEATURES],
})
weights_table.to_csv(OUT_DIR / 'ewm_weights.csv', index=False, encoding='utf-8-sig')

comp = pd.DataFrame({
    'Village':        VILLAGES,
    'Region':         REGIONS,
    'MASI_EWM_FRCN':       [round(float(v), 2) for v in frcn_res['masi_ewm']],
    'MASI_Current_FRCN':   [round(float(v), 2) for v in frcn_res['masi_current']],
    'Rank_EWM_FRCN':       frcn_res['rank_ewm'],
    'Rank_Current_FRCN':   frcn_res['rank_current'],
    'MASI_EWM_RTDETR':     [round(float(v), 2) for v in rtdetr_res['masi_ewm']],
    'MASI_Current_RTDETR': [round(float(v), 2) for v in rtdetr_res['masi_current']],
    'Rank_EWM_RTDETR':     rtdetr_res['rank_ewm'],
    'Rank_Current_RTDETR': rtdetr_res['rank_current'],
})
comp.to_csv(OUT_DIR / 'ewm_vs_current_comparison.csv',
            index=False, encoding='utf-8-sig')


# ════════════════════════════════════════════════════════════════
# Figures
# ════════════════════════════════════════════════════════════════
# Fig 1 — Weight comparison
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(FEATURES))
w = 0.27
ax.bar(x - w, [frcn_res['weights'][f] for f in FEATURES], w,
       label='EWM (FRCN detections)', color='#3498DB', edgecolor='white')
ax.bar(x,     [rtdetr_res['weights'][f] for f in FEATURES], w,
       label='EWM (RT-DETR detections)', color='#2ECC71', edgecolor='white')
ax.bar(x + w, [CURRENT[f] for f in FEATURES], w,
       label='Current authors (0.20, 0.50, 0.30)', color='#E74C3C', edgecolor='white')

for i, f in enumerate(FEATURES):
    ax.text(i - w, frcn_res['weights'][f] + 0.01,
            f'{frcn_res["weights"][f]:.3f}', ha='center', fontsize=9, fontweight='bold')
    ax.text(i, rtdetr_res['weights'][f] + 0.01,
            f'{rtdetr_res["weights"][f]:.3f}', ha='center', fontsize=9, fontweight='bold')
    ax.text(i + w, CURRENT[f] + 0.01,
            f'{CURRENT[f]:.3f}', ha='center', fontsize=9, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(FEATURES, fontsize=11)
ax.set_ylabel('Weight', fontsize=11, fontweight='bold')
ax.set_ylim(0, 0.75)
ax.set_title('Entropy Weight Method vs Current author weights',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=9, loc='upper left')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(OUT_DIR / 'Fig_ewm_weights.png', dpi=200, bbox_inches='tight')
plt.close()

# Fig 2 — MASI ranking under EWM vs current
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
for ax, res, label in [(axes[0], frcn_res, 'FRCN'),
                       (axes[1], rtdetr_res, 'RT-DETR')]:
    order = np.argsort(-res['masi_ewm'])
    x_p = np.arange(13)
    cols = ['#3498DB'] * 13
    ax.bar(x_p - 0.2, res['masi_ewm'][order],     0.4, label='EWM',
           color='#3498DB', edgecolor='white')
    ax.bar(x_p + 0.2, res['masi_current'][order], 0.4, label='Current',
           color='#E74C3C', edgecolor='white', alpha=0.85)
    ax.set_xticks(x_p)
    ax.set_xticklabels([VILLAGES[j] for j in order], rotation=35, ha='right',
                       fontsize=9)
    ax.set_ylabel('MASI score', fontsize=10)
    w_str = ', '.join(f'{res["weights"][f]:.2f}' for f in FEATURES)
    ax.set_title(
        f'{label}: EWM weights ({w_str})\n'
        f'vs Current (0.20, 0.50, 0.30)  --  '
        f'Spearman rho = {res["rho"]:.3f}',
        fontsize=11, fontweight='bold')
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(OUT_DIR / 'Fig_ewm_masi_ranking.png', dpi=200, bbox_inches='tight')
plt.close()


# ════════════════════════════════════════════════════════════════
# Summary report
# ════════════════════════════════════════════════════════════════
lines = []

def out(s=''):
    lines.append(s)
    print(s)

out()
out('=' * 76)
out('  ENTROPY WEIGHT METHOD - SUMMARY')
out('=' * 76)
out()
out(f"{'Feature':<10} {'EWM(FRCN)':>11} {'EWM(RTDETR)':>13} {'Current':>9}")
for f in FEATURES:
    out(f"{f:<10} {frcn_res['weights'][f]:>11.4f} "
        f"{rtdetr_res['weights'][f]:>13.4f} {CURRENT[f]:>9.4f}")
out()
out('Consistency between EWM-MASI and Current-MASI rankings:')
out(f"   FRCN:    Spearman rho = {frcn_res['rho']:.3f}  (p = {frcn_res['p']:.4f})")
out(f"   RT-DETR: Spearman rho = {rtdetr_res['rho']:.3f}  (p = {rtdetr_res['p']:.4f})")
out()
out('Interpretation:')
out('  - If rho > 0.90: Current weights are statistically validated by EWM')
out('  - If 0.70 < rho < 0.90: Moderate validation; report both for transparency')
out('  - If rho < 0.70: Significant divergence; discussion needed')
out()
out('Recommended paper move:')
out('  Report BOTH weight schemes side-by-side as a sensitivity analysis.')
out('  Frame current weights as expert-prior, EWM weights as data-driven cross-check.')

(OUT_DIR / 'summary_report.txt').write_text('\n'.join(lines), encoding='utf-8')

print(f'\n[saved] all outputs in: {OUT_DIR}')
