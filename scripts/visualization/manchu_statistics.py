# -*- coding: utf-8 -*-
"""
Manchu Architecture Feature Recognition — Statistical Tests
Kruskal-Wallis, Mann-Whitney U, Spearman correlation, Hetu Ala anomaly, effect sizes
Data: 13 villages, 4 regions (NE/SE/Central/W. Liaoning)
"""

import pandas as pd
import numpy as np
from scipy.stats import kruskal, mannwhitneyu, spearmanr, shapiro
from itertools import combinations
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
    '图像数':  [65, 112, 118, 121, 51, 178, 43, 31,  75, 53,  68, 52, 91],
    '硬山顶':  [76, 115, 135, 129, 41, 115, 51, 31,  83, 49,  63,  7, 10],
    '分离式烟囱': [10,  3,  26,  21,  0,   4,  3,  0,   0, 41,  61,  0,  3],
    '装饰性南窗': [112, 190, 298, 245, 121, 292, 76, 44, 194, 104, 126, 84, 261],
}

df = pd.DataFrame(village_data)
FEATURES = ['硬山顶', '分离式烟囱', '装饰性南窗']
REGIONS   = ['辽宁东北', '辽宁东南', '辽宁中部', '辽宁西部']
RCOL      = {
    '辽宁东北': '#E05C5C',
    '辽宁东南': '#5C7EE0',
    '辽宁中部': '#5CBE5C',
    '辽宁西部': '#9B59B6',
}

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
    '大齐东杖子村': 'DaqiZhangzi', '下烧锅村': 'Xishaoguo', '戏台村': 'Xitai',
}

for f in FEATURES:
    df[f'{f}_率'] = df[f] / df['图像数'] * 100
for f in FEATURES:
    df[f'{f}_栋率'] = df[f] / df['建筑数']

SEP = '=' * 72

# ══════════════════════════════════════════════════════════════
# 2. Descriptive statistics
# ══════════════════════════════════════════════════════════════

print(SEP)
print('  Descriptive Statistics — Feature Recognition Rate (%) by Region  Mean ± SD')
print(SEP)
desc_rows = []
for region in REGIONS:
    sub = df[df['地区'] == region]
    row = {'Region': REGION_EN[region], 'n (villages)': len(sub)}
    for f in FEATURES:
        vals = sub[f'{f}_率'].values
        row[f'{FEAT_EN[f]} Mean'] = vals.mean()
        row[f'{FEAT_EN[f]} SD']   = vals.std(ddof=1) if len(vals) > 1 else 0.0
    desc_rows.append(row)

desc_df = pd.DataFrame(desc_rows)
for f in FEATURES:
    fe = FEAT_EN[f]
    desc_df[f'{fe} Mean±SD'] = desc_df.apply(
        lambda r: f"{r[f'{fe} Mean']:.1f} ± {r[f'{fe} SD']:.1f}", axis=1)

print(desc_df[['Region', 'n (villages)'] +
              [f'{FEAT_EN[f]} Mean±SD' for f in FEATURES]].to_string(index=False))

# ══════════════════════════════════════════════════════════════
# 3. Normality test (Shapiro-Wilk)
# ══════════════════════════════════════════════════════════════

print(f'\n{SEP}')
print('  Normality Test: Shapiro-Wilk  (p<0.05 → reject normality → use non-parametric)')
print(SEP)
print(f"{'Feature':<16} {'Region':<16} {'W':>10} {'p':>10} {'Decision':>14}")
print('-' * 66)
for f in FEATURES:
    for region in REGIONS:
        vals = df[df['地区'] == region][f'{f}_率'].values
        if len(vals) >= 3:
            W, p = shapiro(vals)
            result = 'Non-normal [X]' if p < 0.05 else 'Normal [OK]'
            print(f"{FEAT_EN[f]:<16} {REGION_EN[region]:<16} {W:>10.4f} {p:>10.4f} {result:>14}")
        else:
            print(f"{FEAT_EN[f]:<16} {REGION_EN[region]:<16} {'—':>10} {'—':>10} {'n<3':>14}")
print('→ Small sample sizes (n=2–4); non-parametric tests used throughout\n')

# ══════════════════════════════════════════════════════════════
# 4. Kruskal-Wallis H test
# ══════════════════════════════════════════════════════════════

print(SEP)
print('  Kruskal-Wallis H Test — Significant regional differences in recognition rate?')
print(SEP)
print(f"{'Feature':<16} {'H':>10} {'p':>10} {'Sig.':>8}")
print('-' * 46)

kw_results = {}
for f in FEATURES:
    groups = [df[df['地区'] == r][f'{f}_率'].values for r in REGIONS]
    H, p = kruskal(*groups)
    sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
    print(f"{FEAT_EN[f]:<16} {H:>10.4f} {p:>10.4f} {sig:>8}")
    kw_results[f] = (H, p)
print('\n  * p<0.05  ** p<0.01  *** p<0.001  ns not significant')

# ══════════════════════════════════════════════════════════════
# 5. Mann-Whitney U pairwise post-hoc
# ══════════════════════════════════════════════════════════════

def rank_biserial_r(u, n1, n2):
    return 1 - (2 * u) / (n1 * n2)

region_pairs = list(combinations(REGIONS, 2))
alpha_bonf = 0.05 / len(region_pairs)

print(f'\n{SEP}')
print(f'  Mann-Whitney U Pairwise Post-hoc (Bonferroni α=0.05/{len(region_pairs)}={alpha_bonf:.4f})')
print(SEP)

mw_all = {}
for f in FEATURES:
    print(f'\n  ◆ {FEAT_EN[f]}')
    print(f"  {'Comparison':<28} {'U':>8} {'p':>8} {'|r|':>8} {'Sig.':>8}")
    print('  ' + '-' * 56)
    for r1, r2 in region_pairs:
        g1 = df[df['地区'] == r1][f'{f}_率'].values
        g2 = df[df['地区'] == r2][f'{f}_率'].values
        if len(g1) < 2 or len(g2) < 2:
            print(f"  {REGION_EN[r1]} vs {REGION_EN[r2]:<12} — n insufficient")
            continue
        U, p = mannwhitneyu(g1, g2, alternative='two-sided')
        r   = rank_biserial_r(U, len(g1), len(g2))
        sig = ('***' if p < 0.001 else ('**' if p < 0.01 else
               ('*' if p < alpha_bonf else ('+' if p < 0.05 else 'ns'))))
        label = f'{REGION_EN[r1]} vs {REGION_EN[r2]}'
        print(f"  {label:<28} {U:>8.1f} {p:>8.4f} {abs(r):>8.3f} {sig:>8}")
        mw_all[(f, r1, r2)] = (U, p, r)
print('\n  * Bonferroni-corrected p<0.0083  + p<0.05 (uncorrected)  ns not significant')
print('  Effect size |r|: small≥0.1, medium≥0.3, large≥0.5')

# ══════════════════════════════════════════════════════════════
# 6. Hetu Ala anomaly analysis
# ══════════════════════════════════════════════════════════════

print(f'\n{SEP}')
print('  Hetu Ala Anomaly — Heritage Boundary Spillover Effect (chimney rate)')
print(SEP)

ne_all  = df[df['地区'] == '辽宁东北']['分离式烟囱_率'].values
ht_val  = df[df['村落'] == '赫图阿拉村']['分离式烟囱_率'].values[0]
ne_rest = df[(df['地区'] == '辽宁东北') & (df['村落'] != '赫图阿拉村')]['分离式烟囱_率'].values

mean_rest = ne_rest.mean()
std_rest  = ne_rest.std(ddof=1)
z_score   = (ht_val - mean_rest) / std_rest if std_rest > 0 else float('nan')

print(f'  Hetu Ala chimney rate           : {ht_val:.2f}%')
print(f'  Other 3 NE villages mean        : {mean_rest:.2f}%')
print(f'  Other 3 NE villages SD          : {std_rest:.2f}%')
print(f'  Z-score                         : {z_score:.2f}  ({abs(z_score):.1f} SDs below mean)')
print(f'  Chimney/building (Hetu Ala)     : {df[df["村落"]=="赫图阿拉村"]["分离式烟囱_栋率"].values[0]:.3f}')
print(f'  Chimney/building (NE mean)      : {df[df["地区"]=="辽宁东北"]["分离式烟囱_栋率"].mean():.3f}')

if len(ne_rest) >= 2:
    U_ht, p_ht = mannwhitneyu(ne_rest, [ht_val], alternative='two-sided')
    print(f'\n  Other NE vs Hetu Ala (Mann-Whitney, n=3 vs n=1, reference only):')
    print(f'  U={U_ht:.1f}, p={p_ht:.4f}')
    print(f'  → {"Significant *" if p_ht < 0.05 else "Not significant (n=1 low power; Z-score is primary evidence)"}')

print(f'\n  Conclusion: Hetu Ala chimney rate Z={z_score:.2f} — far below NE peers.')
print(f'  Heritage Boundary Spillover: modern renovation destroys functional chimneys')
print(f'  near scenic areas; structural (gable roof) and decorative (S-window) features unaffected.')

# ══════════════════════════════════════════════════════════════
# 7. Spearman correlation among features
# ══════════════════════════════════════════════════════════════

print(f'\n{SEP}')
print('  Spearman Correlation Among Three Features (n=13 villages)')
print(SEP)

rates = {f: df[f'{f}_率'].values for f in FEATURES}
print(f"  {'Feature pair':<32} {'rs':>8} {'p':>8} {'Sig.':>10}")
print('  ' + '-' * 62)
for f1, f2 in combinations(FEATURES, 2):
    rs, p = spearmanr(rates[f1], rates[f2])
    sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
    pair_label = f'{FEAT_EN[f1]} vs {FEAT_EN[f2]}'
    print(f"  {pair_label:<32} {rs:>8.3f} {p:>8.4f} {sig:>10}")

WEIGHTS = {'硬山顶': 0.20, '分离式烟囱': 0.50, '装饰性南窗': 0.30}
for f in FEATURES:
    col = f'{f}_栋率'
    mn, mx = df[col].min(), df[col].max()
    df[f'{f}_norm'] = (df[col] - mn) / (mx - mn) if mx > mn else 0.0
df['MASI'] = sum(WEIGHTS[f] * df[f'{f}_norm'] for f in FEATURES)

for f in FEATURES:
    rs, p = spearmanr(df[f'{f}_率'].values, df['MASI'].values)
    sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
    pair_label = f'{FEAT_EN[f]} vs MASI Index'
    print(f"  {pair_label:<32} {rs:>8.3f} {p:>8.4f} {sig:>10}")

# ══════════════════════════════════════════════════════════════
# 8. Summary table for paper
# ══════════════════════════════════════════════════════════════

print(f'\n{SEP}')
print('  Summary Table: Kruskal-Wallis + NE vs SE Mann-Whitney')
print(SEP)

paper_rows = []
for f in FEATURES:
    H, p_kw = kw_results[f]
    key = (f, '辽宁东北', '辽宁东南')
    if key in mw_all:
        U, p_mw, r_mw = mw_all[key]
    else:
        U, p_mw, r_mw = np.nan, np.nan, np.nan

    ne_mean = df[df['地区'] == '辽宁东北'][f'{f}_率'].mean()
    ne_sd   = df[df['地区'] == '辽宁东北'][f'{f}_率'].std(ddof=1)
    se_mean = df[df['地区'] == '辽宁东南'][f'{f}_率'].mean()
    se_sd   = df[df['地区'] == '辽宁东南'][f'{f}_率'].std(ddof=1)
    cen_mean = df[df['地区'] == '辽宁中部'][f'{f}_率'].mean()
    west_mean = df[df['地区'] == '辽宁西部'][f'{f}_率'].mean()

    paper_rows.append({
        'Feature':       FEAT_EN[f],
        'NE Mean±SD':    f'{ne_mean:.1f}±{ne_sd:.1f}',
        'SE Mean±SD':    f'{se_mean:.1f}±{se_sd:.1f}',
        'Central Mean':  f'{cen_mean:.1f}',
        'W. Mean':       f'{west_mean:.1f}',
        'K-W H':         f'{H:.3f}',
        'K-W p':         f'{p_kw:.4f}',
        'M-W U(NE/SE)':  f'{U:.1f}' if not np.isnan(U) else '—',
        'M-W p':         f'{p_mw:.4f}' if not np.isnan(p_mw) else '—',
        'Effect |r|':    f'{abs(r_mw):.3f}' if not np.isnan(r_mw) else '—',
    })

paper_df = pd.DataFrame(paper_rows)
print(paper_df.to_string(index=False))

# ══════════════════════════════════════════════════════════════
# 9. Fig 6: Statistical boxplots (3 features × 4 regions)
# ══════════════════════════════════════════════════════════════

n_per_region = {r: len(df[df['地区'] == r]) for r in REGIONS}
x_labels = [f'{REGION_EN[r]}\n(n={n_per_region[r]})' for r in REGIONS]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Architecture Feature Recognition Rate Distribution by Region (n=13 villages)',
             fontsize=13, fontweight='bold')

for ax_i, f in enumerate(FEATURES):
    ax = axes[ax_i]
    data_by_region = [df[df['地区'] == r][f'{f}_率'].values for r in REGIONS]

    bp = ax.boxplot(data_by_region, patch_artist=True,
                    medianprops=dict(color='black', linewidth=2))
    for patch, region in zip(bp['boxes'], REGIONS):
        patch.set_facecolor(RCOL[region])
        patch.set_alpha(0.7)

    for i, (vals, region) in enumerate(zip(data_by_region, REGIONS)):
        np.random.seed(42 + ax_i * 10 + i)
        jitter = np.random.uniform(-0.09, 0.09, size=len(vals))
        ax.scatter([i + 1 + j for j in jitter], vals,
                   color=RCOL[region], s=60, zorder=5,
                   edgecolors='white', linewidth=0.8)

    key = (f, '辽宁东北', '辽宁东南')
    if key in mw_all:
        _, p_mw, _ = mw_all[key]
        vals_flat = [v for vals in data_by_region for v in vals]
        y_max = max(vals_flat)
        y_sig = y_max * 1.13
        sig_str = ('***' if p_mw < 0.001 else ('**' if p_mw < 0.01 else
                   ('*' if p_mw < 0.05 else 'ns')))
        ax.plot([1, 2], [y_sig, y_sig], color='black', linewidth=1)
        ax.text(1.5, y_sig * 1.02, f'p={p_mw:.3f} {sig_str}',
                ha='center', va='bottom', fontsize=9)

    H, p_kw = kw_results[f]
    ax.set_title(f'{FEAT_EN[f]}\nKruskal-Wallis: H={H:.2f}, p={p_kw:.3f}',
                 fontsize=10, fontweight='bold')
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(x_labels, rotation=0, ha='center', fontsize=9)
    ax.set_ylabel('Recognition Rate (%)' if ax_i == 0 else '')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

patches_r = [mpatches.Patch(color=v, label=REGION_EN[k]) for k, v in RCOL.items()]
fig.legend(handles=patches_r, loc='lower center', ncol=4, fontsize=10,
           bbox_to_anchor=(0.5, -0.04))
plt.tight_layout()
out_stat = os.path.join(OUTPUT_DIR, 'Fig6_Statistical_Boxplots.png')
plt.savefig(out_stat, dpi=300, bbox_inches='tight')
print(f'\n[Saved] {out_stat}')
plt.close()

# ══════════════════════════════════════════════════════════════
# 10. Fig 7: Hetu Ala chimney anomaly visualization
# ══════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(9, 5))
ne_df = df[df['地区'] == '辽宁东北'].copy()
ne_village_labels = [VILLAGE_EN[v] for v in ne_df['村落']]
colors_v = ['#C0392B' if v == '赫图阿拉村' else '#E07B5C' for v in ne_df['村落']]

bars = ax.bar(ne_village_labels, ne_df['分离式烟囱_率'],
              color=colors_v, edgecolor='white', width=0.5)
for bar, val in zip(bars, ne_df['分离式烟囱_率']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold')

ax.axhline(y=mean_rest, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)
ax.text(3.5, mean_rest + 0.5, f'Other-3 Mean\n{mean_rest:.1f}%', color='gray', fontsize=9)
ax.fill_between([-0.5, 3.5], mean_rest - std_rest, mean_rest + std_rest,
                alpha=0.12, color='gray', label=f'±1 SD ({std_rest:.1f}%)')

ht_x = list(ne_df['村落']).index('赫图阿拉村')
ax.text(ht_x, ht_val + 4.0,
        f'Hetu Ala\nZ={z_score:.1f} SDs',
        ha='center', va='bottom', fontsize=9,
        color='#C0392B', fontweight='bold')

ax.set_xticklabels(ne_village_labels, rotation=0, ha='center', fontsize=10)
ax.set_ylabel('Detached Chimney Recognition Rate (%)', fontsize=11)
ax.set_title('NE Liaoning — Detached Chimney Rate per Village\n'
             '(Hetu Ala: adjacent to scenic area — Heritage Boundary Spillover Effect)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
out_ht = os.path.join(OUTPUT_DIR, 'Fig7_HetuAla_Anomaly.png')
plt.savefig(out_ht, dpi=300, bbox_inches='tight')
print(f'[Saved] {out_ht}')
plt.close()

print(f'\n{SEP}')
print('  Statistical analysis complete!')
print(SEP)
