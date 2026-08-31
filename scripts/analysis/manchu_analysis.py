# -*- coding: utf-8 -*-
"""
Manchu Village Architecture Feature Recognition Results Analysis
Figures: regional recognition rate comparison, MASI ranking, confidence dist., radar charts
Data: 13 villages, 4 regions (NE/SE/Central/W. Liaoning)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'analysis_output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════
# 1. Data (13 villages, 4 regions)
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

conf_data = {
    '目标特征':   ['硬山顶', '分离式烟囱', '装饰性南窗'],
    '≥0.7段':     [43,   51,  210],
    '≥0.8段':     [58,   33,  367],
    '≥0.9段':     [804,  88, 1570],
    '总计':       [905, 172, 2147],
}

df = pd.DataFrame(village_data)
df_conf = pd.DataFrame(conf_data)

FEATURES = ['硬山顶', '分离式烟囱', '装饰性南窗']
REGION_ORDER = ['辽宁东北', '辽宁东南', '辽宁中部', '辽宁西部']
REGION_COLORS = ['#E07B5C', '#5C7EE0', '#5CBE5C', '#B07FD0']
region_color_map = {
    '辽宁东北': '#E07B5C',
    '辽宁东南': '#5C7EE0',
    '辽宁中部': '#5CBE5C',
    '辽宁西部': '#B07FD0',
}

# English name mappings
VILLAGE_EN = {
    '老城朝鲜村': 'Laocheng', '赫图阿拉村': 'Hetu Ala',
    '胜利村': 'Shengli', '腰站村': 'Yaozhan',
    '大梨树村': 'Dalishu', '河口村': 'Hekou',
    '王家村': 'Wangjia', '正白旗村': 'Zhengbaiqi',
    '丁字峪村': 'Dingziyu', '刘家村': 'Liujia',
    '大齐东杖子村': 'DaqiDongZhangzi', '下烧锅村': 'Xishaoguo', '戏台村': 'Xitai',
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
COLORS = {
    '硬山顶':    '#E05C5C',
    '分离式烟囱': '#5C9EE0',
    '装饰性南窗': '#5CBE8C',
}

# ══════════════════════════════════════════════════════════════
# 2. Compute metrics
# ══════════════════════════════════════════════════════════════

for f in FEATURES:
    df[f'{f}_识别率'] = df[f] / df['图像数'] * 100

for f in FEATURES:
    df[f'{f}_栋率'] = df[f] / df['建筑数']

WEIGHTS = {'硬山顶': 0.20, '分离式烟囱': 0.50, '装饰性南窗': 0.30}

for f in FEATURES:
    col = f'{f}_栋率'
    mn, mx = df[col].min(), df[col].max()
    df[f'{f}_norm'] = (df[col] - mn) / (mx - mn) if mx > mn else 0.0

df['MASI'] = sum(WEIGHTS[f] * df[f'{f}_norm'] for f in FEATURES)
df['MASI_pct'] = df['MASI'] * 100

reg = pd.DataFrame({
    '地区': REGION_ORDER,
    '总图像': [df[df['地区'] == r]['图像数'].sum() for r in REGION_ORDER],
    '硬山顶_正': [df[df['地区'] == r]['硬山顶'].sum() for r in REGION_ORDER],
    '分离式烟囱_正': [df[df['地区'] == r]['分离式烟囱'].sum() for r in REGION_ORDER],
    '装饰性南窗_正': [df[df['地区'] == r]['装饰性南窗'].sum() for r in REGION_ORDER],
})
for f in FEATURES:
    reg[f'{f}_率'] = reg[f'{f}_正'] / reg['总图像'] * 100

# ══════════════════════════════════════════════════════════════
# 3. Print summary tables (console stays in Chinese for readability)
# ══════════════════════════════════════════════════════════════

SEP = '=' * 72
print(SEP)
print('  Table 1  Per-village recognition rate (positive / images × 100%)')
print(SEP)
show_cols = ['村落', '地区', '图像数', '硬山顶_识别率', '分离式烟囱_识别率', '装饰性南窗_识别率']
print(df[show_cols].rename(columns={
    '硬山顶_识别率': 'Gable Roof(%)',
    '分离式烟囱_识别率': 'Chimney(%)',
    '装饰性南窗_识别率': 'S-Window(%)'
}).to_string(index=False, float_format='%.1f'))

print()
print(SEP)
print('  Table 2  Regional recognition rate summary')
print(SEP)
print(reg[['地区', '总图像', '硬山顶_率', '分离式烟囱_率', '装饰性南窗_率']].rename(columns={
    '硬山顶_率': 'Gable Roof(%)', '分离式烟囱_率': 'Chimney(%)', '装饰性南窗_率': 'S-Window(%)'
}).to_string(index=False, float_format='%.1f'))

print()
print(SEP)
print('  Table 3  MASI ranking  (weights: Chimney 50% · S-Window 30% · Gable Roof 20%)')
print(SEP)
ranked = df[['村落', '地区', '硬山顶_栋率', '分离式烟囱_栋率', '装饰性南窗_栋率', 'MASI_pct']]\
    .sort_values('MASI_pct', ascending=False).copy()
ranked.insert(0, '排名', range(1, len(ranked) + 1))
print(ranked.rename(columns={
    '硬山顶_栋率': 'GableRoof/Bldg',
    '分离式烟囱_栋率': 'Chimney/Bldg',
    '装饰性南窗_栋率': 'S-Window/Bldg',
    'MASI_pct': 'MASI(%)'
}).to_string(index=False, float_format='%.2f'))

print()
print(SEP)
print('  Table 4  Confidence distribution (all 13 villages)')
print(SEP)
df_conf_show = df_conf.copy()
df_conf_show['≥0.9%'] = df_conf_show['≥0.9段'] / df_conf_show['总计'] * 100
print(df_conf_show.to_string(index=False, float_format='%.1f'))
print(SEP)

# ══════════════════════════════════════════════════════════════
# 4. Fig 1: Regional recognition rate comparison (4 separate figures)
# ══════════════════════════════════════════════════════════════

feat_labels = [FEAT_EN[f] for f in FEATURES]
x = np.arange(len(feat_labels))
bar_w = 0.35

for ax_i, (region, color) in enumerate(zip(REGION_ORDER, REGION_COLORS)):
    fig, ax = plt.subplots(figsize=(8, 6))
    sub = df[df['地区'] == region]
    total_img = sub['图像数'].sum()

    pos_counts = [sub[f].sum() for f in FEATURES]
    rates = [p / total_img * 100 for p in pos_counts]

    ax.bar(x - bar_w/2, [total_img]*3, bar_w, label='Total Images',
           color='#CCCCCC', edgecolor='white')
    ax.bar(x + bar_w/2, pos_counts, bar_w, label='Positive Detections',
           color=color, edgecolor='white')

    y_top = max(total_img, max(pos_counts))
    gap = y_top * 0.018
    for xi, (rate, cnt) in enumerate(zip(rates, pos_counts)):
        ax.text(xi + bar_w/2, cnt + gap, f'{rate:.1f}%',
                ha='center', va='bottom', fontsize=11, color=color, fontweight='bold')

    n_villages = len(sub)
    ax.set_title(f'Manchu Village Architecture Feature Recognition\n{REGION_EN[region]}  (n={n_villages} villages)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(feat_labels, fontsize=12)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_ylim(0, y_top * 1.22)
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    region_safe = REGION_EN[region].replace(' ', '_').replace('.', '')
    out1 = os.path.join(OUTPUT_DIR, f'Fig1_{region_safe}.png')
    plt.savefig(out1, dpi=300, bbox_inches='tight')
    print(f'\n[Saved] {out1}')
    plt.close()

# ══════════════════════════════════════════════════════════════
# 5. Fig 2: MASI ranking horizontal bar
# ══════════════════════════════════════════════════════════════

df_ranked = df.sort_values('MASI_pct', ascending=True)
colors_bar = [region_color_map[r] for r in df_ranked['地区']]
village_labels = [VILLAGE_EN[v] for v in df_ranked['村落']]

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.barh(village_labels, df_ranked['MASI_pct'],
               color=colors_bar, edgecolor='white', height=0.6)

for bar, val in zip(bars, df_ranked['MASI_pct']):
    ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}', va='center', ha='left', fontsize=10, fontweight='bold')

patches = [mpatches.Patch(color=v, label=REGION_EN[k]) for k, v in region_color_map.items()]
ax.legend(handles=patches, loc='lower right', fontsize=10)
ax.set_xlabel('MASI — Manchu Architectural Style Index (%)', fontsize=11)
ax.set_title('MASI Ranking of Manchu Villages\n'
             '(Weights: Det. Chimney 50% · Orn. S-Window 30% · Gable Roof 20%)',
             fontsize=12, fontweight='bold')
ax.set_xlim(0, df_ranked['MASI_pct'].max() * 1.2)
ax.axvline(x=df_ranked['MASI_pct'].mean(), color='gray', linestyle='--', alpha=0.6)
ax.text(df_ranked['MASI_pct'].mean() + 0.3, -0.5, 'Mean',
        color='gray', fontsize=9, va='top')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
out2 = os.path.join(OUTPUT_DIR, 'Fig2_MASI_Ranking.png')
plt.savefig(out2, dpi=300, bbox_inches='tight')
print(f'[Saved] {out2}')
plt.close()

# ══════════════════════════════════════════════════════════════
# 6. Fig 3: Confidence distribution stacked bar
# ══════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(9, 5))
feat_names_en = [FEAT_EN[f] for f in df_conf['目标特征'].tolist()]
totals = df_conf['总计'].tolist()
seg_07 = df_conf['≥0.7段'].tolist()
seg_08 = df_conf['≥0.8段'].tolist()
seg_09 = df_conf['≥0.9段'].tolist()

x = np.arange(len(feat_names_en))
w = 0.5
c1, c2, c3 = '#FFC285', '#FF8040', '#C0392B'

ax.bar(x, seg_09, w, label='Conf. ≥ 0.9', color=c3)
ax.bar(x, seg_08, w, bottom=seg_09, label='Conf. 0.8–0.9', color=c2)
ax.bar(x, seg_07, w, bottom=[a+b for a, b in zip(seg_09, seg_08)],
       label='Conf. 0.7–0.8', color=c1)

for i, (s9, s8, s7, tot) in enumerate(zip(seg_09, seg_08, seg_07, totals)):
    pct9 = s9 / tot * 100
    ax.text(i, s9/2, f'{pct9:.1f}%', ha='center', va='center',
            fontsize=10, color='white', fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(feat_names_en, fontsize=12)
ax.set_ylabel('Positive Sample Count', fontsize=11)
ax.set_title('Confidence Score Distribution (All 13 Villages)', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

for i, tot in enumerate(totals):
    ax.text(i, tot + 10, f'n={tot}', ha='center', fontsize=10, color='#333')

plt.tight_layout()
out3 = os.path.join(OUTPUT_DIR, 'Fig3_Confidence_Dist.png')
plt.savefig(out3, dpi=300, bbox_inches='tight')
print(f'[Saved] {out3}')
plt.close()

# ══════════════════════════════════════════════════════════════
# 7. Radar chart setup
# ══════════════════════════════════════════════════════════════

RADAR_LABELS = ['Gable Roof\n(%)', 'Det. Chimney\n(%)', 'Orn. S-Window\n(%)']
N_R = len(RADAR_LABELS)
ANGLES = np.linspace(0, 2 * np.pi, N_R, endpoint=False).tolist()
ANGLES += ANGLES[:1]

REGION_STYLES = {
    '辽宁东北': {'color': '#E05C5C', 'ls': '-',  'fill': '#E05C5C'},
    '辽宁东南': {'color': '#5C7EE0', 'ls': '--', 'fill': '#5C7EE0'},
    '辽宁中部': {'color': '#5CBE5C', 'ls': '-.', 'fill': '#5CBE5C'},
    '辽宁西部': {'color': '#9B59B6', 'ls': ':',  'fill': '#9B59B6'},
}
VILLAGE_COLORS = {
    '老城朝鲜村': '#C0392B', '赫图阿拉村': '#E74C3C',
    '胜利村':     '#F1948A', '腰站村':     '#CB4335',
    '大梨树村':   '#1A5276', '河口村':     '#2980B9',
    '王家村':     '#7FB3D3', '正白旗村':   '#5DADE2',
    '丁字峪村':   '#1E8449', '刘家村':     '#27AE60',
    '大齐东杖子村': '#6C3483', '下烧锅村': '#9B59B6', '戏台村': '#A569BD',
}

def setup_radar_ax(ax, max_val):
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(ANGLES[:-1])
    ax.set_xticklabels(RADAR_LABELS, fontsize=10)
    ax.set_ylim(0, max_val * 1.15)
    ax.set_yticks([max_val * 0.25, max_val * 0.5, max_val * 0.75, max_val])
    ax.set_yticklabels([f'{max_val*r:.0f}' for r in [0.25, 0.5, 0.75, 1.0]], fontsize=7)
    ax.grid(color='gray', linestyle='--', alpha=0.4)

def plot_village_on_ax(ax, row, color, lw=2, alpha_fill=0.15):
    vals = [row['硬山顶_识别率'], row['分离式烟囱_识别率'], row['装饰性南窗_识别率']]
    vals += vals[:1]
    ax.plot(ANGLES, vals, linewidth=lw, color=color)
    ax.fill(ANGLES, vals, color=color, alpha=alpha_fill)
    return vals

MAX_VAL = max(df['装饰性南窗_识别率'].max(), df['硬山顶_识别率'].max()) * 1.05

# 7a. Individual village radar charts
for _, row in df.iterrows():
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    setup_radar_ax(ax, MAX_VAL)
    color = VILLAGE_COLORS[row['村落']]
    vals = plot_village_on_ax(ax, row, color, lw=2.5, alpha_fill=0.2)

    for angle, val in zip(ANGLES[:-1], vals[:-1]):
        ax.text(angle, val + MAX_VAL * 0.05, f'{val:.1f}%',
                ha='center', va='center', fontsize=10, color=color, fontweight='bold')

    ax.set_title(f'{VILLAGE_EN[row["村落"]]}  [{REGION_EN[row["地区"]]}]\n'
                 f'Architecture Feature Recognition Rate',
                 fontsize=12, fontweight='bold', pad=20)
    plt.tight_layout()
    fname = os.path.join(OUTPUT_DIR, f'Radar_Village_{VILLAGE_EN[row["村落"]]}.png')
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    print(f'[Saved] {fname}')
    plt.close()

# 7b. Per-region overlay radar charts
for region in REGION_ORDER:
    sub = df[df['地区'] == region]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    setup_radar_ax(ax, MAX_VAL)

    for _, row in sub.iterrows():
        color = VILLAGE_COLORS[row['村落']]
        plot_village_on_ax(ax, row, color, lw=2, alpha_fill=0.12)
        vals_raw = [row['硬山顶_识别率'], row['分离式烟囱_识别率'], row['装饰性南窗_识别率']]
        max_i = int(np.argmax(vals_raw))
        ax.text(ANGLES[max_i], vals_raw[max_i] + MAX_VAL * 0.08,
                VILLAGE_EN[row['村落']], ha='center', va='center', fontsize=9,
                color=color, fontweight='bold')

    handles = [mpatches.Patch(color=VILLAGE_COLORS[v], label=VILLAGE_EN[v])
               for v in sub['村落']]
    ax.legend(handles=handles, loc='upper right',
              bbox_to_anchor=(1.35, 1.1), fontsize=9)
    ax.set_title(f'{REGION_EN[region]} — Village Feature Recognition Radar',
                 fontsize=13, fontweight='bold', pad=20)
    plt.tight_layout()
    fname = os.path.join(OUTPUT_DIR, f'Radar_Region_{REGION_EN[region].replace(" ", "_")}.png')
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    print(f'[Saved] {fname}')
    plt.close()

# 7c. Four-region overlay radar (region means)
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
setup_radar_ax(ax, MAX_VAL)

for region in REGION_ORDER:
    sub = df[df['地区'] == region]
    style = REGION_STYLES[region]
    avg_vals = [
        sub['硬山顶_识别率'].mean(),
        sub['分离式烟囱_识别率'].mean(),
        sub['装饰性南窗_识别率'].mean(),
    ]
    avg_vals_plot = avg_vals + avg_vals[:1]
    ax.plot(ANGLES, avg_vals_plot, linewidth=2.5,
            linestyle=style['ls'], color=style['color'],
            label=REGION_EN[region])
    ax.fill(ANGLES, avg_vals_plot, color=style['fill'], alpha=0.12)
    for angle, val in zip(ANGLES[:-1], avg_vals):
        ax.text(angle, val + MAX_VAL * 0.06, f'{val:.1f}%',
                ha='center', va='center', fontsize=10,
                color=style['color'], fontweight='bold')

    for _, row in sub.iterrows():
        vals = [row['硬山顶_识别率'], row['分离式烟囱_识别率'],
                row['装饰性南窗_识别率']] + [row['硬山顶_识别率']]
        ax.plot(ANGLES, vals, linewidth=0.8,
                linestyle=style['ls'], color=style['color'], alpha=0.35)

ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=11)
ax.set_title('Four-Region Architecture Feature Comparison Radar\n'
             '(Bold = region mean; thin = individual villages)',
             fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
out4c = os.path.join(OUTPUT_DIR, 'Radar_FourRegions_Overlay.png')
plt.savefig(out4c, dpi=300, bbox_inches='tight')
print(f'[Saved] {out4c}')
plt.close()

# ══════════════════════════════════════════════════════════════
# 8. Fig 5: Three-feature recognition rate distribution (6 separate figures)
# ══════════════════════════════════════════════════════════════

village_en_list = [VILLAGE_EN[v] for v in df['村落']]
colors_v = [region_color_map[r] for r in df['地区']]
patches_r = [mpatches.Patch(color=v, label=REGION_EN[k]) for k, v in region_color_map.items()]

FEAT_LABELS_EN = {
    '硬山顶':     'Gable Roof Recognition Rate (%)',
    '分离式烟囱': 'Det. Chimney Recognition Rate (%)',
    '装饰性南窗': 'Orn. S-Window Recognition Rate (%)',
}
FEAT_SAFE = {
    '硬山顶':     'GableRoof',
    '分离式烟囱': 'Chimney',
    '装饰性南窗': 'Window',
}

for f in FEATURES:
    rate_col = f'{f}_识别率'
    ylabel   = FEAT_LABELS_EN[f]

    # Per-village bar chart
    fig, ax = plt.subplots(figsize=(17, 6))
    bars = ax.bar(village_en_list, df[rate_col], color=colors_v,
                  edgecolor='white', width=0.6, alpha=0.88)
    for bar, val in zip(bars, df[rate_col]):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + df[rate_col].max() * 0.015,
                    f'{val:.1f}%', ha='center', va='bottom',
                    fontsize=9, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(f'{FEAT_EN[f]} Recognition Rate per Village\n(13 Villages · 4 Regions)',
                 fontsize=12, fontweight='bold')
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(village_en_list, rotation=0, ha='center', fontsize=8.5)
    ax.set_ylim(0, df[rate_col].max() * 1.30)
    ax.legend(handles=patches_r, fontsize=9, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if f == '分离式烟囱':
        ht_pos = list(df['村落']).index('赫图阿拉村')
        ht_v   = df.loc[df['村落'] == '赫图阿拉村', rate_col].values[0]
        ax.text(ht_pos, ht_v + df[rate_col].max() * 0.10,
                'Hetu Ala\n(anomaly low)',
                ha='center', va='bottom', fontsize=9,
                color='#C0392B', fontweight='bold')

    plt.tight_layout()
    out_v = os.path.join(OUTPUT_DIR, f'Fig5_{FEAT_SAFE[f]}_Village.png')
    plt.savefig(out_v, dpi=300, bbox_inches='tight')
    print(f'[Saved] {out_v}')
    plt.close()

    # Regional bar chart
    fig, ax2 = plt.subplots(figsize=(9, 6))
    reg_col = f'{f}_率'
    region_vals = [reg[reg['地区'] == r][reg_col].values[0] for r in REGION_ORDER]
    bar_colors  = [region_color_map[r] for r in REGION_ORDER]
    region_en_labels = [REGION_EN[r] for r in REGION_ORDER]
    bars2 = ax2.bar(region_en_labels, region_vals, color=bar_colors,
                    edgecolor='white', width=0.5, alpha=0.88)
    for bar, val in zip(bars2, region_vals):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + max(region_vals) * 0.02,
                 f'{val:.1f}%', ha='center', va='bottom',
                 fontsize=12, fontweight='bold')
    ax2.set_ylabel(ylabel, fontsize=11)
    ax2.set_title(f'{FEAT_EN[f]} Recognition Rate by Region', fontsize=12, fontweight='bold')
    ax2.set_xticklabels(region_en_labels, rotation=0, ha='center', fontsize=11)
    ax2.set_ylim(0, max(region_vals) * 1.35)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.tight_layout()
    out_r = os.path.join(OUTPUT_DIR, f'Fig5_{FEAT_SAFE[f]}_Region.png')
    plt.savefig(out_r, dpi=300, bbox_inches='tight')
    print(f'[Saved] {out_r}')
    plt.close()

# ══════════════════════════════════════════════════════════════
# 9. Export Excel summary
# ══════════════════════════════════════════════════════════════

with pd.ExcelWriter(os.path.join(OUTPUT_DIR, 'manchu_analysis_summary.xlsx'),
                    engine='openpyxl') as writer:
    out_df = df[['村落', '地区', '建筑数', '图像数',
                 '硬山顶', '分离式烟囱', '装饰性南窗',
                 '硬山顶_识别率', '分离式烟囱_识别率', '装饰性南窗_识别率',
                 '硬山顶_栋率', '分离式烟囱_栋率', '装饰性南窗_栋率', 'MASI_pct']].copy()
    out_df.columns = ['Village', 'Region', 'Buildings', 'Images',
                      'Gable Roof+', 'Chimney+', 'S-Window+',
                      'Gable Roof%', 'Chimney%', 'S-Window%',
                      'GR/Bldg', 'CH/Bldg', 'SW/Bldg', 'MASI%']
    out_df.to_excel(writer, sheet_name='Village Detail', index=False, float_format='%.2f')

    reg_out = reg[['地区', '总图像', '硬山顶_率', '分离式烟囱_率', '装饰性南窗_率']].copy()
    reg_out.columns = ['Region', 'Total Images', 'Gable Roof%', 'Chimney%', 'S-Window%']
    reg_out.to_excel(writer, sheet_name='Regional Summary', index=False, float_format='%.2f')

    ranked_out = df[['村落', '地区', 'MASI_pct']].sort_values('MASI_pct', ascending=False).copy()
    ranked_out.insert(0, 'Rank', range(1, len(ranked_out) + 1))
    ranked_out.columns = ['Rank', 'Village', 'Region', 'MASI%']
    ranked_out.to_excel(writer, sheet_name='MASI Ranking', index=False, float_format='%.2f')

    df_conf.to_excel(writer, sheet_name='Confidence Dist.', index=False)

print(f'\n[Saved] {os.path.join(OUTPUT_DIR, "manchu_analysis_summary.xlsx")}')
print('\nAnalysis complete. All figures saved to:', OUTPUT_DIR)
