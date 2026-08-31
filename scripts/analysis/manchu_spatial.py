# -*- coding: utf-8 -*-
"""
Manchu Village Architecture — Spatial Autocorrelation Analysis
Global Moran's I + Local Moran's I (LISA) + Spatial Map Visualization
Data: 13 villages, 4 regions (NE/SE/Central/W. Liaoning)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import os, warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'analysis_output')
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(42)

# ══════════════════════════════════════════════════════════════
# 1. Data (13 villages, 4 regions)
# ══════════════════════════════════════════════════════════════

village_data = {
    '村落':      ['老城朝鲜村', '赫图阿拉村', '胜利村',   '腰站村',
                  '大梨树村',   '河口村',     '王家村',   '正白旗村',
                  '丁字峪村',   '刘家村',
                  '大齐东杖子村', '下烧锅村', '戏台村'],
    '地区':      ['辽宁东北',   '辽宁东北',   '辽宁东北', '辽宁东北',
                  '辽宁东南',   '辽宁东南',   '辽宁东南', '辽宁东南',
                  '辽宁中部',   '辽宁中部',
                  '辽宁西部',   '辽宁西部',   '辽宁西部'],
    'lon':       [124.86, 124.87, 124.43, 124.45,
                  123.97, 124.83, 124.01, 123.75,
                  123.54, 123.32,
                  119.30, 120.95, 120.22],
    'lat':       [ 41.72,  41.72,  41.87,  41.86,
                   40.41,  40.42,  40.09,  40.09,
                   40.73,  41.86,
                   40.95,  41.72,  40.62],
    '建筑数':    [23, 53, 60, 67,  18,  82, 16, 16,  36, 21,  24, 17, 30],
    '图像数':    [65, 112, 118, 121, 51, 178, 43, 31,  75, 53,  68, 52, 91],
    '硬山顶':    [76, 115, 135, 129, 41, 115, 51, 31,  83, 49,  63,  7, 10],
    '分离式烟囱':[10,   3,  26,  21,  0,   4,  3,  0,   0, 41,  61,  0,  3],
    '装饰性南窗':[112, 190, 298, 245, 121, 292, 76, 44, 194, 104, 126, 84, 261],
}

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
    '辽宁东北': '#E05C5C',
    '辽宁东南': '#5C7EE0',
    '辽宁中部': '#5CBE5C',
    '辽宁西部': '#9B59B6',
}

for f in FEATURES:
    df[f'{f}_率'] = df[f] / df['图像数'] * 100
    df[f'{f}_栋率'] = df[f] / df['建筑数']

WEIGHTS_MASI = {'硬山顶': 0.20, '分离式烟囱': 0.50, '装饰性南窗': 0.30}
for f in FEATURES:
    col = f'{f}_栋率'
    mn, mx = df[col].min(), df[col].max()
    df[f'{f}_norm'] = (df[col] - mn) / (mx - mn) if mx > mn else 0.0
df['MASI'] = sum(WEIGHTS_MASI[f] * df[f'{f}_norm'] for f in FEATURES) * 100

VARS = {
    'Gable Roof Rate(%)':    df['硬山顶_率'].values,
    'Chimney Rate(%)':       df['分离式烟囱_率'].values,
    'S-Window Rate(%)':      df['装饰性南窗_率'].values,
    'MASI Index(%)':         df['MASI'].values,
}

# ══════════════════════════════════════════════════════════════
# 2. Spatial weight matrix (inverse distance, row-normalized)
# ══════════════════════════════════════════════════════════════

def haversine(lon1, lat1, lon2, lat2):
    R = 6371.0
    dlon = np.radians(lon2 - lon1)
    dlat = np.radians(lat2 - lat1)
    a = (np.sin(dlat/2)**2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2)
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

n = len(df)
lons = df['lon'].values
lats = df['lat'].values

dist_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        if i != j:
            dist_matrix[i, j] = haversine(lons[i], lats[i], lons[j], lats[j])

W_raw = np.where(dist_matrix > 0, 1.0 / dist_matrix, 0.0)
row_sums = W_raw.sum(axis=1, keepdims=True)
W = W_raw / row_sums

# ══════════════════════════════════════════════════════════════
# 3. Global Moran's I + permutation test
# ══════════════════════════════════════════════════════════════

def global_morans_i(y, W):
    z = y - y.mean()
    s2 = (z**2).sum()
    if s2 == 0:
        return 0.0
    return (n / W.sum()) * (z @ W @ z) / s2

def permutation_morans(y, W, n_perm=999):
    obs = global_morans_i(y, W)
    perm_vals = np.array([global_morans_i(np.random.permutation(y), W)
                          for _ in range(n_perm)])
    p = (np.sum(np.abs(perm_vals) >= np.abs(obs)) + 1) / (n_perm + 1)
    z_score = (obs - perm_vals.mean()) / perm_vals.std()
    return obs, p, z_score, perm_vals

# ══════════════════════════════════════════════════════════════
# 4. Local Moran's I (LISA)
# ══════════════════════════════════════════════════════════════

def local_morans_i(y, W):
    z = y - y.mean()
    s2 = (z**2).mean()
    if s2 == 0:
        return np.zeros(n)
    return (z * (W @ z)) / s2

def lisa_quadrant(y, W):
    z = y - y.mean()
    Wz = W @ z
    quad = []
    for zi, wzi in zip(z, Wz):
        if   zi > 0 and wzi > 0: quad.append('HH')
        elif zi < 0 and wzi < 0: quad.append('LL')
        elif zi < 0 and wzi > 0: quad.append('LH')
        else:                     quad.append('HL')
    return quad

def permutation_lisa_p(y, W, n_perm=999):
    obs_li = local_morans_i(y, W)
    perm_li = np.zeros((n_perm, n))
    for k in range(n_perm):
        perm_li[k] = local_morans_i(np.random.permutation(y), W)
    p_vals = (np.sum(np.abs(perm_li) >= np.abs(obs_li), axis=0) + 1) / (n_perm + 1)
    return obs_li, p_vals

# ══════════════════════════════════════════════════════════════
# 5. Print results
# ══════════════════════════════════════════════════════════════

SEP = '=' * 70
print(SEP)
print('  Distance Matrix (km) — 13 villages')
print(SEP)
header = f"{'':12}" + ''.join([f'{VILLAGE_EN[v][:8]:>10}' for v in df['村落']])
print(header)
for i in range(n):
    row = f"{VILLAGE_EN[df['村落'][i]][:10]:12}" + \
          ''.join([f'{dist_matrix[i,j]:>10.1f}' for j in range(n)])
    print(row)

print(f'\n{SEP}')
print("  Global Moran's I — Inverse-distance weights, row-normalized, 999-perm test")
print(SEP)
print(f"{'Variable':<22} {'Moran I':>9} {'Z-score':>8} {'p':>8} {'Sig.':>8} {'Pattern':>14}")
print('-' * 72)

moran_results = {}
for vname, y in VARS.items():
    I, p, z, perm_vals = permutation_morans(y, W)
    sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ('+' if p < 0.10 else 'ns')))
    pattern = 'Positive Cluster' if I > 0 else 'Negative Dispersion'
    if p >= 0.10:
        pattern = 'Random'
    print(f"{vname:<22} {I:>9.4f} {z:>8.3f} {p:>8.4f} {sig:>8} {pattern:>14}")
    moran_results[vname] = (I, p, z, perm_vals)

print('\n  * p<0.05  ** p<0.01  *** p<0.001  + p<0.10  ns not significant')
print('  Positive Cluster: similar values spatially clustered (nearby villages share traits)')
print('  Note: W. Liaoning 3 villages (119–121°E) are ~300–500 km from the eastern cluster')

print(f'\n{SEP}')
print("  Local Moran's I (LISA) — Spatial association type per village")
print(SEP)
print(f"{'Village':<14} {'Region':<14}" +
      ''.join([f'{k[:10]:>12}' for k in VARS]) + f"{'MASI type':>10}")
print('-' * 86)

lisa_data = {}
for vname, y in VARS.items():
    li, lp = permutation_lisa_p(y, W)
    quad = lisa_quadrant(y, W)
    lisa_data[vname] = {'li': li, 'p': lp, 'quad': quad}

for i in range(n):
    row = f"{VILLAGE_EN[df['村落'][i]]:<14} {REGION_EN[df['地区'][i]]:<14}"
    for vname in VARS:
        li = lisa_data[vname]['li'][i]
        lp = lisa_data[vname]['p'][i]
        q  = lisa_data[vname]['quad'][i]
        sig = '*' if lp < 0.05 else ''
        row += f"{q+sig:>12}"
    print(row)
print('\n  HH=High-High cluster (hot spot)  LL=Low-Low cluster (cold spot)')
print('  LH/HL=Spatial outlier (*p<0.05)')
print('  LH: low self, high neighbours — heritage boundary spillover signal')

# ══════════════════════════════════════════════════════════════
# 6. Fig E: Spatial distribution map (bubble chart)
# ══════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 2, figsize=(16, 13))
fig.suptitle('Spatial Distribution of Manchu Village Architecture Features (13 Villages)',
             fontsize=14, fontweight='bold')

MAP_VARS = [
    ('Gable Roof Rate(%)',   df['硬山顶_率'].values,         'YlOrRd', 'Gable Roof Rate (%)'),
    ('Chimney Rate(%)',      df['分离式烟囱_率'].values,      'Blues',  'Chimney Rate (%)'),
    ('S-Window Rate(%)',     df['装饰性南窗_率'].values,      'Greens', 'S-Window Rate (%)'),
    ('MASI Index(%)',        df['MASI'].values,               'RdYlGn', 'MASI Index (%)'),
]

patches_r = [mpatches.Patch(color=v, label=REGION_EN[k]) for k, v in REGION_COLOR.items()]

# Precompute force-repulsion label offsets (same for all subplots)
lon_range = lons.max() - lons.min()
lat_range = lats.max() - lats.min()
map_label_offsets = []
for i in range(n):
    fx, fy = 0.0, 0.0
    for k in range(n):
        if k != i:
            ddx = (lons[i] - lons[k]) / lon_range
            ddy = (lats[i] - lats[k]) / lat_range
            d2 = ddx**2 + ddy**2 + 1e-9
            fx += ddx / d2
            fy += ddy / d2
    mag = np.sqrt(fx**2 + fy**2)
    ox = fx / mag * 0.22 if mag > 0 else 0.08
    oy = fy / mag * 0.13 if mag > 0 else 0.10
    map_label_offsets.append((ox, oy,
                               'left' if ox >= 0 else 'right',
                               'bottom' if oy >= 0 else 'top'))

for ax, (vkey, vals, cmap, cbar_label) in zip(axes.flatten(), MAP_VARS):
    sizes = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9) * 600 + 60
    sc = ax.scatter(lons, lats, c=vals, s=sizes, cmap=cmap,
                    edgecolors='white', linewidths=1.5, zorder=5, alpha=0.92)
    plt.colorbar(sc, ax=ax, shrink=0.70, pad=0.02, label=cbar_label)

    for i, village in enumerate(df['村落']):
        ox, oy, ha_i, va_i = map_label_offsets[i]
        ax.annotate(VILLAGE_EN[village], (lons[i], lats[i]),
                    xytext=(lons[i] + ox, lats[i] + oy),
                    fontsize=7.5, fontweight='bold', ha=ha_i, va=va_i,
                    color=REGION_COLOR[df['地区'][i]])

    I_v, p_v, _, _ = moran_results[vkey]
    sig_v = '**' if p_v < 0.01 else ('*' if p_v < 0.05 else ('+' if p_v < 0.10 else 'ns'))
    ax.set_title(f"{cbar_label} Spatial Distribution\nMoran's I = {I_v:.3f},  p = {p_v:.3f} {sig_v}",
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('Longitude (°E)', fontsize=9)
    ax.set_ylabel('Latitude (°N)', fontsize=9)
    ax.set_xlim(118.0, 126.5)
    ax.set_ylim(39.6, 42.4)
    ax.grid(alpha=0.2, linestyle='--')
    ax.legend(handles=patches_r, fontsize=7.5, loc='lower right')

plt.tight_layout()
out_map = os.path.join(OUTPUT_DIR, 'FigE_Spatial_Distribution.png')
plt.savefig(out_map, dpi=300, bbox_inches='tight')
print(f'\n[Saved] {out_map}')
plt.close()

# ══════════════════════════════════════════════════════════════
# 7. Fig F: Moran scatter plots (4 variables)
# ══════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 2, figsize=(15, 13))
fig.suptitle("Moran Scatter Plots — Architecture Feature Spatial Autocorrelation (13 Villages)",
             fontsize=13, fontweight='bold', y=0.98)

QUAD_COLORS = {'HH': '#C0392B', 'LL': '#2980B9', 'LH': '#F39C12', 'HL': '#8E44AD'}

for ax, (vname, y) in zip(axes.flatten(), VARS.items()):
    z = y - y.mean()
    Wz = W @ z
    z_std  = z / (z.std() + 1e-12)
    Wz_std = Wz / (z.std() + 1e-12)

    I_val, p_val, z_score, perm_vals = moran_results[vname]
    quads = lisa_quadrant(y, W)
    quad_c = [QUAD_COLORS[q] for q in quads]

    ax.scatter(z_std, Wz_std, c=quad_c, s=100,
               edgecolors='white', zorder=5, linewidth=1.2)
    z_range  = z_std.max()  - z_std.min()  + 1e-9
    wz_range = Wz_std.max() - Wz_std.min() + 1e-9
    for i, village in enumerate(df['村落']):
        fx, fy = 0.0, 0.0
        for k in range(n):
            if k != i:
                ddx = (z_std[i]  - z_std[k])  / z_range
                ddy = (Wz_std[i] - Wz_std[k]) / wz_range
                d2 = ddx**2 + ddy**2 + 1e-9
                fx += ddx / d2
                fy += ddy / d2
        mag = np.sqrt(fx**2 + fy**2)
        off_x = int(fx / mag * 26) if mag > 0 else 5
        off_y = int(fy / mag * 16) if mag > 0 else 3
        ha_i = 'left' if off_x >= 0 else 'right'
        va_i = 'bottom' if off_y >= 0 else 'top'
        ax.annotate(VILLAGE_EN[village], (z_std[i], Wz_std[i]),
                    textcoords='offset points', xytext=(off_x, off_y),
                    fontsize=7, ha=ha_i, va=va_i,
                    color=REGION_COLOR[df['地区'][i]])

    slope = np.polyfit(z_std, Wz_std, 1)
    x_line = np.linspace(z_std.min() - 0.3, z_std.max() + 0.3, 100)
    ax.plot(x_line, np.polyval(slope, x_line), 'k-', linewidth=1.8, alpha=0.7)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.4, linewidth=1)
    ax.axvline(0, color='gray', linestyle='--', alpha=0.4, linewidth=1)
    y_pad = (Wz_std.max() - Wz_std.min()) * 0.28
    x_pad = (z_std.max()  - z_std.min())  * 0.15
    ax.set_ylim(Wz_std.min() - y_pad, Wz_std.max() + y_pad)
    ax.set_xlim(z_std.min()  - x_pad, z_std.max()  + x_pad)
    ax.set_xlabel('Standardized value z', fontsize=10)
    ax.set_ylabel('Spatial lag Wz', fontsize=10)
    sig = '**' if p_val < 0.01 else ('*' if p_val < 0.05 else ('+' if p_val < 0.10 else 'ns'))
    ax.set_title(f"{vname}\nMoran's I={I_val:.3f}  p={p_val:.3f} {sig}",
                 fontsize=10, fontweight='bold', pad=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

legend_elems = [mpatches.Patch(color=v, label=f'{k}: {desc}')
                for (k, v), desc in zip(QUAD_COLORS.items(),
                    ['High-High (hot spot)', 'Low-Low (cold spot)',
                     'Low-High (spatial outlier)', 'High-Low (spatial outlier)'])]
fig.legend(handles=legend_elems, loc='lower center', ncol=2, fontsize=9,
           title='LISA Quadrant', bbox_to_anchor=(0.5, 0.01))
plt.tight_layout(rect=[0, 0.08, 1, 0.96])
out_scatter = os.path.join(OUTPUT_DIR, 'FigF_Moran_Scatter.png')
plt.savefig(out_scatter, dpi=300, bbox_inches='tight')
print(f'[Saved] {out_scatter}')
plt.close()

# ══════════════════════════════════════════════════════════════
# 8. Fig G: Permutation test distribution (4 variables)
# ══════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Moran's I Permutation Test Distribution (999 Random Permutations)\n"
             "Grey histogram = null distribution; Red line = observed value",
             fontsize=11, fontweight='bold')

for ax, vname in zip(axes.flatten(), VARS.keys()):
    I_val, p_val, z_sc, perm_vals = moran_results[vname]
    ax.hist(perm_vals, bins=50, color='#95A5A6', edgecolor='white', alpha=0.8)
    ax.axvline(I_val, color='#C0392B', linewidth=2.5, label=f'Observed I={I_val:.3f}')
    ax.axvline(np.percentile(perm_vals, 2.5),  color='#2C3E50', linestyle='--',
               linewidth=1.2, alpha=0.6, label='95% CI')
    ax.axvline(np.percentile(perm_vals, 97.5), color='#2C3E50', linestyle='--',
               linewidth=1.2, alpha=0.6)
    sig = '**' if p_val < 0.01 else ('*' if p_val < 0.05 else ('+' if p_val < 0.10 else 'ns'))
    ax.set_title(f'{vname}\np = {p_val:.4f} {sig}  Z = {z_sc:.2f}',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel("Moran's I", fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
out_perm = os.path.join(OUTPUT_DIR, 'FigG_Permutation_Test.png')
plt.savefig(out_perm, dpi=300, bbox_inches='tight')
print(f'[Saved] {out_perm}')
plt.close()

# ══════════════════════════════════════════════════════════════
# 9. Fig H: Distance decay (feature similarity vs inter-village distance)
# ══════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle('Feature Similarity vs Inter-Village Distance — Distance Decay (4 Variables, 13 Villages)',
             fontsize=13, fontweight='bold')

for ax, (vname, y) in zip(axes.flatten(), VARS.items()):
    z = y - y.mean()
    dists_flat, sim_flat = [], []
    for i in range(n):
        for j in range(i + 1, n):
            dists_flat.append(dist_matrix[i, j])
            sim_flat.append(z[i] * z[j])

    dists_flat = np.array(dists_flat)
    sim_flat   = np.array(sim_flat)

    bins = np.percentile(dists_flat, [0, 25, 50, 75, 100])
    bin_centers, bin_means = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (dists_flat >= lo) & (dists_flat <= hi)
        if mask.sum() > 0:
            bin_centers.append(dists_flat[mask].mean())
            bin_means.append(sim_flat[mask].mean())

    ax.scatter(dists_flat, sim_flat, alpha=0.45, color='#7F8C8D', s=35)
    ax.plot(bin_centers, bin_means, 'o-', color='#C0392B', linewidth=2.2,
            markersize=9, label='Bin mean')
    ax.axhline(0, color='gray', linestyle='--', alpha=0.4)
    ax.set_xlabel('Inter-village Distance (km)', fontsize=11)
    ax.set_ylabel('Feature Covariance z_i × z_j', fontsize=11)
    ax.set_title(f'{vname}\n(Positive = similar; Negative = dissimilar)', fontsize=11, fontweight='bold')
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
out_decay = os.path.join(OUTPUT_DIR, 'FigH_Distance_Decay.png')
plt.savefig(out_decay, dpi=300, bbox_inches='tight')
print(f'[Saved] {out_decay}')
plt.close()

print(f'\n{"="*60}')
print('  Spatial autocorrelation analysis complete! 4 figures:')
print('  FigE_Spatial_Distribution.png — Spatial map (all Liaoning)')
print('  FigF_Moran_Scatter.png        — 4-variable Moran scatter')
print('  FigG_Permutation_Test.png     — Permutation test distributions')
print('  FigH_Distance_Decay.png       — Distance decay curves')
print(f'{"="*60}')
