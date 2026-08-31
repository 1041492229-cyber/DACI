# -*- coding: utf-8 -*-
"""
manchu_masi_three_detectors.py

End-to-end MASI analysis across three detectors (FRCN / PP-YOLOE+ / RT-DETR),
using Entropy Weight Method (EWM) as the primary weighting (S1) and five
perturbation schemes (S2..S6) as sensitivity tests. No expert-prior scheme.

Inputs:
    analysis_output/RT-DETR_MASI/_bboxes/{frcn|ppyoloe|rtdetr}__<village>.json
        (already produced by manchu_per_village_visual.py Phase 1)

Outputs per detector (one folder each):
    analysis_output/FRCN_MASI/
    analysis_output/PP-YOLOE_MASI/
    analysis_output/RT-DETR_MASI/   (overwrites prior MASI artifacts there)

Each folder contains:
    village_counts_{detector}.json    - per-village counts at conf >= 0.5
    masi_table.csv                    - village x scheme MASI scores and ranks
    ewm_weights.csv                   - the EWM weight vector
    Fig1_S1_ranking.png               - bar of S1 (EWM) ranking
    Fig2_kendall_tau.png              - 6x6 weight-sensitivity matrix
    Fig3_HetuAla_zscore.png           - village-level Z-score, Hetu Ala highlighted
    summary_report.txt                - human-readable summary

Cross-detector outputs (analysis_output/three_detector_comparison/):
    all_ewm_weights.csv
    pairwise_consistency.csv          - Spearman rho, Kendall tau pairwise
    top_villages_overlap.csv
    hetu_ala_chimney_spillover.csv    - chimney ratio (ruins / village) per detector
    Fig_3way_weights.png              - EWM weights side-by-side
    Fig_3way_ranking.png              - MASI rankings side-by-side
    Fig_3way_consistency_heatmap.png
    summary_report.txt
"""

import io, json, os, sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Patch
from scipy.stats import spearmanr, kendalltau

if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['figure.dpi'] = 120


# ════════════════════════════════════════════════════════════════
# Configuration
# ════════════════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parent
BBOX_DIR = ROOT / 'analysis_output' / 'RT-DETR_MASI' / '_bboxes'

DETECTORS = ['frcn', 'ppyoloe', 'rtdetr']
DETECTOR_NAMES = {
    'frcn':    'Faster R-CNN',
    'ppyoloe': 'PP-YOLOE+',
    'rtdetr':  'RT-DETR',
}
DETECTOR_FOLDERS = {
    'frcn':    'FRCN_MASI',
    'ppyoloe': 'PP-YOLOE_MASI',
    'rtdetr':  'RT-DETR_MASI',
}
DETECTOR_COLORS = {
    'frcn':    '#1F77B4',
    'ppyoloe': '#FF7F0E',
    'rtdetr':  '#2CA02C',
}

# Village folder name -> (English name, region, building count)
# Order is fixed (used to align all detectors' rankings)
VILLAGES = [
    ('hetuala（laochengchaoxian)_country', 'Laocheng',         'NE Liaoning',      23),
    ('hetuala_country',                     'Hetu Ala',         'NE Liaoning',      53),
    ('shengli_country',                     'Shengli',          'NE Liaoning',      60),
    ('yaozhan_country',                     'Yaozhan',          'NE Liaoning',      67),
    ('dalishu_country',                     'Dalishu',          'SE Liaoning',      18),
    ('hekou_country',                       'Hekou',            'SE Liaoning',      82),
    ('wangjia_country',                     'Wangjia',          'SE Liaoning',      16),
    ('zhengbaiqi_country',                  'Zhengbaiqi',       'SE Liaoning',      16),
    ('dingziyu_country',                    'Dingziyu',         'Central Liaoning', 36),
    ('liujia_country',                      'Liujia',           'Central Liaoning', 21),
    ('daqidongzhangzi_country',             'DaqiDongZhangzi',  'W. Liaoning',      24),
    ('xiashaoguo_country',                  'Xishaoguo',        'W. Liaoning',      17),
    ('xitai_country',                       'Xitai',            'W. Liaoning',      30),
]
RUINS_FOLDER = 'hetualagucheng_country'

REGION_COLOR = {
    'NE Liaoning':      '#E74C3C',
    'SE Liaoning':      '#3498DB',
    'Central Liaoning': '#2ECC71',
    'W. Liaoning':      '#9B59B6',
}

FEATURES = ['Roof', 'Chimney', 'Window']
# labels.txt order: 0=chimney, 1=roof, 2=window
CLASS_TO_FEATURE = {0: 'Chimney', 1: 'Roof', 2: 'Window'}

CONF_THRESH = 0.5

# FRCN F1 fallback (from manchu_sensitivity.py) — used only when per-detector
# F1 JSON not yet available (e.g., detector still training).
# Whenever analysis_output/{Detector}_MASI/per_class_f1.json exists, that file's
# F1 vector takes precedence for that detector's S3/S4 sensitivity probes.
F1_FRCN_FALLBACK = {'Roof': 0.8790, 'Chimney': 0.9348, 'Window': 0.8942}


def load_detector_f1(detector):
    """Return per-class F1 dict for a detector, falling back to FRCN F1 if
    per_class_f1.json has not been generated yet (e.g., detector still training).
    """
    f1_path = ROOT / 'analysis_output' / DETECTOR_FOLDERS[detector] / 'per_class_f1.json'
    if not f1_path.exists():
        print(f'  [F1] per_class_f1.json missing for {detector}; '
              f'falling back to FRCN F1 reference')
        return dict(F1_FRCN_FALLBACK), False
    raw = json.loads(f1_path.read_text(encoding='utf-8'))
    pc = raw.get('per_class', {})
    f1 = {f: float(pc[f]['F1']) for f in FEATURES if f in pc}
    if len(f1) != len(FEATURES):
        print(f'  [F1] per_class_f1.json for {detector} incomplete; '
              f'falling back to FRCN F1 reference')
        return dict(F1_FRCN_FALLBACK), False
    print(f'  [F1] using {detector} own F1: '
          f'Roof={f1["Roof"]:.3f} Chim={f1["Chimney"]:.3f} Wind={f1["Window"]:.3f}')
    return f1, True


# ════════════════════════════════════════════════════════════════
# Stage 1 — aggregate counts per detector from bbox JSONs
# ════════════════════════════════════════════════════════════════
def aggregate_counts(detector):
    """Read all bbox JSONs for this detector, return per-village counts dict."""
    villages_data = []
    for folder, en_name, region, bldg in VILLAGES:
        json_path = BBOX_DIR / f'{detector}__{folder}.json'
        if not json_path.exists():
            print(f'  [warn] missing: {json_path.name}')
            continue
        data = json.loads(json_path.read_text(encoding='utf-8'))

        # data: {img_name: [(cid, score, x1, y1, x2, y2), ...]}
        n_images = 0
        counts = {f: 0 for f in FEATURES}
        # Need total image count (including images with 0 detections, which
        # are absent from the JSON). Approximate by counting unique JSON keys.
        # The dataset folder has all images; we recount image list externally.
        village_folder = ROOT / 'dataset' / 'manchu' / folder
        if village_folder.is_dir():
            n_images = sum(1 for p in village_folder.iterdir()
                           if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
        else:
            n_images = len(data)

        for img_name, dets in data.items():
            for cid, score, x1, y1, x2, y2 in dets:
                if score >= CONF_THRESH and cid in CLASS_TO_FEATURE:
                    counts[CLASS_TO_FEATURE[cid]] += 1

        villages_data.append({
            'folder':     folder,
            'village_en': en_name,
            'region':     region,
            'n_buildings': bldg,
            'n_images':   n_images,
            'Roof':       counts['Roof'],
            'Chimney':    counts['Chimney'],
            'Window':     counts['Window'],
        })

    # Hetu Ala Ruins (paired comparison)
    ruins_json = BBOX_DIR / f'{detector}__{RUINS_FOLDER}.json'
    ruins_record = None
    if ruins_json.exists():
        data = json.loads(ruins_json.read_text(encoding='utf-8'))
        ruins_folder = ROOT / 'dataset' / 'manchu' / RUINS_FOLDER
        n_imgs = sum(1 for p in ruins_folder.iterdir()
                     if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}) \
                 if ruins_folder.is_dir() else len(data)
        counts = {f: 0 for f in FEATURES}
        for img_name, dets in data.items():
            for cid, score, x1, y1, x2, y2 in dets:
                if score >= CONF_THRESH and cid in CLASS_TO_FEATURE:
                    counts[CLASS_TO_FEATURE[cid]] += 1
        ruins_record = {
            'folder':   RUINS_FOLDER,
            'name':     'Hetu Ala Ruins',
            'n_images': n_imgs,
            'Roof':     counts['Roof'],
            'Chimney':  counts['Chimney'],
            'Window':   counts['Window'],
        }

    return {
        'detector':    detector,
        'detector_name': DETECTOR_NAMES[detector],
        'conf_thresh': CONF_THRESH,
        'villages':    villages_data,
        'ruins':       ruins_record,
    }


# ════════════════════════════════════════════════════════════════
# Stage 2 — EWM weights + Min-Max normalization
# ════════════════════════════════════════════════════════════════
def per_bldg_rates(villages_data):
    rates = {f: np.array([v[f] / v['n_buildings'] for v in villages_data])
             for f in FEATURES}
    return rates


def min_max(arr):
    mn, mx = arr.min(), arr.max()
    if mx > mn:
        return (arr - mn) / (mx - mn)
    return np.zeros_like(arr, dtype=float)


def entropy_weights(rates, eps=1e-6):
    """Shannon-entropy-based objective weights over the 13 villages."""
    n = len(next(iter(rates.values())))
    k = 1.0 / np.log(n)
    info = {}
    for f in FEATURES:
        x = min_max(rates[f]) + eps
        p = x / x.sum()
        e = -k * np.sum(p * np.log(p))
        info[f] = 1 - e
    total = sum(info.values())
    return {f: info[f] / total for f in FEATURES}


# ════════════════════════════════════════════════════════════════
# Stage 3 — 6 weight schemes (S1=EWM, S2..S6=perturbations)
# ════════════════════════════════════════════════════════════════
def build_schemes(ewm_weights, f1_dict, f1_is_own):
    """
    Build 6 weight schemes for sensitivity testing.
    S3 and S4 are derived from `f1_dict` — ideally the detector's own per-class F1
    (when f1_is_own=True), otherwise FRCN F1 used as a common fallback reference.
    """
    total_f1 = sum(f1_dict.values())
    s3 = {f: f1_dict[f] / total_f1 for f in FEATURES}
    inv = {f: 1 / f1_dict[f] for f in FEATURES}
    s4 = {f: inv[f] / sum(inv.values()) for f in FEATURES}

    s3_name = 'S3 F1-Proportional (own)' if f1_is_own else 'S3 F1-Prop (FRCN ref)'
    s4_name = 'S4 F1-Inverse (own)'      if f1_is_own else 'S4 F1-Inv (FRCN ref)'

    return {
        'S1 EWM (objective)':        ewm_weights,
        'S2 Equal (1/3,1/3,1/3)':    {'Roof': 1/3,  'Chimney': 1/3,  'Window': 1/3},
        s3_name:                     s3,
        s4_name:                     s4,
        'S5 Chimney-Dominant (0.60)': {'Roof': 0.15, 'Chimney': 0.60, 'Window': 0.25},
        'S6 Chimney-Reduced (0.35)':  {'Roof': 0.25, 'Chimney': 0.35, 'Window': 0.40},
    }


def masi_scores(rates, weights):
    norm = {f: min_max(rates[f]) for f in FEATURES}
    return 100 * sum(weights[f] * norm[f] for f in FEATURES)


def all_scheme_scores(rates, schemes):
    scores = {}
    ranks  = {}
    for name, w in schemes.items():
        s = masi_scores(rates, w)
        scores[name] = s
        ranks[name]  = pd.Series(s).rank(ascending=False, method='min').astype(int).values
    return scores, ranks


# ════════════════════════════════════════════════════════════════
# Stage 4 — per-detector analysis + figures
# ════════════════════════════════════════════════════════════════
def analyse_detector(detector):
    out_dir = ROOT / 'analysis_output' / DETECTOR_FOLDERS[detector]
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'\n{"="*78}')
    print(f'  {DETECTOR_NAMES[detector]}  ->  {out_dir.relative_to(ROOT)}')
    print(f'{"="*78}')

    counts_dict = aggregate_counts(detector)
    (out_dir / f'village_counts_{detector}.json').write_text(
        json.dumps(counts_dict, indent=2, ensure_ascii=False), encoding='utf-8')

    villages = counts_dict['villages']
    village_names = [v['village_en'] for v in villages]
    regions = [v['region'] for v in villages]

    rates = per_bldg_rates(villages)
    ewm = entropy_weights(rates)
    f1_dict, f1_is_own = load_detector_f1(detector)
    schemes = build_schemes(ewm, f1_dict, f1_is_own)
    scores, ranks = all_scheme_scores(rates, schemes)
    scheme_keys = list(schemes.keys())

    # Save EWM weights
    pd.DataFrame({
        'feature': FEATURES,
        'EWM_weight': [ewm[f] for f in FEATURES],
    }).to_csv(out_dir / 'ewm_weights.csv', index=False, encoding='utf-8-sig')

    # Save scheme table
    rows = []
    for j, v in enumerate(village_names):
        row = {'Village': v, 'Region': regions[j],
               'n_buildings': villages[j]['n_buildings'],
               'Roof_count':    villages[j]['Roof'],
               'Chimney_count': villages[j]['Chimney'],
               'Window_count':  villages[j]['Window']}
        for k in scheme_keys:
            row[f'{k} MASI'] = round(float(scores[k][j]), 2)
            row[f'{k} Rank'] = int(ranks[k][j])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / 'masi_table.csv',
                              index=False, encoding='utf-8-sig')

    # 6x6 Kendall tau
    N = len(scheme_keys)
    tau_mat = np.zeros((N, N))
    for i, a in enumerate(scheme_keys):
        for j, b in enumerate(scheme_keys):
            tau_mat[i, j], _ = kendalltau(ranks[a], ranks[b])
    upper = tau_mat[np.triu_indices(N, k=1)]

    # ── Fig 1: S1 ranking ──
    s1 = scheme_keys[0]
    order = np.argsort(-scores[s1])
    fig, ax = plt.subplots(figsize=(12, 5.5))
    cols = [REGION_COLOR[regions[j]] for j in order]
    ax.bar(range(13), scores[s1][order], color=cols,
           edgecolor='white', linewidth=0.7)
    ax.set_xticks(range(13))
    ax.set_xticklabels([village_names[j] for j in order],
                       rotation=30, ha='right')
    ax.set_ylabel('MASI (S1 EWM weight)', fontsize=11, fontweight='bold')
    ax.set_title(
        f'{DETECTOR_NAMES[detector]}: village MASI ranking under EWM '
        f'({ewm["Roof"]:.3f}, {ewm["Chimney"]:.3f}, {ewm["Window"]:.3f})',
        fontsize=12, fontweight='bold')
    ax.axhline(scores[s1].mean(), color='gray', linestyle='--', alpha=0.6,
               label=f'Mean = {scores[s1].mean():.1f}')
    for i, j in enumerate(order):
        ax.text(i, scores[s1][j] + 1.5, f'{scores[s1][j]:.1f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    region_legend = [Patch(facecolor=REGION_COLOR[r], label=r)
                     for r in REGION_COLOR]
    ax.legend(handles=region_legend, loc='upper right', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_dir / 'Fig1_S1_ranking.png', dpi=200, bbox_inches='tight')
    plt.close()

    # ── Fig 2: 6x6 Kendall tau ──
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(tau_mat, cmap='RdYlGn', vmin=0.4, vmax=1.0)
    short = [k.split(' ')[0] for k in scheme_keys]
    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.set_xticklabels(short, rotation=45, ha='right')
    ax.set_yticklabels(short)
    for i in range(N):
        for j in range(N):
            c = 'white' if tau_mat[i, j] < 0.75 else 'black'
            ax.text(j, i, f'{tau_mat[i, j]:.2f}', ha='center', va='center',
                    fontsize=10, color=c, fontweight='bold')
    ax.set_title(
        f'{DETECTOR_NAMES[detector]} weight robustness\n'
        f'tau_min={upper.min():.3f}, tau_mean={upper.mean():.3f}',
        fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.78, label='Kendall tau')
    plt.tight_layout()
    plt.savefig(out_dir / 'Fig2_kendall_tau.png', dpi=200, bbox_inches='tight')
    plt.close()

    # ── Fig 3: Hetu Ala z-score under S1 ──
    s1_scores = scores[s1]
    mu, sd = s1_scores.mean(), s1_scores.std(ddof=1)
    hetu_idx = village_names.index('Hetu Ala')
    z = (s1_scores[hetu_idx] - mu) / sd if sd > 0 else 0
    fig, ax = plt.subplots(figsize=(11, 5))
    sort_idx = np.argsort(-s1_scores)
    cols = ['#C0392B' if i == hetu_idx else '#95A5A6' for i in sort_idx]
    ax.bar(range(13), s1_scores[sort_idx], color=cols, edgecolor='white')
    ax.set_xticks(range(13))
    ax.set_xticklabels([village_names[i] for i in sort_idx],
                       rotation=30, ha='right', fontsize=9)
    ax.axhline(mu, color='black', lw=1.4, label=f'mean = {mu:.2f}')
    ax.axhline(mu - sd, color='gray', lw=0.8, linestyle='--', alpha=0.6,
               label=f'-1 sigma = {mu - sd:.2f}')
    ax.axhline(mu - 2*sd, color='gray', lw=0.8, linestyle='--', alpha=0.6,
               label=f'-2 sigma = {mu - 2*sd:.2f}')
    ax.set_ylabel('MASI (S1 EWM)', fontsize=11)
    ax.set_title(
        f'{DETECTOR_NAMES[detector]} — Hetu Ala village anomaly check '
        f'(Z = {z:+.2f})',
        fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_dir / 'Fig3_HetuAla_zscore.png', dpi=200, bbox_inches='tight')
    plt.close()

    # ── Text summary ──
    rep = []
    rep.append('=' * 78)
    rep.append(f'  {DETECTOR_NAMES[detector]} — MASI analysis (EWM as S1)')
    rep.append('=' * 78)
    rep.append('')
    rep.append('-- EWM weights --')
    for f in FEATURES:
        rep.append(f'   {f:<10}: {ewm[f]:.4f}')
    rep.append('')
    rep.append('-- S1 (EWM) ranking --')
    rep.append(f"{'Rank':>4}  {'Village':<18} {'Region':<18} {'MASI':>7}")
    rep.append('-' * 58)
    for i, j in enumerate(order, 1):
        rep.append(f"{i:>4}  {village_names[j]:<18} {regions[j]:<18} "
                   f"{scores[s1][j]:>7.2f}")
    rep.append('')
    rep.append(f'-- Weight sensitivity (6 schemes, Kendall tau upper triangle) --')
    rep.append(f'   tau_min  = {upper.min():.3f}')
    rep.append(f'   tau_mean = {upper.mean():.3f}')
    rep.append(f'   tau_max  = {upper.max():.3f}')
    rep.append('')
    rep.append(f'-- Hetu Ala village z-score (vs 13-village mean+sd) --')
    rep.append(f'   MASI = {s1_scores[hetu_idx]:.2f},  mean = {mu:.2f},  sd = {sd:.2f}')
    rep.append(f'   Z    = {z:+.2f}')
    rep.append('')

    # Hetu Ala chimney spillover (paired ruins vs village)
    if counts_dict['ruins'] is not None:
        ruins = counts_dict['ruins']
        ruins_chim_rate = ruins['Chimney'] / ruins['n_images'] * 100
        vill_chim_rate  = villages[hetu_idx]['Chimney'] / villages[hetu_idx]['n_images'] * 100
        ratio = ruins_chim_rate / vill_chim_rate if vill_chim_rate > 0 else float('inf')
        rep.append('-- Hetu Ala Heritage Boundary Spillover (chimney rate) --')
        rep.append(f"   Ruins   chimney rate: {ruins['Chimney']}/{ruins['n_images']} = {ruins_chim_rate:.1f}%")
        rep.append(f"   Village chimney rate: {villages[hetu_idx]['Chimney']}/{villages[hetu_idx]['n_images']} = {vill_chim_rate:.1f}%")
        rep.append(f'   Spillover ratio: {ratio:.2f}x')

    (out_dir / 'summary_report.txt').write_text('\n'.join(rep), encoding='utf-8')
    print('\n'.join(rep))

    return {
        'detector':       detector,
        'villages':       village_names,
        'regions':        regions,
        'ewm':            ewm,
        'schemes':        schemes,
        'scores':         scores,
        'ranks':          ranks,
        'tau_mat':        tau_mat,
        'tau_upper':      upper,
        's1_scores':      s1_scores,
        'hetu_idx':       hetu_idx,
        'z':              z,
        'ruins':          counts_dict['ruins'],
        'villages_data':  villages,
    }


# ════════════════════════════════════════════════════════════════
# Stage 5 — cross-detector comparison
# ════════════════════════════════════════════════════════════════
def cross_detector_comparison(per_det):
    comp_dir = ROOT / 'analysis_output' / 'three_detector_comparison'
    comp_dir.mkdir(parents=True, exist_ok=True)

    print(f'\n{"="*78}')
    print(f'  Cross-detector comparison  ->  {comp_dir.relative_to(ROOT)}')
    print(f'{"="*78}')

    # ── EWM weights side-by-side ──
    rows = []
    for f in FEATURES:
        row = {'feature': f}
        for d in DETECTORS:
            row[f'EWM_{d}'] = round(per_det[d]['ewm'][f], 4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(comp_dir / 'all_ewm_weights.csv',
                              index=False, encoding='utf-8-sig')

    # ── Pairwise rank consistency under each scheme ──
    pair_rows = []
    scheme_keys = list(per_det['frcn']['schemes'].keys())
    for sk in scheme_keys:
        for i, di in enumerate(DETECTORS):
            for j, dj in enumerate(DETECTORS):
                if j <= i:
                    continue
                rho, p_rho = spearmanr(per_det[di]['ranks'][sk],
                                       per_det[dj]['ranks'][sk])
                tau, p_tau = kendalltau(per_det[di]['ranks'][sk],
                                        per_det[dj]['ranks'][sk])
                pair_rows.append({
                    'scheme': sk,
                    'pair':   f'{DETECTOR_NAMES[di]} vs {DETECTOR_NAMES[dj]}',
                    'spearman_rho': round(rho, 3),
                    'spearman_p':   round(p_rho, 4),
                    'kendall_tau':  round(tau, 3),
                    'kendall_p':    round(p_tau, 4),
                })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(comp_dir / 'pairwise_consistency.csv',
                   index=False, encoding='utf-8-sig')

    # ── Top-N overlap ──
    overlap_rows = []
    for top_n in (3, 5):
        sets = []
        for d in DETECTORS:
            s1 = list(per_det[d]['schemes'].keys())[0]
            ranks = per_det[d]['ranks'][s1]
            top = [per_det[d]['villages'][k] for k in
                   sorted(range(len(ranks)), key=lambda k: ranks[k])[:top_n]]
            sets.append(set(top))
        intersect = set.intersection(*sets)
        union     = set.union(*sets)
        overlap_rows.append({
            'top_n':       top_n,
            'FRCN':        ', '.join(sorted(sets[0])),
            'PP-YOLOE+':   ', '.join(sorted(sets[1])),
            'RT-DETR':     ', '.join(sorted(sets[2])),
            'intersection_count': len(intersect),
            'intersection': ', '.join(sorted(intersect)),
            'union_count':  len(union),
        })
    pd.DataFrame(overlap_rows).to_csv(
        comp_dir / 'top_villages_overlap.csv', index=False, encoding='utf-8-sig')

    # ── Hetu Ala chimney spillover ratio per detector ──
    sp_rows = []
    for d in DETECTORS:
        r = per_det[d]['ruins']
        hidx = per_det[d]['hetu_idx']
        vd = per_det[d]['villages_data'][hidx]
        if r is None:
            continue
        ruins_rate = r['Chimney'] / r['n_images'] * 100
        vill_rate  = vd['Chimney'] / vd['n_images'] * 100
        ratio = ruins_rate / vill_rate if vill_rate > 0 else float('inf')
        sp_rows.append({
            'detector':         DETECTOR_NAMES[d],
            'ruins_chimney':    r['Chimney'],
            'ruins_n_imgs':     r['n_images'],
            'ruins_rate_pct':   round(ruins_rate, 2),
            'village_chimney':  vd['Chimney'],
            'village_n_imgs':   vd['n_images'],
            'village_rate_pct': round(vill_rate, 2),
            'spillover_ratio':  round(ratio, 2),
        })
    pd.DataFrame(sp_rows).to_csv(
        comp_dir / 'hetu_ala_chimney_spillover.csv',
        index=False, encoding='utf-8-sig')

    # ── Fig: EWM weights side-by-side ──
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(FEATURES))
    w = 0.25
    for i, d in enumerate(DETECTORS):
        vals = [per_det[d]['ewm'][f] for f in FEATURES]
        offset = (i - 1) * w
        bars = ax.bar(x + offset, vals, w, label=DETECTOR_NAMES[d],
                      color=DETECTOR_COLORS[d], edgecolor='white')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
                    f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(FEATURES, fontsize=11)
    ax.set_ylabel('EWM weight', fontsize=11, fontweight='bold')
    ax.set_ylim(0, max(max(per_det[d]['ewm'].values()) for d in DETECTORS) * 1.15)
    ax.set_title('Entropy Weight Method — three-detector comparison',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(comp_dir / 'Fig_3way_weights.png', dpi=200, bbox_inches='tight')
    plt.close()

    # ── Fig: side-by-side MASI ranking under S1 (EWM) ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    villages_ref = per_det['frcn']['villages']
    regions_ref  = per_det['frcn']['regions']
    s1_label = list(per_det['frcn']['schemes'].keys())[0]
    for ax, d in zip(axes, DETECTORS):
        s = per_det[d]['s1_scores']
        order = np.argsort(-s)
        cols = [REGION_COLOR[regions_ref[j]] for j in order]
        ax.bar(range(13), s[order], color=cols, edgecolor='white')
        ax.set_xticks(range(13))
        ax.set_xticklabels([villages_ref[j] for j in order],
                          rotation=35, ha='right', fontsize=8.5)
        ax.set_ylabel('MASI (S1 EWM)', fontsize=10)
        ax.set_title(DETECTOR_NAMES[d], fontsize=12, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle(
        'MASI ranking under EWM weights — three-detector side-by-side',
        fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(comp_dir / 'Fig_3way_ranking.png', dpi=200, bbox_inches='tight')
    plt.close()

    # ── Fig: 3x3 Spearman rho heatmap (under S1) ──
    rho_mat = np.eye(3)
    for i, di in enumerate(DETECTORS):
        for j, dj in enumerate(DETECTORS):
            if i == j:
                continue
            rho_mat[i, j], _ = spearmanr(per_det[di]['ranks'][s1_label],
                                         per_det[dj]['ranks'][s1_label])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(rho_mat, cmap='RdYlGn', vmin=0.4, vmax=1.0)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels([DETECTOR_NAMES[d] for d in DETECTORS],
                       rotation=20, ha='right')
    ax.set_yticklabels([DETECTOR_NAMES[d] for d in DETECTORS])
    for i in range(3):
        for j in range(3):
            c = 'white' if rho_mat[i, j] < 0.75 else 'black'
            ax.text(j, i, f'{rho_mat[i, j]:.3f}', ha='center', va='center',
                    fontsize=12, color=c, fontweight='bold')
    ax.set_title('Cross-detector Spearman rho (S1 EWM ranking)',
                 fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8, label='Spearman rho')
    plt.tight_layout()
    plt.savefig(comp_dir / 'Fig_3way_consistency_heatmap.png',
                dpi=200, bbox_inches='tight')
    plt.close()

    # ── Summary text ──
    rep = []
    rep.append('=' * 78)
    rep.append('  Three-detector MASI cross-comparison')
    rep.append('=' * 78)
    rep.append('')
    rep.append('-- EWM weights --')
    rep.append(f"{'Feature':<10}  {'FRCN':>9}  {'PP-YOLOE+':>10}  {'RT-DETR':>9}")
    for f in FEATURES:
        rep.append(f"{f:<10}  "
                   f"{per_det['frcn']['ewm'][f]:>9.4f}  "
                   f"{per_det['ppyoloe']['ewm'][f]:>10.4f}  "
                   f"{per_det['rtdetr']['ewm'][f]:>9.4f}")
    rep.append('')
    rep.append('-- Cross-detector ranking consistency (S1 EWM) --')
    rep.append(f"{'Pair':<30}  {'rho':>7}  {'tau':>7}")
    for i, di in enumerate(DETECTORS):
        for j, dj in enumerate(DETECTORS):
            if j <= i:
                continue
            rho, _ = spearmanr(per_det[di]['ranks'][s1_label],
                               per_det[dj]['ranks'][s1_label])
            tau, _ = kendalltau(per_det[di]['ranks'][s1_label],
                                per_det[dj]['ranks'][s1_label])
            rep.append(f"  {DETECTOR_NAMES[di]:<13} vs {DETECTOR_NAMES[dj]:<13}  "
                       f"{rho:>7.3f}  {tau:>7.3f}")
    rep.append('')
    rep.append('-- Per-detector weight robustness (6-scheme Kendall tau min/mean/max) --')
    for d in DETECTORS:
        u = per_det[d]['tau_upper']
        rep.append(f"   {DETECTOR_NAMES[d]:<15}: "
                   f"min={u.min():.3f}  mean={u.mean():.3f}  max={u.max():.3f}")
    rep.append('')
    rep.append('-- Top villages under S1 (EWM) --')
    for top_n in (3, 5):
        rep.append(f'  Top-{top_n}:')
        sets = []
        for d in DETECTORS:
            ranks = per_det[d]['ranks'][s1_label]
            top = [per_det[d]['villages'][k] for k in
                   sorted(range(len(ranks)), key=lambda k: ranks[k])[:top_n]]
            sets.append(set(top))
            rep.append(f'     {DETECTOR_NAMES[d]:<15}: {", ".join(top)}')
        inter = set.intersection(*sets)
        rep.append(f'     {"Intersection":<15}: {", ".join(sorted(inter))}')
        rep.append('')
    rep.append('-- Hetu Ala Heritage Boundary Spillover (chimney rate) --')
    for d in DETECTORS:
        r = per_det[d]['ruins']
        hidx = per_det[d]['hetu_idx']
        vd = per_det[d]['villages_data'][hidx]
        if r is None:
            continue
        ruins_rate = r['Chimney'] / r['n_images'] * 100
        vill_rate  = vd['Chimney'] / vd['n_images'] * 100
        ratio = ruins_rate / vill_rate if vill_rate > 0 else float('inf')
        rep.append(f"   {DETECTOR_NAMES[d]:<15}: "
                   f"Ruins {ruins_rate:.1f}%  Village {vill_rate:.1f}%  "
                   f"-> {ratio:.2f}x")
    rep.append('')

    (comp_dir / 'summary_report.txt').write_text('\n'.join(rep), encoding='utf-8')
    print('\n'.join(rep))


# ════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════
def main():
    # Sanity: are bbox JSONs in place?
    for d in DETECTORS:
        n = len(list(BBOX_DIR.glob(f'{d}__*.json')))
        if n < 14:
            print(f'[error] {d}: only {n}/14 bbox JSONs found in {BBOX_DIR}')
            print('        Run manchu_per_village_visual.py Phase 1 first.')
            sys.exit(1)

    per_det = {}
    for d in DETECTORS:
        per_det[d] = analyse_detector(d)

    cross_detector_comparison(per_det)

    print('\n=== ALL DONE ===')


if __name__ == '__main__':
    main()
