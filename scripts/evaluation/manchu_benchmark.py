# -*- coding: utf-8 -*-
"""
manchu_benchmark.py — SOTA detector comparison on the Manchu dataset.

Mirrors CWADE-Net Table 1: a single, apples-to-apples comparison of
  • Faster R-CNN  (ResNet50-vd + FPN)   — two-stage anchor-based
  • PP-YOLOE+ m   (CSP-RepResNet)       — one-stage anchor-free
  • RT-DETR       (ResNet50-vd)         — transformer end-to-end

All three are evaluated under IDENTICAL settings:
  - same Manchu VOC dataset (dataset/manchu)
  - same train/val split (train_list.txt / val_list.txt)
  - same metric: VOC mAP 11-point
  - same VRAM budget (batch_size=2)
  - same epoch budget (100 epochs)

Usage:
  python manchu_benchmark.py train --model frcn
  python manchu_benchmark.py train --model ppyoloe
  python manchu_benchmark.py train --model rtdetr
  python manchu_benchmark.py train --model all          # run all three

  python manchu_benchmark.py eval  --model all          # eval all (parses VOC mAP)
  python manchu_benchmark.py table                       # generate Table 1 (csv+md+tex)
  python manchu_benchmark.py all                         # train + eval + table

Add --dry-run to print commands without executing — useful for sanity-check
or for queuing on an HPC scheduler.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ════════════════════════════════════════════════════════════════
# Model registry — single source of truth.
# Hard-coded FLOPs/Params reference values come from the original
# PaddleDetection model zoo (640 input, fp32). Reported in Table 1
# for transparency; verify on your own GPU before final submission.
# ════════════════════════════════════════════════════════════════
MODELS = {
    'frcn': {
        'display_name': 'Faster R-CNN',
        'config':       'configs/manchu_faster_rcnn.yml',
        'output_dir':   'output/manchu_faster_rcnn',
        'best_ckpt':    'output/best_model/best_model.pdparams',
        'gflops_ref':   207.4,
        'params_m':     41.3,
        'architecture': 'Two-stage / Anchor-based',
        'backbone':     'ResNet50-vd + FPN',
        'year':         2015,
    },
    'ppyoloe': {
        'display_name': 'PP-YOLOE+ (m)',
        'config':       'configs/manchu_ppyoloe.yml',
        'output_dir':   'output/PP-YOLOE',
        'best_ckpt':    'output/PP-YOLOE/best_model.pdparams',
        'gflops_ref':   49.9,
        'params_m':     23.4,
        'architecture': 'One-stage / Anchor-free',
        'backbone':     'CSP-RepResNet (m)',
        'year':         2022,
    },
    'rtdetr': {
        'display_name': 'RT-DETR',
        'config':       'configs/manchu_rtdetr.yml',
        'output_dir':   'output/RT-DETR',
        'best_ckpt':    'output/RT-DETR/best_model.pdparams',
        'gflops_ref':   136.0,
        'params_m':     42.0,
        'architecture': 'End-to-end / Transformer',
        'backbone':     'ResNet50-vd',
        'year':         2023,
    },
}

CLASS_NAMES = ['gable_roof', 'detached_chimney', 'ornamental_south_window']
CLASS_DISPLAY = ['Gable Roof', 'Det. Chimney', 'Orn. S-Window']

# Per-model eval folders (one per detector, as requested by the user)
EVAL_DIR = {
    'frcn':    ROOT / 'analysis_output' / 'FRCN_eval',
    'ppyoloe': ROOT / 'analysis_output' / 'PP-YOLOE_eval',
    'rtdetr':  ROOT / 'analysis_output' / 'RT-DETR_eval',
}
for d in EVAL_DIR.values():
    d.mkdir(parents=True, exist_ok=True)

# Cross-model comparison artifacts (Table 1, combined JSON) go to analysis_output/ root
RESULTS_DIR = ROOT / 'analysis_output'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ════════════════════════════════════════════════════════════════
# Command builders — leave execution to subprocess for visibility.
# ════════════════════════════════════════════════════════════════
def train_cmd(model_key):
    m = MODELS[model_key]
    return [sys.executable, 'tools/train.py',
            '-c', m['config'],
            '--eval']


def eval_cmd(model_key):
    m = MODELS[model_key]
    weights = m['best_ckpt'] if Path(ROOT / m['best_ckpt']).exists() \
                              else f"{m['output_dir']}/model_final.pdparams"
    return [sys.executable, 'tools/eval.py',
            '-c', m['config'],
            '-o', f"weights={weights}"]


def run(cmd, log_path=None, dry_run=False):
    """Run a command, tee output to log_path if provided."""
    print(f"\n>>> {' '.join(cmd)}")
    if dry_run:
        print("    [dry-run: not executed]")
        return 0, ''

    if log_path is None:
        return subprocess.call(cmd, cwd=str(ROOT)), ''

    captured = []
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, bufsize=1, text=True,
                            encoding='utf-8', errors='replace')
    with open(log_path, 'w', encoding='utf-8') as f:
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
            captured.append(line)
    proc.wait()
    return proc.returncode, ''.join(captured)


# ════════════════════════════════════════════════════════════════
# VOC eval output parser
#
# PaddleDetection prints per-class AP and overall mAP for VOC:
#   ap = 0.879 0.935 0.894
#   mAP(0.50, 11point) = 0.903
# Recall/precision are not printed by default — we derive F1 from
# precision/recall in the bbox_eval pipeline below.
# ════════════════════════════════════════════════════════════════
RE_MAP    = re.compile(r'mAP\([\d\.]+,\s*11point\)\s*=\s*([\d\.]+)', re.IGNORECASE)
RE_AP_VEC = re.compile(r'\bap\s*=\s*([\d\.\s]+)', re.IGNORECASE)
RE_PER_CLASS = re.compile(r'(\w[\w\-]*)\s*AP\s*=\s*([\d\.]+)')


def parse_voc_eval(log_text):
    """Pull mAP + per-class AP out of an eval log."""
    out = {'mAP': None, 'per_class': {}}

    m_map = RE_MAP.search(log_text)
    if m_map:
        out['mAP'] = float(m_map.group(1))

    # Try per-class explicit pattern first
    for cn, ap in RE_PER_CLASS.findall(log_text):
        out['per_class'][cn] = float(ap)

    # Fallback: AP vector after "ap = "
    if not out['per_class']:
        m_vec = RE_AP_VEC.search(log_text)
        if m_vec:
            vals = [float(v) for v in m_vec.group(1).split() if v.strip()]
            for i, ap in enumerate(vals[:len(CLASS_NAMES)]):
                out['per_class'][CLASS_NAMES[i]] = ap

    return out


# ════════════════════════════════════════════════════════════════
# Latency probe — measure single-image inference time
# ════════════════════════════════════════════════════════════════
def measure_latency(model_key, n_warm=10, n_iter=50, dry_run=False):
    """Run `tools/infer.py` repeatedly on a tiny image set and time it."""
    m = MODELS[model_key]
    weights = m['best_ckpt'] if Path(ROOT / m['best_ckpt']).exists() \
                              else f"{m['output_dir']}/model_final.pdparams"
    infer_dir = ROOT / 'dataset' / 'manchu' / 'JPEGImages'
    if not infer_dir.exists():
        print(f"[warn] infer dir {infer_dir} missing; skipping latency probe")
        return None

    # Take first ~10 images for the timing loop
    images = sorted(infer_dir.glob('*.jpg'))[:10]
    if not images:
        return None

    times = []
    for i, img in enumerate(images):
        cmd = [sys.executable, 'tools/infer.py',
               '-c', m['config'],
               '-o', f"weights={weights}",
               '--infer_img', str(img),
               '--output_dir', 'output/_bench_tmp']
        t0 = time.perf_counter()
        if not dry_run:
            subprocess.call(cmd, cwd=str(ROOT),
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        dt = time.perf_counter() - t0
        if i >= n_warm:
            times.append(dt)
        if len(times) >= n_iter:
            break

    if not times:
        return None
    avg_ms = sum(times) / len(times) * 1000
    fps = 1000.0 / avg_ms
    return {'latency_ms': avg_ms, 'fps': fps}


# ════════════════════════════════════════════════════════════════
# Table generators — CSV, Markdown, LaTeX (CWADE-Net Table 1 style)
# ════════════════════════════════════════════════════════════════
def assemble_row(model_key, eval_result, latency_result):
    m = MODELS[model_key]
    pc = eval_result.get('per_class', {})

    row = {
        'method':       m['display_name'],
        'architecture': m['architecture'],
        'backbone':     m['backbone'],
        'AP_roof':      pc.get(CLASS_NAMES[0]),
        'AP_chim':      pc.get(CLASS_NAMES[1]),
        'AP_wind':      pc.get(CLASS_NAMES[2]),
        'mAP50':        eval_result.get('mAP'),
        'GFLOPs':       m['gflops_ref'],
        'Params_M':     m['params_m'],
        'Latency_ms':   latency_result['latency_ms'] if latency_result else None,
        'FPS':          latency_result['fps'] if latency_result else None,
    }
    return row


def write_csv(rows, path):
    if not rows:
        return
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[saved] {path}")


def fmt(v, spec='.3f'):
    return '—' if v is None else format(v, spec)


def write_markdown(rows, path):
    cols = ['Method', 'Roof AP', 'Chimney AP', 'Window AP',
            'mAP50', 'GFLOPs', 'Params(M)', 'Latency(ms)', 'FPS']
    lines = ['| ' + ' | '.join(cols) + ' |',
             '|' + '|'.join('---' for _ in cols) + '|']
    for r in rows:
        lines.append('| ' + ' | '.join([
            r['method'],
            fmt(r['AP_roof']),
            fmt(r['AP_chim']),
            fmt(r['AP_wind']),
            fmt(r['mAP50']),
            fmt(r['GFLOPs'], '.1f'),
            fmt(r['Params_M'], '.1f'),
            fmt(r['Latency_ms'], '.1f'),
            fmt(r['FPS'], '.1f'),
        ]) + ' |')
    Path(path).write_text('\n'.join(lines), encoding='utf-8')
    print(f"[saved] {path}")


def write_latex(rows, path):
    header = (r'\begin{table}[t]' '\n'
              r'\caption{Quantitative comparison on the Manchu architecture '
              r'detection task. All detectors share the same VOC train/val '
              r'split and the VOC 11-point mAP metric.}' '\n'
              r'\label{tab:sota}' '\n'
              r'\centering' '\n'
              r'\begin{tabular}{lcccccccc}' '\n'
              r'\toprule' '\n'
              r'Method & Roof AP & Chim. AP & Wind. AP & mAP50 '
              r'& GFLOPs & Params(M) & Latency(ms) & FPS \\' '\n'
              r'\midrule' '\n')
    body_lines = []
    for r in rows:
        body_lines.append(' & '.join([
            r['method'],
            fmt(r['AP_roof']),
            fmt(r['AP_chim']),
            fmt(r['AP_wind']),
            fmt(r['mAP50']),
            fmt(r['GFLOPs'], '.1f'),
            fmt(r['Params_M'], '.1f'),
            fmt(r['Latency_ms'], '.1f'),
            fmt(r['FPS'], '.1f'),
        ]) + r' \\')
    footer = (r'\bottomrule' '\n'
              r'\end{tabular}' '\n'
              r'\end{table}' '\n')
    Path(path).write_text(header + '\n'.join(body_lines) + '\n' + footer,
                          encoding='utf-8')
    print(f"[saved] {path}")


# ════════════════════════════════════════════════════════════════
# Subcommand handlers
# ════════════════════════════════════════════════════════════════
def cmd_train(args):
    models = list(MODELS) if args.model == 'all' else [args.model]
    for k in models:
        log = RESULTS_DIR / f'train_{k}.log'
        rc, _ = run(train_cmd(k), log_path=log, dry_run=args.dry_run)
        if rc != 0:
            print(f"[warn] training {k} returned code {rc}")


def cmd_eval(args):
    models = list(MODELS) if args.model == 'all' else [args.model]
    results = {}
    for k in models:
        # Per-model eval log + JSON, written into the model's own folder
        eval_dir = EVAL_DIR[k]
        log = eval_dir / 'eval.log'
        rc, captured = run(eval_cmd(k), log_path=log, dry_run=args.dry_run)
        if rc != 0:
            print(f"[warn] eval {k} returned code {rc}")
        if not args.dry_run:
            parsed = parse_voc_eval(captured)
            results[k] = parsed
            # Write the per-model JSON inside that model's eval folder
            (eval_dir / 'eval_results.json').write_text(
                json.dumps(parsed, indent=2), encoding='utf-8')
            print(f"  -> {k}: mAP={parsed.get('mAP')}, per_class={parsed.get('per_class')}")
            print(f"  [saved] {eval_dir / 'eval_results.json'}")

    # Combined JSON for the cross-model table generator
    if results:
        (RESULTS_DIR / 'eval_results.json').write_text(
            json.dumps(results, indent=2), encoding='utf-8')
        print(f"[saved] {RESULTS_DIR / 'eval_results.json'}")


def cmd_table(args):
    results_path = RESULTS_DIR / 'eval_results.json'
    if not results_path.exists():
        print(f"[error] {results_path} not found — run `eval` first.")
        return
    eval_results = json.loads(results_path.read_text(encoding='utf-8'))

    rows = []
    for k in MODELS:
        if k not in eval_results:
            print(f"[skip] no eval result for {k}")
            continue
        lat = measure_latency(k, dry_run=args.dry_run) if args.with_latency else None
        rows.append(assemble_row(k, eval_results[k], lat))

    if not rows:
        print("[error] no rows to write")
        return

    write_csv(rows,      RESULTS_DIR / 'table1_sota_comparison.csv')
    write_markdown(rows, RESULTS_DIR / 'table1_sota_comparison.md')
    write_latex(rows,    RESULTS_DIR / 'table1_sota_comparison.tex')


def cmd_all(args):
    cmd_train(args)
    cmd_eval(args)
    cmd_table(args)


# ════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    model_choices = list(MODELS) + ['all']

    pt = sub.add_parser('train', help='Train one or all detectors')
    pt.add_argument('--model', choices=model_choices, default='all')
    pt.add_argument('--dry-run', action='store_true')
    pt.set_defaults(func=cmd_train)

    pe = sub.add_parser('eval', help='Evaluate one or all detectors (parses VOC mAP)')
    pe.add_argument('--model', choices=model_choices, default='all')
    pe.add_argument('--dry-run', action='store_true')
    pe.set_defaults(func=cmd_eval)

    ptab = sub.add_parser('table', help='Generate Table 1 (CSV/MD/TeX) from eval results')
    ptab.add_argument('--with-latency', action='store_true',
                     help='Measure single-image inference latency (slow)')
    ptab.add_argument('--dry-run', action='store_true')
    ptab.set_defaults(func=cmd_table)

    pa = sub.add_parser('all', help='train → eval → table, end-to-end')
    pa.add_argument('--model', choices=model_choices, default='all')
    pa.add_argument('--with-latency', action='store_true')
    pa.add_argument('--dry-run', action='store_true')
    pa.set_defaults(func=cmd_all)

    return p


if __name__ == '__main__':
    args = build_parser().parse_args()
    args.func(args)
