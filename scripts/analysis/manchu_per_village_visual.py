# -*- coding: utf-8 -*-
"""
manchu_per_village_visual.py

Run FRCN + PP-YOLOE+ + RT-DETR on every village folder, then write four-panel
composites (Original | FRCN | PP-YOLOE+ | RT-DETR) for manual tallying.

Detection boxes are drawn here (not by tools/infer.py) so the confidence
score is rendered at a readable size (28pt bold) on every box.

Output layout:
    analysis_output/RT-DETR_MASI/per_village_vis/
    ├── 01_Laocheng/
    │   ├── 11_01.png   (4-panel side-by-side with big conf labels)
    │   ├── ...
    ├── 02_HetuAla/
    ├── ...
    └── 14_HetuAlaRuins/

Phase 1: Load each detector ONCE, batch inference across all villages,
         save per-(detector,village) bbox JSON. ~3 model loads total.
Phase 2: Per image, draw 4-panel composite from the JSON. PIL only.
"""

import os
import sys
import io
import json
import warnings
import logging
import gc
from pathlib import Path
from collections import defaultdict

if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['FLAGS_cudnn_skip_version_check'] = '1'
warnings.filterwarnings('ignore')
logging.getLogger('paddle').setLevel(logging.ERROR)

import paddle
from ppdet.core.workspace import load_config, create
from ppdet.engine import Trainer
from PIL import Image, ImageDraw, ImageFont

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw): return x

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset' / 'manchu'
# Per-village composites land directly under analysis_output/<folder_name>/
OUT_ROOT = ROOT / 'analysis_output'
BBOX_DIR = ROOT / 'analysis_output' / 'RT-DETR_MASI' / '_bboxes'
OUT_ROOT.mkdir(parents=True, exist_ok=True)
BBOX_DIR.mkdir(parents=True, exist_ok=True)

CONF_THRESH = 0.5

# Auto-discover village folders (those ending with _country)
VILLAGES = sorted([f.name for f in DATASET.iterdir()
                   if f.is_dir() and f.name.endswith('_country')])

DETECTORS = [
    ('frcn',    'Faster R-CNN', 'configs/manchu_faster_rcnn.yml',
                                'output/best_model/model.pdparams'),
    ('ppyoloe', 'PP-YOLOE+',    'configs/manchu_ppyoloe.yml',
                                'output/PP-YOLOE/best_model.pdparams'),
    ('rtdetr',  'RT-DETR',      'configs/manchu_rtdetr.yml',
                                'output/RT-DETR/best_model.pdparams'),
]

# class id -> (short label, RGB color, full Chinese name)
# Order MUST match dataset/manchu/labels.txt:
#   0: detached chimney
#   1: gable roof
#   2: ornamental south-facing window
CLASS_INFO = {
    0: ('Chimney', (250, 200, 0),   '分离式烟囱'),     # yellow — Det. Chimney
    1: ('Roof',    (220, 50, 50),   '硬山顶'),         # red    — Gable Roof
    2: ('Window',  (50, 180, 80),   '装饰性南窗'),     # green  — Orn. S-Window
}

# Font handling
def _get_font(size, bold=True):
    candidates = [
        'C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf',
        'C:/Windows/Fonts/segoeuib.ttf' if bold else 'C:/Windows/Fonts/segoeui.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ════════════════════════════════════════════════════════════════
# Phase 1 — run inference, dump bboxes per (detector, village)
# ════════════════════════════════════════════════════════════════
def build_trainer(config_path, weights_path):
    cfg = load_config(config_path)
    cfg.weights = weights_path
    trainer = Trainer(cfg, mode='test')
    trainer.load_weights(weights_path)
    def fallback_getattr(instance, name):
        if 'epoch' in name or 'scheduler' in name:
            return 0
        raise AttributeError(f"'{type(instance).__name__}' has no attribute '{name}'")
    trainer.dataset.__class__.__getattr__ = fallback_getattr
    return trainer


def infer_folder(trainer, folder, conf_thresh=CONF_THRESH):
    """Return {filename: [(class_id, score, x1, y1, x2, y2), ...]}"""
    img_paths = sorted([str(p) for p in folder.glob('*.jpg')] +
                       [str(p) for p in folder.glob('*.png')] +
                       [str(p) for p in folder.glob('*.jpeg')])
    if not img_paths:
        return {}

    trainer.dataset.set_images(img_paths)
    trainer.model.eval()
    data_loader = create('TestReader')(trainer.dataset, 0)

    results = defaultdict(list)
    img_idx = 0
    with paddle.no_grad():
        for data in data_loader:
            outs = trainer.model(data)
            bboxes = outs['bbox'].numpy()
            bbox_nums = outs['bbox_num'].numpy()
            start = 0
            for num in bbox_nums:
                if img_idx >= len(img_paths):
                    break
                curr = Path(img_paths[img_idx]).name
                if num > 0:
                    for box in bboxes[start:start + num]:
                        cid, score, x1, y1, x2, y2 = box
                        if score >= conf_thresh:
                            results[curr].append([int(cid), float(score),
                                                  float(x1), float(y1),
                                                  float(x2), float(y2)])
                start += num
                img_idx += 1
    return dict(results)


def phase1_inference(detector_filter=None):
    """If detector_filter is set (e.g. 'rtdetr'), only run that detector."""
    print('=' * 76)
    print('  Phase 1: Inference (3 detectors x 14 villages)')
    print('=' * 76)
    for det_key, det_name, cfg_path, w_path in DETECTORS:
        if detector_filter is not None and det_key != detector_filter:
            continue
        # skip if all bbox files already exist (and not forced rerun)
        all_present = all(
            (BBOX_DIR / f'{det_key}__{vname}.json').exists()
            for vname in VILLAGES
        )
        if all_present:
            print(f'\n>> {det_name} -- bbox JSONs already on disk, skipping load')
            continue

        print(f'\n>> Loading {det_name} ({w_path})')
        trainer = build_trainer(cfg_path, str(ROOT / w_path))

        for vname in VILLAGES:
            json_path = BBOX_DIR / f'{det_key}__{vname}.json'
            if json_path.exists():
                continue
            folder = DATASET / vname
            if not folder.is_dir():
                print(f'   [skip] {vname}: folder missing')
                continue
            print(f'   {vname:<42} ', end='', flush=True)
            res = infer_folder(trainer, folder)
            json_path.write_text(json.dumps(res, ensure_ascii=False),
                                 encoding='utf-8')
            total = sum(len(v) for v in res.values())
            print(f'{len(res):>4} images, {total:>5} detections')

        del trainer
        gc.collect()
        paddle.device.cuda.empty_cache() if paddle.is_compiled_with_cuda() else None


# ════════════════════════════════════════════════════════════════
# Phase 2 — draw 4-panel composites
# ════════════════════════════════════════════════════════════════
def draw_detections(img_pil, dets, font, line_w=4):
    """Draw boxes + labels on a copy of img_pil."""
    canvas = img_pil.copy()
    draw = ImageDraw.Draw(canvas, 'RGBA')
    for cid, score, x1, y1, x2, y2 in dets:
        info = CLASS_INFO.get(cid)
        if info is None:
            continue
        label, color, _ = info
        # box
        for w in range(line_w):
            draw.rectangle([x1 - w, y1 - w, x2 + w, y2 + w], outline=color)
        # label text + background
        text = f'{label} {score:.2f}'
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = 4
        # place label above box; if no room, place inside top
        label_y = y1 - th - 2 * pad
        if label_y < 0:
            label_y = y1 + pad
        bg = [x1, label_y, x1 + tw + 2 * pad, label_y + th + 2 * pad]
        draw.rectangle(bg, fill=(color[0], color[1], color[2], 220))
        draw.text((x1 + pad, label_y + pad), text, font=font, fill='white')
    return canvas


def compose_four_panel(orig_path, det_results, det_names, out_path,
                       label_height=56, font=None, body_font=None):
    """det_results: dict[detector_key -> list[(cid, score, x1, y1, x2, y2)]]"""
    orig = Image.open(orig_path).convert('RGB')
    # Each panel: orig drawn with that detector's bboxes (except column 0 = original)
    panels = [orig]
    for det_key, _ in det_names:
        panel = draw_detections(orig, det_results.get(det_key, []), body_font)
        panels.append(panel)

    # Keep native resolution -- do not downscale
    h = orig.height
    total_w = sum(p.width for p in panels)
    canvas = Image.new('RGB', (total_w, h + label_height), 'white')

    draw = ImageDraw.Draw(canvas)
    headers = ['Original'] + [name for _, name in det_names]
    x = 0
    for panel, header in zip(panels, headers):
        canvas.paste(panel, (x, label_height))
        bbox = draw.textbbox((0, 0), header, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((x + (panel.width - tw) // 2, 12), header,
                  fill=(20, 20, 20), font=font)
        x += panel.width

    canvas.save(out_path, optimize=True)


def phase2_compose():
    print('\n' + '=' * 76)
    print('  Phase 2: Composing 4-panel images')
    print('=' * 76)

    header_font = _get_font(34, bold=True)
    body_font   = _get_font(26, bold=True)

    det_names = [(k, name) for k, name, _, _ in DETECTORS]

    for vname in VILLAGES:
        folder = DATASET / vname
        if not folder.is_dir():
            continue

        # Load all detector JSONs for this village
        det_results_per_img = defaultdict(dict)  # img_name -> det_key -> list of detections
        for det_key, _, _, _ in DETECTORS:
            json_path = BBOX_DIR / f'{det_key}__{vname}.json'
            if not json_path.exists():
                continue
            data = json.loads(json_path.read_text(encoding='utf-8'))
            for img_name, dets in data.items():
                det_results_per_img[img_name][det_key] = dets

        images = sorted([p for p in folder.iterdir()
                        if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
        if not images:
            continue

        out_dir = OUT_ROOT / vname
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f'\n>> {vname}  ({len(images)} images)')
        for img in tqdm(images, leave=False):
            out_path = out_dir / (img.stem + '.png')
            if out_path.exists():
                continue
            det_results = det_results_per_img.get(img.name, {})
            compose_four_panel(img, det_results, det_names, out_path,
                              font=header_font, body_font=body_font)

    print(f'\n=> All composites in: {OUT_ROOT}')


def main():
    """Subprocess isolation avoids the TestReader factory caching the
    input-size config of one detector and breaking the next (notably
    PP-YOLOE+ 640x640 settings corrupt RT-DETR predictions).
    Invocation modes:
        python manchu_per_village_visual.py
            -> runs all 3 detectors via subprocess (clean isolation)
            -> then composes 4-panel PNGs in-process
        python manchu_per_village_visual.py --single <det_key>
            -> single-detector inference only (internal subprocess mode)
        python manchu_per_village_visual.py compose
            -> skip inference, only compose 4-panel PNGs
    """
    import subprocess

    args = sys.argv[1:]
    if args and args[0] == '--single':
        det_key = args[1]
        phase1_inference(detector_filter=det_key)
        return
    if args and args[0] == 'compose':
        phase2_compose()
        return

    # Default: run 3 inference subprocesses, then compose.
    for det_key, det_name, _, _ in DETECTORS:
        print(f'\n###  Spawning subprocess for {det_name}  ###')
        ret = subprocess.run(
            [sys.executable, __file__, '--single', det_key],
            cwd=str(ROOT))
        if ret.returncode != 0:
            print(f'[warn] {det_key} subprocess exited with {ret.returncode}')

    phase2_compose()


if __name__ == '__main__':
    main()
