"""Shared paths, model identities and provenance utilities."""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = {'frcn': 'Faster R-CNN', 'ppyoloe': 'PP-YOLOE+', 'rtdetr': 'RT-DETR'}
CONFIGS = {'frcn': 'manchu_faster_rcnn.yml', 'ppyoloe': 'manchu_ppyoloe.yml', 'rtdetr': 'manchu_rtdetr.yml'}
MODEL_DIRS = {'frcn': 'faster_rcnn', 'ppyoloe': 'ppyoloe', 'rtdetr': 'rtdetr'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def manifest():
    return read_json(ROOT / 'metadata/paper_v837.json')


def resolve_weights(model, models_dir, explicit=None):
    if model not in MODEL_NAMES:
        raise ValueError('Unknown model: ' + model)
    if explicit:
        path = Path(explicit).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    root = Path(models_dir).resolve()
    legacy = {'frcn': 'best_model/model.pdparams', 'ppyoloe': 'PP-YOLOE/best_model.pdparams', 'rtdetr': 'RT-DETR/best_model.pdparams'}
    candidates = [root / MODEL_DIRS[model] / 'best_model/model.pdparams',
                  root / model / 'best_model.pdparams',
                  root / model / 'best_model/best_model.pdparams', root / legacy[model]]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f'{MODEL_NAMES[model]} checkpoint not found; expected {candidates[0]} or {candidates[1]}')


def provenance():
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=False)
        commit = result.stdout.strip() if result.returncode == 0 else 'source-archive'
    except OSError:
        commit = 'source-archive'
    return {'created_utc': datetime.now(timezone.utc).isoformat(),
            'git_commit': commit,
            'python': sys.version, 'platform': platform.platform()}
