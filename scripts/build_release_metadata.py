"""Maintainer utility: record hashes and paper reference data without copying images."""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from daci.common import ROOT, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    dataset = source / 'dataset/manchu'
    results = source / 'analysis_output（1）'
    names = {'frcn': 'FRCN_MASI', 'ppyoloe': 'PP-YOLOE_MASI', 'rtdetr': 'RT-DETR_MASI'}
    model_paths = {'frcn': 'output/best_model/model.pdparams', 'ppyoloe': 'output/PP-YOLOE/best_model.pdparams', 'rtdetr': 'output/RT-DETR/best_model.pdparams'}
    models = {'frcn': {'name': 'Faster R-CNN', 'epochs': 100, 'val_map': 91.11, 'peak_epoch': 51},
              'ppyoloe': {'name': 'PP-YOLOE+', 'epochs': 300, 'val_map': 91.30, 'peak_epoch': 244},
              'rtdetr': {'name': 'RT-DETR', 'epochs': 100, 'val_map': 91.31, 'peak_epoch': 33}}
    counts = json.loads((results / 'FRCN_MASI/village_counts_frcn.json').read_text(encoding='utf-8-sig'))
    villages = [{'folder': v['folder'], 'name': v['village_en'], 'region': v['region'], 'n_buildings': v['n_buildings'], 'n_images': v['n_images']} for v in counts['villages']]
    paper = {'version': 'paper-v837', 'models': models, 'splits': {'train': 670, 'val': 84, 'test': 83},
             'labels': ['detached chimney', 'gable roof', 'ornamental south-facing window'],
             'feature_order': ['Roof', 'Chimney', 'Window'], 'villages': villages,
             'ruins': {'folder': 'hetualagucheng_country', 'name': 'Hetu Ala Ruins', 'n_images': 39},
             'thresholds': {'confidence': 0.5, 'iou': 0.5, 'L1': 0.5, 'L2': 0.1, 'L3': 0.7},
             'reference': {'L1_min': 0.5897435897435898, 'L2_max': 0.0363, 'L3_min': 0.7637362637362638},
             'expected_micro_f1': {}, 'expected_ablation': {'frcn': [0.851, 0.853, 0.852], 'ppyoloe': [0.852, 0.825, 0.752], 'rtdetr': [0.849, 0.838, 0.814]}}
    metadata = ROOT / 'metadata'
    for key, folder in names.items():
        record = json.loads((results / folder / 'per_class_f1.json').read_text(encoding='utf-8-sig'))
        paper['expected_micro_f1'][key] = record['per_class']['Overall (micro)']['F1']
        for filename in ['per_class_f1.json', f'village_counts_{key}.json', 'ewm_weights.csv', 'masi_table.csv', 'summary_report.txt']:
            dest = metadata / 'reference' / key / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(results / folder / filename, dest)
    for name in ['all_ewm_weights.csv', 'pairwise_consistency.csv', 'hetu_ala_chimney_spillover.csv', 'top_villages_overlap.csv', 'summary_report.txt']:
        dest = metadata / 'reference/three_detector_comparison' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(results / 'three_detector_comparison' / name, dest)
    files = {}
    for path in sorted(dataset.rglob('*')):
        if path.is_file() and path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.xml', '.json', '.txt', '.bak'):
            files[path.relative_to(dataset).as_posix()] = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
    write_json(metadata / 'dataset_manifest.json', {'version': 'paper-v837', 'files': files})
    for name in ['train_list.txt', 'val_list.txt', 'test_list.txt', 'labels.txt', 'split_report.txt']:
        dest = metadata / 'splits' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dataset / name, dest)
    assets = {'version': 'paper-v837', 'archives': {}, 'models': {}}
    for name in ['dataset.zip', 'models.zip']:
        path = source / 'releases' / name
        assets['archives'][name] = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
    for key, relative in model_paths.items():
        path = source / relative
        assets['models'][key] = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
    write_json(metadata / 'assets.json', assets)
    write_json(metadata / 'paper_v837.json', paper)
    print(f'Recorded {len(files)} dataset files, three checkpoints, two archives and reference statistics.')


if __name__ == '__main__':
    main()
