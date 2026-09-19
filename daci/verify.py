"""Fail-closed verification of complete experiment artifacts and paper targets."""

import csv
import math
import re
import tempfile
from pathlib import Path

from .common import ROOT, CONFIGS, MODEL_NAMES, manifest, read_json, sha256


def number_matches(actual, expected, tolerance):
    if isinstance(actual, bool):
        return False
    try:
        return math.isfinite(float(actual)) and abs(float(actual) - expected) <= tolerance
    except (TypeError, ValueError):
        return False


def check_prediction_integrity(path, meta_path, model, n_images):
    errors = []
    try:
        predictions, meta = read_json(path), read_json(meta_path)
        if meta['model'] != model or meta['n_images'] != n_images or len(predictions) != n_images:
            errors.append(f'{path}: model/image count mismatch')
        if meta.get('limit') is not None:
            errors.append(f'{path}: partial smoke predictions cannot certify the paper')
        if sha256(path) != meta['predictions_sha256']:
            errors.append(f'{path}: prediction hash mismatch')
        files = meta['files']
        if len(files) != n_images or set(predictions) != {item['path'] for item in files}:
            errors.append(f'{path}: incomplete image identities')
    except (OSError, ValueError, KeyError, TypeError) as error:
        errors.append(f'{path}: invalid prediction/metadata: {error}')
    return errors


def check_run_status(stage, weight_hash, *, model=None, action=None, split=None):
    try:
        run = read_json(Path(stage) / 'run.json')
        if run.get('status') != 'passed' or run.get('returncode') != 0 or run.get('weights_sha256') != weight_hash:
            return [f'{stage}: run failed/incomplete or used a different checkpoint']
        for key, value in {'model': model, 'action': action, 'split': split}.items():
            if value is not None and run.get(key) != value:
                return [f'{stage}: run provenance mismatch for {key}']
    except (OSError, ValueError) as error:
        return [f'{stage}: missing/invalid run record: {error}']
    return []


def check_test_metric_provenance(actual, recomputed, metadata):
    """Separate metric equality from the hashes that bind a metric report."""
    errors = []
    metric_keys = ('detector', 'conf_thresh', 'iou_thresh', 'per_class')
    if {key: actual.get(key) for key in metric_keys} != {key: recomputed.get(key) for key in metric_keys}:
        errors.append('stored test metric values differ from recomputed predictions')
    expected_sources = {
        'source_predictions_sha256': metadata.get('predictions_sha256'),
        'source_weights_sha256': metadata.get('weights_sha256'),
        'source_split_sha256': metadata.get('split_sha256'),
    }
    for key, expected in expected_sources.items():
        if not isinstance(expected, str) or len(expected) != 64 or actual.get(key) != expected:
            errors.append(f'{key} does not match predictions metadata')
    return errors


def native_log_matches(log, map_percent, n_images):
    maps = re.findall(r'mAP\(0\.50, 11point\) = ([\d.]+)%', log)
    counts = re.findall(r'Total sample number: (\d+)', log)
    return (len(maps) == 1 and bool(counts) and number_matches(map_percent, float(maps[0]), 0)
            and number_matches(n_images, int(counts[-1]), 0))


def check_config_provenance(configs, model):
    from .detection import config_files
    expected = config_files(ROOT / 'configs' / CONFIGS[model])
    actual = {}
    for path, digest in configs.items():
        normalized = path.replace('\\', '/')
        relative = normalized.split('/configs/')[-1] if '/configs/' in normalized else normalized.removeprefix('configs/')
        local = (ROOT / 'configs' / relative).resolve()
        if local in actual:
            return [f'{model}: duplicate configuration provenance']
        actual[local] = digest
    return [] if actual == expected else [f'{model}: configuration closure/hash mismatch']


def verify_results(output, mode='published', dataset=None):
    if mode not in ('published', 'retrained'):
        raise ValueError('Verification mode must be published or retrained')
    output = Path(output).resolve()
    paper = manifest()
    assets = read_json(ROOT / 'metadata/assets.json')
    dataset_files = read_json(ROOT / 'metadata/dataset_manifest.json')['files']
    missing, errors, comparisons = [], [], []
    weights_seen = {model: set() for model in MODEL_NAMES}

    def required(path):
        path = Path(path)
        if not path.is_file():
            missing.append(str(path.relative_to(output)))
            return False
        return True

    def compare(label, actual, expected, tolerance=1e-10, reference=True):
        passed = number_matches(actual, expected, tolerance)
        comparisons.append({'item': label, 'actual': actual, 'expected': expected,
                            'tolerance': tolerance, 'matches': passed, 'paper_reference': reference})
        if not passed and (mode == 'published' or not reference):
            errors.append(label + ': outside tolerance')

    def identity(meta, model, prefix=''):
        weight = meta.get('weights_sha256')
        if not isinstance(weight, str) or len(weight) != 64:
            errors.append(f'{model}: missing checkpoint hash')
        else:
            weights_seen[model].add(weight)
            if mode == 'published' and weight != assets['models'][model]['sha256']:
                errors.append(f'{model}: not the published checkpoint')
        for item in meta.get('files', []) + meta.get('annotations', []):
            key = prefix + item['path']
            if key not in dataset_files or item['sha256'] != dataset_files[key]['sha256']:
                errors.append(f'{model}: input differs from paper release: {key}')
        errors.extend(check_config_provenance(meta.get('config_files', {}), model))

    ground_truth = None
    dataset = Path(dataset) if dataset is not None else ROOT / 'dataset/manchu'
    if dataset.is_dir():
        from .assets import check_dataset
        from .metrics import read_voc_split
        try:
            data_check = check_dataset(dataset, full_hashes=True)
            if not data_check['passed']:
                errors.extend(data_check['errors'])
            _, ground_truth = read_voc_split(dataset, 'test')
        except (OSError, ValueError) as error:
            errors.append('Cannot recheck test ground truth: ' + str(error))
    else:
        errors.append('Dataset is required for metric rederivation: ' + str(dataset))
    for model in MODEL_NAMES:
        try:
            stage = output / 'evaluation' / model / 'val'
            if required(stage / 'metrics.json'):
                evaluation = read_json(stage / 'metrics.json')
                identity(evaluation, model)
                errors.extend(check_run_status(stage, evaluation.get('weights_sha256'), model=model, action='eval', split='val'))
                compare(model + '/val/n_images', evaluation.get('n_images'), 84, 0, reference=False)
                compare(model + '/val/mAP_percent', evaluation.get('map_percent'), paper['models'][model]['val_map'], .0051)
                if evaluation.get('split') != 'val' or evaluation.get('split_sha256') != dataset_files['val_list.txt']['sha256']:
                    errors.append(model + ': evaluation is not the fixed validation split')
                for filename, hash_key in [('run.log', 'run_log_sha256'), ('bbox.json', 'bbox_sha256')]:
                    if required(stage / filename) and sha256(stage / filename) != evaluation.get(hash_key):
                        errors.append(model + ': evaluation ' + filename + ' hash mismatch')
                if not native_log_matches((stage / 'run.log').read_text(encoding='utf-8'), evaluation.get('map_percent'), evaluation.get('n_images')):
                    errors.append(model + ': native log and summary metrics disagree')
            stage = output / 'test' / model
            paths = [stage / name for name in ('predictions.json', 'predictions.meta.json', 'per_class_f1.json', 'threshold_ablation.json')]
            if all([required(path) for path in paths]):
                errors += check_prediction_integrity(paths[0], paths[1], model, 83)
                meta = read_json(paths[1])
                identity(meta, model)
                errors.extend(check_run_status(stage, meta.get('weights_sha256'), model=model, action='test', split='test'))
                expected_annotations = {line.split()[1] for line in (ROOT / 'metadata/splits/test_list.txt').read_text(encoding='utf-8-sig').splitlines() if line.strip()}
                if len(meta.get('annotations', [])) != 83 or {item['path'] for item in meta.get('annotations', [])} != expected_annotations:
                    errors.append(model + ': incomplete test annotation provenance')
                if meta.get('split') != 'test' or meta.get('split_sha256') != dataset_files['test_list.txt']['sha256']:
                    errors.append(model + ': predictions are not from the fixed test split')
                actual, ablation = read_json(paths[2]), read_json(paths[3])
                reference = read_json(ROOT / 'metadata/reference' / model / 'per_class_f1.json')
                if ground_truth is not None:
                    from .metrics import threshold_ablation
                    recomputed = threshold_ablation(read_json(paths[0]), ground_truth, model)
                    errors.extend(model + ': ' + error for error in check_test_metric_provenance(actual, recomputed['0.5'], meta))
                    if ablation != recomputed:
                        errors.append(model + ': stored threshold ablation differs from recomputed predictions')
                for feature, values in reference['per_class'].items():
                    for key, value in values.items():
                        compare(f'{model}/test/{feature}/{key}', actual['per_class'][feature][key], value)
                for threshold, target in zip(('0.5', '0.6', '0.7'), paper['expected_ablation'][model]):
                    compare(f'{model}/ablation/{threshold}', ablation[threshold]['per_class']['Overall (micro)']['F1'], target, .00051)
            for village in paper['villages'] + [paper['ruins']]:
                path = output / 'bboxes' / (model + '__' + village['folder'] + '.json')
                meta_path = path.with_suffix('.meta.json')
                if all([required(path), required(meta_path)]):
                    errors += check_prediction_integrity(path, meta_path, model, village['n_images'])
                    meta = read_json(meta_path)
                    identity(meta, model, village['folder'] + '/')
                    errors.extend(check_run_status(output / 'inference' / model, meta.get('weights_sha256'), model=model, action='infer'))
                    expected_keys = {key.split('/', 1)[1] for key in dataset_files if key.startswith(village['folder'] + '/') and Path(key).suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')}
                    if set(read_json(path)) != expected_keys:
                        errors.append(f'{model}/{village["folder"]}: wrong image identities')
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f'{model}: invalid output: {error}')
        if len(weights_seen[model]) > 1:
            errors.append(f'{model}: evaluation, test and villages used different checkpoints')

    analysis_path = output / 'analysis/results.json'
    if all([required(analysis_path), required(output / 'analysis/certification.json')]):
        try:
            result = read_json(analysis_path)
            certification = result['certification']['statistical_certification']
            if not certification['all_layers_pass']:
                errors.append('L1/L2/L3 statistical acceptance failed')
            compare('L1/minimum_tau', certification['L1']['value'], paper['reference']['L1_min'], .00051)
            compare('L2/maximum_weight_spread', certification['L2']['max_weight_spread'], paper['reference']['L2_max'], .00051)
            compare('L3/minimum_rho', certification['L3']['minimum_spearman_rho'], paper['reference']['L3_min'], .00051)
            if read_json(output / 'analysis/certification.json') != result['certification']:
                errors.append('Stored certification and analysis results differ')
            if not missing and not errors:
                from .statistics import run_analysis
                # Recompute from this run, never fill absent measurements from references.
                with tempfile.TemporaryDirectory(prefix='verify-', dir=output) as tmp:
                    recomputed = run_analysis(bbox_dir=output / 'bboxes', f1_dir=output / 'test',
                                              manifest_path=ROOT / 'metadata/paper_v837.json', output_dir=tmp,
                                              require_provenance=True)
                for key in ('detectors', 'comparison', 'certification'):
                    if recomputed[key] != result[key]:
                        errors.append('Stored analysis differs from current inputs: ' + key)
            for model in MODEL_NAMES:
                actual = result['detectors'][model]
                count_reference = read_json(ROOT / 'metadata/reference' / model / f'village_counts_{model}.json')
                for village, expected_village in zip(actual['villages'], count_reference['villages']):
                    if village['folder'] != expected_village['folder']:
                        errors.append(model + ': village ordering differs from the reference')
                    for feature in ('Roof', 'Chimney', 'Window'):
                        compare(f'{model}/{village["name"]}/{feature}/count', village['detections'][feature], expected_village[feature], 0)
                table14 = read_json(ROOT / 'metadata/reference/hetu_ala_table14.json')[model]
                for key, value in table14.items():
                    compare(f'{model}/Table14/{key}', result['comparison']['hetu_ala_table14'][model][key], value, 0 if key == 's1_rank' else .0051)
                with (ROOT / 'metadata/reference' / model / 'ewm_weights.csv').open(encoding='utf-8-sig', newline='') as stream:
                    for row in csv.DictReader(stream):
                        compare(f'{model}/EWM/{row["feature"]}', actual['ewm_weights'][row['feature']], float(row['EWM_weight']))
                with (ROOT / 'metadata/reference' / model / 'masi_table.csv').open(encoding='utf-8-sig', newline='') as stream:
                    for i, row in enumerate(csv.DictReader(stream)):
                        for scheme in actual['scores']:
                            score_key = next(key for key in row if key.startswith(scheme[:2] + ' ') and key.endswith(' MASI'))
                            rank_key = score_key[:-5] + ' Rank'
                            compare(f'{model}/{row["Village"]}/{scheme}/MASI', actual['scores'][scheme][i], float(row[score_key]), .0051)
                            compare(f'{model}/{row["Village"]}/{scheme}/rank', actual['ranks'][scheme][i], int(row[rank_key]), 0)
            with (ROOT / 'metadata/reference/three_detector_comparison/hetu_ala_chimney_spillover.csv').open(encoding='utf-8-sig', newline='') as stream:
                for model, row in zip(MODEL_NAMES, csv.DictReader(stream)):
                    actual = result['comparison']['hetu_ala_stats'][model]
                    compare(f'{model}/Table13/density_ratio', actual['detection_density_ratio'], float(row['spillover_ratio']), .0051)
                    for section in ('ruins', 'village'):
                        compare(f'{model}/Table13/{section}_chimneys', actual[section]['chimney_detection_count'], int(row[section + '_chimney']), 0)
        except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
            errors.append('Invalid analysis: ' + str(error))
    return {'passed': not missing and not errors, 'mode': mode, 'missing': missing,
            'errors': errors, 'comparisons': comparisons,
            'scope': ('published-checkpoint numeric reproduction' if mode == 'published' else 'complete retrained-checkpoint workflow and L1/L2/L3 acceptance; reference deltas informational'),
            'training_claim': 'This check does not certify a full retraining run or identical training trajectory.'}
