"""Explicit experiment commands, isolated model processes and run records."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .common import ROOT, CONFIGS, MODEL_NAMES, manifest, provenance, read_json, resolve_weights, sha256, write_json


def native_command(action, model, dataset, run_dir, device, seed=42, weights=None,
                   split='val', smoke=False, epochs=None, resume=None, pretrain_weights=None):
    dataset, run_dir = Path(dataset).resolve(), Path(run_dir).resolve()
    config = ROOT / 'configs' / CONFIGS[model]
    command = [sys.executable, str(ROOT / 'tools' / (action + '.py')), '-c', str(config)]
    if action == 'train':
        command += ['--eval', '--seed', str(seed)]
        if resume:
            command += ['--resume', str(resume)]
    else:
        command += ['--output_eval', str(run_dir / 'evaluation' / model / split)]
    # JSON-quoted POSIX paths survive both YAML parsing and Windows spaces.
    quote = lambda path: json.dumps(Path(path).as_posix(), ensure_ascii=False)
    overrides = [f'use_gpu={device == "gpu"}', 'worker_num=0',
                 'TrainDataset.dataset_dir=' + quote(dataset),
                 'TrainDataset.anno_path=train_list.txt',
                 'EvalDataset.dataset_dir=' + quote(dataset),
                 'EvalDataset.anno_path=' + (split if action == 'eval' else 'val') + '_list.txt',
                 'TestDataset.anno_path=' + quote(dataset / 'infer_labels.json')]
    if action == 'train':
        overrides += ['snapshot_epoch=1', 'uniform_output_enabled=False',
                      'save_dir=' + quote(run_dir / 'checkpoints' / model)]
        if pretrain_weights is not None:
            overrides += ['pretrain_weights=' + quote(Path(pretrain_weights).resolve())]
        if epochs is not None:
            overrides += [f'epoch={epochs}']
        if smoke:
            overrides += ['epoch=1', 'TrainDataset.sample_num=4', 'EvalDataset.sample_num=4', 'log_iter=1']
    else:
        if weights is None:
            raise ValueError('Evaluation requires an explicit resolved checkpoint')
        overrides += ['weights=' + quote(weights)]
    return command + ['-o'] + overrides


def run_logged(command, directory, record=None, dry_run=False, validate=None):
    print(subprocess.list2cmdline(command), flush=True)
    if dry_run:
        return
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {**provenance(), **(record or {}), 'command': command, 'status': 'running'}
    write_json(directory / 'run.json', metadata)
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONHASHSEED'] = str(metadata.get('seed', 42))
    code = None
    try:
        with (directory / 'run.log').open('w', encoding='utf-8') as log:
            with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace') as process:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
        if code:
            raise RuntimeError(f'Command failed ({code}); see {directory / "run.log"}')
        if validate is not None:
            validate()
    except BaseException as error:
        metadata.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                        returncode=code, error=str(error))
        write_json(directory / 'run.json', metadata)
        raise
    metadata.update(status='passed', returncode=code)
    write_json(directory / 'run.json', metadata)


def write_evaluation_metrics(stage, record, expected_images):
    stage = Path(stage)
    log = (stage / 'run.log').read_text(encoding='utf-8')
    values = re.findall(r'mAP\(0\.50, 11point\) = ([\d.]+)%', log)
    counts = re.findall(r'Total sample number: (\d+)', log)
    if len(values) != 1 or not counts or int(counts[-1]) != expected_images:
        raise RuntimeError('Evaluation did not report the expected complete VOC 11-point mAP')
    map_percent = float(values[0])
    if not 0. <= map_percent <= 100.:
        raise RuntimeError('Evaluation reported an invalid mAP percentage')
    bbox_path = stage / 'bbox.json'
    if not bbox_path.is_file():
        raise RuntimeError('Evaluation did not save native bbox.json predictions')
    read_json(bbox_path)
    write_json(stage / 'metrics.json', {**record, 'map_percent': map_percent,
               'n_images': int(counts[-1]), 'metric': 'VOC 11point mAP@0.5',
               'run_log_sha256': sha256(stage / 'run.log'), 'bbox_sha256': sha256(bbox_path),
               'source': 'native evaluation log (2 decimal percent)'})


def run_models(args):
    from .assets import check_dataset
    from .detection import config_files
    models = list(MODEL_NAMES) if args.model == 'all' else [args.model]
    if args.weights and len(models) != 1:
        raise ValueError('--weights requires a single --model')
    if getattr(args, 'pretrain_weights', None) and len(models) != 1:
        raise ValueError('--pretrain-weights requires a single --model')
    if getattr(args, 'resume', None) and len(models) != 1:
        raise ValueError('--resume requires a single --model')
    if not args.dry_run:
        check = check_dataset(args.dataset)
        if not check['passed']:
            raise ValueError('\n'.join(check['errors']))
    for model in models:
        config = ROOT / 'configs' / CONFIGS[model]
        record = {'model': model, 'action': args.command, 'dataset': str(args.dataset),
                  'config_files': {str(p.relative_to(ROOT)): h for p, h in config_files(config).items()}}
        if args.command == 'train':
            pretrain_weights = getattr(args, 'pretrain_weights', None)
            if pretrain_weights:
                pretrain_weights = Path(pretrain_weights).resolve()
                if not pretrain_weights.is_file():
                    raise FileNotFoundError('Pretraining checkpoint not found: ' + str(pretrain_weights))
                record.update(pretrain_weights=str(pretrain_weights), pretrain_weights_sha256=sha256(pretrain_weights))
            checkpoint_dir = args.output / 'checkpoints' / model
            resume = getattr(args, 'resume', None)
            if resume and pretrain_weights:
                raise ValueError('--pretrain-weights cannot be combined with --resume')
            if resume:
                resume = Path(resume).resolve()
                if resume.suffix in ('.pdparams', '.pdopt'):
                    resume = resume.with_suffix('')
                if resume.parent != checkpoint_dir or not resume.with_suffix('.pdparams').is_file() or not resume.with_suffix('.pdopt').is_file():
                    raise ValueError('--resume must name a checkpoint prefix in this run checkpoints/<model> with .pdparams and .pdopt')
                resume_files = [resume.with_suffix(suffix) for suffix in ('.pdparams', '.pdopt')]
                if model in ('ppyoloe', 'rtdetr'):
                    resume_files.append(resume.with_suffix('.pdema'))
                resume_files += [checkpoint_dir / 'best_model.pdparams', checkpoint_dir / 'best_model.pdstates']
                absent = [str(path) for path in resume_files if not path.is_file()]
                if absent:
                    raise ValueError('Incomplete resume state: ' + ', '.join(absent))
                origin = args.output / 'training' / model / 'run.json'
                if not origin.is_file():
                    raise ValueError('Resume requires the originating training/run.json: ' + str(origin))
                # model_final is overwritten; bind the consumed state before launching.
                record.update(resume_inputs={path.name: sha256(path) for path in resume_files},
                              originating_run={'path': str(origin), 'sha256': sha256(origin)})
            elif checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
                raise FileExistsError(f'Use a new --output or --resume; existing checkpoints: {checkpoint_dir}')
            if args.epochs is not None and args.epochs < 1:
                raise ValueError('--epochs must be positive')
            if args.smoke and (args.epochs or resume):
                raise ValueError('--smoke cannot combine with --epochs or --resume')
            record.update(seed=args.seed, smoke=args.smoke, epochs=args.epochs or (1 if args.smoke else manifest()['models'][model]['epochs']))
            command = native_command('train', model, args.dataset, args.output, args.device,
                                     seed=args.seed, smoke=args.smoke, epochs=args.epochs, resume=resume,
                                     pretrain_weights=pretrain_weights)
            stage = args.output / 'training' / model
            if resume:
                from datetime import datetime, timezone
                stage = stage / ('resume-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
            if not args.dry_run:
                for path in config_files(config):
                    destination = stage / 'configs' / path.relative_to(ROOT / 'configs')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, destination)
            def validate_training():
                required = [checkpoint_dir / name for name in ('best_model.pdparams', 'best_model.pdstates', 'model_final.pdparams', 'model_final.pdopt')]
                if model in ('ppyoloe', 'rtdetr'):
                    required.append(checkpoint_dir / 'model_final.pdema')
                if not all(p.is_file() for p in required):
                    raise RuntimeError('Training did not produce best/final checkpoints and validation state')
                write_json(stage / 'checkpoints.json', {p.name: sha256(p) for p in required})
            run_logged(command, stage, record, args.dry_run, validate=validate_training)
            continue
        weights = resolve_weights(model, args.models, args.weights)
        record.update(weights=str(weights), weights_sha256=sha256(weights))
        if args.command == 'eval':
            stage = args.output / 'evaluation' / model / args.split
            command = native_command('eval', model, args.dataset, args.output, args.device, weights=weights, split=args.split)
            record.update(split=args.split, split_sha256=sha256(args.dataset / (args.split + '_list.txt')))
            run_logged(command, stage, record, args.dry_run,
                       validate=lambda: write_evaluation_metrics(stage, record, manifest()['splits'][args.split]))
        else:
            mode = 'test' if args.command == 'test' else 'infer'
            stage = args.output / ('test' if mode == 'test' else 'inference') / model
            if mode == 'test':
                record.update(split='test', split_sha256=sha256(args.dataset / 'test_list.txt'))
            command = [sys.executable, '-m', 'daci.detection', '--model', model, '--config', str(config),
                       '--weights', str(weights), '--dataset', str(args.dataset), '--mode', mode,
                       '--output', str(stage), '--device', args.device]
            if mode == 'infer':
                if args.infer_dir:
                    stage = args.output / 'custom_inference' / model
                    command[command.index('--output') + 1] = str(stage)
                    command += ['--infer-dir', str(args.infer_dir)]
                else:
                    command += ['--collections', str(ROOT / 'metadata/paper_v837.json')]
            def validate_predictions():
                predictions = read_json(stage / 'predictions.json')
                metadata = read_json(stage / 'predictions.meta.json')
                if metadata['model'] != model or metadata['n_images'] != len(predictions) or metadata['predictions_sha256'] != sha256(stage / 'predictions.json'):
                    raise ValueError('Prediction output metadata does not match generated predictions')
                if mode == 'infer' and not args.infer_dir:
                    partition_villages(stage, args.output / 'bboxes', model)
            run_logged(command, stage, record, args.dry_run, validate=validate_predictions)


def partition_villages(stage, output, model):
    stage, output = Path(stage), Path(output)
    predictions = read_json(stage / 'predictions.json')
    metadata = read_json(stage / 'predictions.meta.json')
    if metadata['model'] != model or metadata['predictions_sha256'] != sha256(stage / 'predictions.json'):
        raise ValueError('Collection prediction metadata does not match model or predictions')
    file_paths = [item['path'] for item in metadata['files']]
    if len(file_paths) != len(set(file_paths)) or set(file_paths) != set(predictions):
        raise ValueError('Collection image metadata does not match prediction image paths')
    plan, covered = [], set()
    for village in manifest()['villages'] + [manifest()['ruins']]:
        prefix = village['folder'] + '/'
        subset = {key[len(prefix):]: boxes for key, boxes in predictions.items() if key.startswith(prefix)}
        if len(subset) != village['n_images']:
            raise ValueError(f'Incomplete village predictions: {prefix}')
        covered.update(prefix + key for key in subset)
        target = output / (model + '__' + village['folder'] + '.json')
        files = [{**item, 'path': item['path'][len(prefix):]} for item in metadata['files'] if item['path'].startswith(prefix)]
        plan.append((village, target, subset, files))
    if covered != set(predictions):
        raise ValueError('Predictions contain images outside the declared collections')
    for village, target, subset, files in plan:
        write_json(target, subset)
        write_json(target.with_suffix('.meta.json'), {**metadata, 'files': files,
                   'n_images': len(subset), 'predictions_sha256': sha256(target),
                   'input_path': str(Path(metadata['input_path']) / village['folder']),
                   'files_sha256': hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                   'parent_files_sha256': metadata['files_sha256'],
                   'parent_predictions_sha256': metadata['predictions_sha256'], 'collection': village['folder']})


def main(argv=None):
    parser = argparse.ArgumentParser(description='DACI paper-v837: prepare, train, evaluate and certify reproducible experiments.')
    sub = parser.add_subparsers(dest='command', required=True)
    for action in ('prepare', 'split', 'check', 'train', 'eval', 'test', 'ablation', 'infer', 'analyse', 'verify'):
        p = sub.add_parser(action)
        p.add_argument('--dataset', '--data', dest='dataset', type=Path, default=ROOT / 'dataset/manchu')
        p.add_argument('--models', type=Path, default=ROOT / 'models')
        p.add_argument('--output', type=Path, default=ROOT / 'runs/paper')
        p.add_argument('--model', choices=['all', *MODEL_NAMES], default='all')
        p.add_argument('--device', choices=['gpu', 'cpu'], default='gpu')
        if action in ('train', 'eval', 'test', 'infer'):
            p.add_argument('--weights', type=Path)
            p.add_argument('--dry-run', action='store_true')
        if action == 'prepare':
            p.add_argument('--dataset-zip', type=Path)
            p.add_argument('--models-zip', type=Path)
        if action == 'split':
            p.add_argument('--seed', type=int, default=42)
        if action == 'check':
            p.add_argument('--full-hashes', action='store_true')
            p.add_argument('--runtime', action='store_true')
            p.add_argument('--mode', choices=['published', 'retrained'], default='published')
        if action == 'train':
            p.add_argument('--seed', type=int, default=42)
            p.add_argument('--smoke', action='store_true')
            p.add_argument('--epochs', type=int)
            p.add_argument('--resume', type=Path)
            p.add_argument('--pretrain-weights', type=Path,
                           help='local pretraining checkpoint; avoids downloading the configured URL')
        if action == 'eval':
            p.add_argument('--split', choices=['val', 'test'], default='val')
        if action == 'infer':
            p.add_argument('--infer-dir', type=Path)
        if action == 'analyse':
            p.add_argument('--bbox-dir', type=Path)
            p.add_argument('--f1-dir', type=Path)
            p.add_argument('--reference', type=Path)
        if action == 'verify':
            p.add_argument('--mode', choices=['published', 'retrained'], default='published')
    args = parser.parse_args(argv)
    for name in ('dataset', 'models', 'output'):
        setattr(args, name, getattr(args, name).resolve())
    try:
        if args.command in ('train', 'eval', 'test', 'infer'):
            if args.command == 'train' and args.weights:
                raise ValueError('train uses configured pretraining; use --resume only for a complete training checkpoint')
            run_models(args)
            return 0
        if args.command == 'prepare':
            from .assets import prepare
            if not args.dataset_zip and not args.models_zip:
                raise ValueError('prepare needs --dataset-zip and/or --models-zip')
            result = prepare(args.dataset_zip, args.models_zip, args.dataset, args.models)
            result['passed'] = all(value['passed'] for value in result.values() if value is not None)
        elif args.command == 'split':
            from .splits import generate_split
            result = generate_split(args.dataset, args.output, seed=args.seed)
            result['passed'] = True
        elif args.command == 'check':
            from .assets import check_dataset, check_models
            from .detection import config_files
            result = {'dataset': check_dataset(args.dataset, args.full_hashes),
                      'models': check_models(args.models, args.mode == 'published'),
                      'configs': {key: len(config_files(ROOT / 'configs' / name)) for key, name in CONFIGS.items()}}
            if args.runtime:
                import paddle
                paddle.set_device(args.device)
                result['runtime'] = {'paddle': paddle.__version__, 'device': paddle.get_device(),
                                     'tensor_check': float(paddle.to_tensor([2.0]).sum().numpy()) == 2.0}
            result['passed'] = result['dataset']['passed'] and result['models']['passed']
        elif args.command == 'ablation':
            from .metrics import read_voc_split, threshold_ablation
            from .verify import check_prediction_integrity
            _, ground_truth = read_voc_split(args.dataset, 'test')
            for model in MODEL_NAMES if args.model == 'all' else [args.model]:
                stage = args.output / 'test' / model
                errors = check_prediction_integrity(stage / 'predictions.json', stage / 'predictions.meta.json', model, 83)
                if errors:
                    raise ValueError('\n'.join(errors))
                reports = threshold_ablation(read_json(stage / 'predictions.json'), ground_truth, model)
                write_json(stage / 'threshold_ablation.json', reports)
                metadata = read_json(stage / 'predictions.meta.json')
                write_json(stage / 'per_class_f1.json', {
                    **reports['0.5'],
                    'source_predictions_sha256': metadata['predictions_sha256'],
                    'source_weights_sha256': metadata['weights_sha256'],
                    'source_split_sha256': metadata.get('split_sha256'),
                })
            result = {'passed': True, 'action': 'ablation', 'source': 'saved test predictions'}
        elif args.command == 'analyse':
            if args.model != 'all':
                raise ValueError('DACI L2/L3 requires --model all')
            from .statistics import run_analysis
            result = run_analysis(bbox_dir=args.bbox_dir or args.output / 'bboxes',
                                  f1_dir=args.f1_dir or args.output / 'test',
                                  manifest_path=ROOT / 'metadata/paper_v837.json', output_dir=args.output / 'analysis',
                                  reference_path=args.reference, require_provenance=True)
            write_json(args.output / 'analysis/results.json', result)
            reference = result.get('reference_comparison', {'passed': True})
            result = {'passed': result['certification']['statistical_certification']['all_layers_pass'] and reference['passed'],
                      'certification': result['certification'], 'reference_comparison': reference,
                      'output': str(args.output / 'analysis')}
        else:
            from .verify import verify_results
            result = verify_results(args.output, args.mode, args.dataset)
            write_json(args.output / 'verification.json', result)
            result = {**{key: value for key, value in result.items() if key != 'comparisons'},
                      'numeric_checks': len(result['comparisons']),
                      'numeric_mismatches': [row for row in result['comparisons'] if not row['matches']],
                      'full_report': str(args.output / 'verification.json')}
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if result.get('passed', True) else 1
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        parser.exit(1, f'DACI: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
