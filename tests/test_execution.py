"""Regression checks for process status, output lineage and archive preflight."""

import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import yaml

from daci import pipeline
from daci.assets import extract_archive
from daci.common import read_json, sha256, write_json


class ExecutionTests(unittest.TestCase):
    def test_failed_process_start_records_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(OSError):
                pipeline.run_logged([str(root / 'absent-executable')], root / 'run')
            self.assertEqual(read_json(root / 'run/run.json')['status'], 'failed')

    def test_output_validation_failure_is_not_marked_passed(self):
        self.assertIn('validate', inspect.signature(pipeline.run_logged).parameters)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def reject_outputs():
                raise ValueError('incomplete generated artifacts')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                pipeline.run_logged([sys.executable, '-c', 'print(123)'], root,
                                    validate=reject_outputs)
            report = read_json(root / 'run.json')
            self.assertEqual(report['status'], 'failed')
            self.assertEqual(report['returncode'], 0)
            self.assertIn('incomplete', report['error'])

    def test_native_paths_survive_yaml_and_training_saves_in_explicit_directory(self):
        root = Path('experiment folder with spaces').resolve()
        command = pipeline.native_command('train', 'frcn', root / 'data', root / 'out', 'cpu', seed=7)
        overrides = dict(item.split('=', 1) for item in command[command.index('-o') + 1:])
        self.assertEqual(yaml.safe_load(overrides['TrainDataset.dataset_dir']), (root / 'data').as_posix())
        self.assertEqual(yaml.safe_load(overrides['save_dir']), (root / 'out/checkpoints/frcn').as_posix())
        self.assertIn('--eval', command)
        self.assertEqual(command[command.index('--seed') + 1], '7')

    def test_eval_metrics_bind_log_and_native_predictions(self):
        self.assertTrue(hasattr(pipeline, 'write_evaluation_metrics'))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'run.log').write_text('mAP(0.50, 11point) = 91.11%\nTotal sample number: 84, average FPS: 1\n')
            write_json(root / 'bbox.json', {'bbox': [], 'score': [], 'label': []})
            pipeline.write_evaluation_metrics(root, {'model': 'frcn', 'split': 'val'}, 84)
            metrics = read_json(root / 'metrics.json')
            self.assertEqual(metrics['run_log_sha256'], sha256(root / 'run.log'))
            self.assertEqual(metrics['bbox_sha256'], sha256(root / 'bbox.json'))
            self.assertEqual(metrics['map_percent'], 91.11)
            self.assertEqual(metrics['n_images'], 84)
            with self.assertRaises(RuntimeError):
                pipeline.write_evaluation_metrics(root, {}, 83)

    def test_partition_recomputes_file_hashes_and_collection_input_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage, output = root / 'stage', root / 'out'
            predictions = {'v/a.jpg': [], 'r/b.jpg': []}
            files = [{'path': key, 'sha256': 'content-hash'} for key in predictions]
            write_json(stage / 'predictions.json', predictions)
            write_json(stage / 'predictions.meta.json', {
                'model': 'frcn', 'input_path': str(root / 'dataset'), 'files': files,
                'files_sha256': 'full-collection-hash', 'n_images': 2,
                'predictions_sha256': sha256(stage / 'predictions.json')})
            manifest = {'villages': [{'folder': 'v', 'n_images': 1}],
                        'ruins': {'folder': 'r', 'n_images': 1}}
            with patch.object(pipeline, 'manifest', return_value=manifest):
                pipeline.partition_villages(stage, output, 'frcn')
            metadata = read_json(output / 'frcn__v.meta.json')
            expected_hash = hashlib.sha256(json.dumps(metadata['files'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            self.assertEqual(metadata['files_sha256'], expected_hash)
            self.assertEqual(Path(metadata['input_path']), root / 'dataset/v')
            self.assertEqual(metadata['parent_files_sha256'], 'full-collection-hash')


class ArchivePreflightTests(unittest.TestCase):
    def test_parent_file_conflict_does_not_leave_partially_extracted_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / 'models'
            target.mkdir()
            (target / 'blocked').write_bytes(b'existing')
            archive = root / 'models.zip'
            with zipfile.ZipFile(archive, 'w') as stream:
                stream.writestr('models/first.txt', b'new')
                stream.writestr('models/blocked/child.txt', b'new')
            with self.assertRaises(OSError):
                extract_archive(archive, target, 'models')
            self.assertFalse((target / 'first.txt').exists())


if __name__ == '__main__':
    unittest.main()
