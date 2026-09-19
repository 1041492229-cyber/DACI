import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from daci.common import write_json, sha256


class VerificationTests(unittest.TestCase):
    def test_f1_source_fields_are_compared_separately_from_metrics(self):
        from daci.verify import check_test_metric_provenance
        metrics = {'detector': 'frcn', 'conf_thresh': 0.5, 'iou_thresh': 0.5,
                   'per_class': {'Overall (micro)': {'F1': 0.851}}}
        actual = {**metrics, 'source_predictions_sha256': 'p' * 64,
                  'source_weights_sha256': 'w' * 64, 'source_split_sha256': 's' * 64}
        metadata = {'predictions_sha256': 'p' * 64, 'weights_sha256': 'w' * 64,
                    'split_sha256': 's' * 64}
        self.assertEqual(check_test_metric_provenance(actual, metrics, metadata), [])
        actual['source_weights_sha256'] = 'x' * 64
        self.assertTrue(check_test_metric_provenance(actual, metrics, metadata))

    def test_f1_rejects_absent_source_hashes_even_when_metadata_is_absent(self):
        from daci.verify import check_test_metric_provenance
        metrics = {'detector': 'frcn', 'conf_thresh': 0.5, 'iou_thresh': 0.5,
                   'per_class': {}}
        self.assertTrue(check_test_metric_provenance(metrics, metrics, {}))

    def test_f1_rejects_changed_metrics_and_each_source_hash(self):
        from copy import deepcopy
        from daci.verify import check_test_metric_provenance
        from daci.metrics import evaluate_predictions
        metrics = evaluate_predictions({'image.jpg': []}, {'image.jpg': []}, 'frcn')
        metadata = {'predictions_sha256': 'a' * 64, 'weights_sha256': 'b' * 64,
                    'split_sha256': 'c' * 64}
        actual = {**metrics, **{'source_' + key: value for key, value in metadata.items()}}
        for key in metadata:
            for value in (None, 'd' * 64):
                changed = {**actual, 'source_' + key: value}
                with self.subTest(key=key, value=value):
                    self.assertTrue(check_test_metric_provenance(changed, metrics, metadata))
        for key in metrics:
            changed = deepcopy(actual)
            changed[key] = None
            with self.subTest(metric=key):
                self.assertTrue(check_test_metric_provenance(changed, metrics, metadata))

    def test_failed_run_is_rejected_even_with_valid_old_artifacts(self):
        from daci.verify import check_run_status
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            write_json(stage / 'run.json', {'status': 'failed', 'returncode': 1, 'weights_sha256': 'a' * 64})
            self.assertTrue(check_run_status(stage, 'a' * 64))
            write_json(stage / 'run.json', {'status': 'passed', 'returncode': 0, 'weights_sha256': 'b' * 64})
            self.assertTrue(check_run_status(stage, 'a' * 64))
            self.assertFalse(check_run_status(stage, 'b' * 64))

    def test_stage_identity_is_required_when_supplied(self):
        from daci.verify import check_run_status
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            write_json(stage / 'run.json', {'status': 'passed', 'returncode': 0,
                                            'weights_sha256': 'a' * 64,
                                            'model': 'frcn', 'action': 'test', 'split': 'test'})
            self.assertFalse(check_run_status(stage, 'a' * 64, model='frcn', action='test', split='test'))
            self.assertTrue(check_run_status(stage, 'a' * 64, model='frcn', action='eval', split='val'))

    def test_native_log_must_agree_with_summary_metric(self):
        from daci.verify import native_log_matches
        log = 'mAP(0.50, 11point) = 30.00%\nTotal sample number: 84, average FPS: 3.2\n'
        self.assertFalse(native_log_matches(log, 91.11, 84))
        self.assertFalse(native_log_matches(log, 30, 83))
        self.assertTrue(native_log_matches(log, 30, 84))

    def test_configuration_record_must_have_complete_dependency_closure(self):
        from daci.verify import check_config_provenance
        from daci.common import ROOT, CONFIGS
        from daci.detection import config_files
        configs = {str(path): digest for path, digest in config_files(ROOT / 'configs' / CONFIGS['frcn']).items()}
        self.assertFalse(check_config_provenance(configs, 'frcn'))
        one = {key: value for key, value in configs.items() if key.endswith('runtime.yml')}
        self.assertTrue(check_config_provenance(one, 'frcn'))

    def test_cli_analysis_returns_failure_for_failed_reference(self):
        from daci.pipeline import main
        with tempfile.TemporaryDirectory() as tmp:
            result = {'certification': {'statistical_certification': {'all_layers_pass': True}},
                      'reference_comparison': {'passed': False, 'mismatches': ['example']}}
            with patch('daci.statistics.run_analysis', return_value=result):
                self.assertEqual(main(['analyse', '--output', tmp, '--reference', 'example.json']), 1)

    def test_no_results_cannot_pass_either_mode(self):
        from daci.verify import verify_results
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ('published', 'retrained'):
                result = verify_results(Path(tmp), mode)
                self.assertFalse(result['passed'])
                self.assertTrue(result['missing'])

    def test_modified_prediction_is_rejected(self):
        from daci.verify import check_prediction_integrity
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'predictions.json'
            meta = Path(tmp) / 'predictions.meta.json'
            write_json(path, {'one.jpg': []})
            write_json(meta, {'model': 'frcn', 'n_images': 1, 'limit': None,
                             'predictions_sha256': sha256(path),
                             'files': [{'path': 'one.jpg', 'sha256': 'x'}]})
            self.assertFalse(check_prediction_integrity(path, meta, 'frcn', 1))
            write_json(path, {'wrong.jpg': []})
            self.assertTrue(check_prediction_integrity(path, meta, 'frcn', 1))

    def test_matching_count_with_wrong_filenames_rejected(self):
        from daci.verify import check_prediction_integrity
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'predictions.json'
            meta = Path(tmp) / 'predictions.meta.json'
            write_json(path, {'wrong.jpg': []})
            write_json(meta, {'model': 'frcn', 'n_images': 1, 'limit': None,
                             'predictions_sha256': sha256(path),
                             'files': [{'path': 'one.jpg', 'sha256': 'x'}]})
            self.assertTrue(check_prediction_integrity(path, meta, 'frcn', 1))

    def test_nonfinite_metric_never_matches(self):
        from daci.verify import number_matches
        self.assertFalse(number_matches(float('nan'), 0.5, 0.1))
        self.assertFalse(number_matches(float('inf'), 0.5, 0.1))
        self.assertFalse(number_matches(True, 1.0, 0.1))
        self.assertTrue(number_matches(0.851458, 0.851, 0.0005))


if __name__ == '__main__':
    unittest.main()
