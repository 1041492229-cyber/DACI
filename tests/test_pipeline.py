import json
import contextlib
import io
import tempfile
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path


class AssetPreparationTests(unittest.TestCase):
    def test_legacy_gbk_zip_names_are_decoded_before_extraction(self):
        from daci.assets import extract_archive
        class LegacyGBKInfo(zipfile.ZipInfo):
            def _encodeFilenameFlags(self):
                return self.filename.encode('gbk'), self.flag_bits & ~0x800
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'data.zip'
            name = 'dataset/manchu/hetuala\uff08laochengchaoxian)_country/1.jpg'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr(LegacyGBKInfo(name), b'image')
            extract_archive(archive, root / 'data', 'dataset', legacy_encoding='gbk')
            self.assertEqual((root / 'data' / name.removeprefix('dataset/manchu/')).read_bytes(), b'image')

    def test_dataset_class_counts_use_only_fixed_split_annotations(self):
        from daci.assets import dataset_class_counts
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ('train', 'val', 'test'):
                (root / (split + '.jpg')).write_bytes(b'image')
                (root / (split + '.xml')).write_text('<annotation><object><name>gable roof</name></object></annotation>')
                (root / (split + '_list.txt')).write_text(split + '.jpg ' + split + '.xml')
            (root / 'unused.xml').write_text('<annotation><object><name>bad unused label</name></object></annotation>')
            result = dataset_class_counts(root)
            self.assertEqual(result['total_objects'], 3)
            self.assertEqual(result['classes']['gable roof'], 3)
            self.assertEqual(result['splits']['test']['gable roof'], 1)

    def test_rejects_traversal_before_extracting_any_file(self):
        from daci.assets import extract_archive
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'bad.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('faster_rcnn/model.pdparams', b'ok')
                z.writestr('../outside.txt', b'no')
            with self.assertRaises(ValueError):
                extract_archive(archive, root / 'models', 'models')
            self.assertFalse((root / 'outside.txt').exists())
            self.assertFalse((root / 'models/faster_rcnn/model.pdparams').exists())

    def test_model_archive_without_parent_gets_correct_layout(self):
        from daci.assets import extract_archive
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'weights.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('faster_rcnn/best_model/model.pdparams', b'weight')
            extract_archive(archive, root / 'models', 'models')
            self.assertEqual((root / 'models/faster_rcnn/best_model/model.pdparams').read_bytes(), b'weight')

    def test_dataset_archive_strips_dataset_manchu_prefix(self):
        from daci.assets import extract_archive
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'data.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('dataset/manchu/test_list.txt', b'fixed split')
            extract_archive(archive, root / 'data', 'dataset')
            self.assertEqual((root / 'data/test_list.txt').read_bytes(), b'fixed split')

    def test_existing_different_file_is_not_overwritten(self):
        from daci.assets import extract_archive
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'data').mkdir()
            (root / 'data/test_list.txt').write_text('mine')
            archive = root / 'data.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('dataset/manchu/test_list.txt', b'changed')
            with self.assertRaises(FileExistsError):
                extract_archive(archive, root / 'data', 'dataset')
            self.assertEqual((root / 'data/test_list.txt').read_text(), 'mine')


class ExperimentPlanTests(unittest.TestCase):
    def test_test_run_record_binds_fixed_test_split(self):
        import daci.pipeline as pipeline
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / 'dataset'
            dataset.mkdir()
            (dataset / 'test_list.txt').write_text('test.jpg test.xml\n', encoding='utf-8')
            weights = root / 'weights.pdparams'
            weights.write_bytes(b'weights')
            captured = []
            args = SimpleNamespace(command='test', model='frcn', weights=None,
                                   models=root, pretrain_weights=None, resume=None,
                                   dry_run=True, dataset=dataset, output=root / 'run',
                                   device='cpu', split='val', infer_dir=None,
                                   seed=42, smoke=False, epochs=None)
            with patch.object(pipeline, 'resolve_weights', return_value=weights), \
                 patch.object(pipeline, 'run_logged', side_effect=lambda command, stage, record, dry_run, validate=None: captured.append(record)):
                pipeline.run_models(args)
            self.assertEqual(captured[0]['split'], 'test')
            self.assertEqual(captured[0]['split_sha256'], pipeline.sha256(dataset / 'test_list.txt'))

    def test_training_always_evaluates_and_keeps_split_fixed(self):
        from daci.pipeline import native_command
        cmd = native_command('train', 'ppyoloe', Path('data').resolve(), Path('run').resolve(), 'gpu', seed=42)
        self.assertIn('--eval', cmd)
        self.assertIn('--seed', cmd)
        self.assertIn('42', cmd)
        self.assertIn('snapshot_epoch=1', cmd)
        self.assertIn('EvalDataset.anno_path=val_list.txt', cmd)
        self.assertFalse(any('test_list' in x for x in cmd))

    def test_training_accepts_local_initializer_override(self):
        from daci.pipeline import native_command
        initializer = Path('local cache') / 'ResNet50_vd_pretrained.pdparams'
        cmd = native_command('train', 'frcn', Path('data').resolve(), Path('run').resolve(), 'cpu',
                             pretrain_weights=initializer)
        self.assertIn('pretrain_weights=' + json.dumps(initializer.resolve().as_posix()), cmd)

    def test_local_initializer_requires_single_model(self):
        from daci.pipeline import main
        with tempfile.TemporaryDirectory() as tmp:
            initializer = Path(tmp) / 'init.pdparams'
            initializer.write_bytes(b'fixture')
            output = io.StringIO()
            with contextlib.redirect_stderr(output), self.assertRaises(SystemExit):
                main(['train', '--model', 'all', '--pretrain-weights', str(initializer)])
            self.assertIn('--pretrain-weights requires a single --model', output.getvalue())

    def test_model_resolver_uses_downloaded_or_retrained_layout(self):
        from daci.common import resolve_weights
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            published = root / 'faster_rcnn/best_model/model.pdparams'
            published.parent.mkdir(parents=True)
            published.write_bytes(b'published')
            self.assertEqual(resolve_weights('frcn', root), published.resolve())
            trained = root / 'rtdetr/best_model.pdparams'
            trained.parent.mkdir(parents=True)
            trained.write_bytes(b'trained')
            self.assertEqual(resolve_weights('rtdetr', root), trained.resolve())

    def test_verification_does_not_accept_missing_results(self):
        from daci.verify import verify_results
        with tempfile.TemporaryDirectory() as tmp:
            report = verify_results(Path(tmp))
            self.assertFalse(report['passed'])
            self.assertTrue(report['missing'])


if __name__ == '__main__':
    unittest.main()
