import ast
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from daci import pipeline
from daci.common import read_json, sha256, write_json


def resume_fixture(root, model):
    # The CLI canonicalizes paths, including Windows 8.3 aliases, before dispatch.
    root = root.resolve()
    checkpoint = root / 'checkpoints' / model / 'model_final'
    checkpoint.parent.mkdir(parents=True)
    for name in ('model_final.pdparams', 'model_final.pdopt', 'model_final.pdema',
                 'best_model.pdparams', 'best_model.pdstates'):
        (checkpoint.parent / name).write_bytes(name.encode())
    write_json(root / 'training' / model / 'run.json', {'model': model, 'seed': 42})
    return SimpleNamespace(model=model, weights=None, resume=checkpoint, dry_run=False,
                           dataset=root / 'data', output=root, command='train',
                           epochs=3, smoke=False, seed=42, device='cpu')


class ResumeTests(unittest.TestCase):
    def test_ema_resume_requires_live_parameter_companion(self):
        for model in ('ppyoloe', 'rtdetr'):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                args = resume_fixture(Path(tmp), model)
                args.resume.with_suffix('.pdema').unlink()
                with patch('daci.assets.check_dataset', return_value={'passed': True}), patch.object(pipeline, 'run_logged'):
                    with self.assertRaisesRegex(ValueError, 'pdema'):
                        pipeline.run_models(args)

    def test_resume_records_input_hashes_before_checkpoint_is_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = resume_fixture(root, 'ppyoloe')
            before = sha256(args.resume.with_suffix('.pdparams'))
            parent = root / 'training/ppyoloe/run.json'
            parent_hash = sha256(parent)
            command = [sys.executable, '-c', 'from pathlib import Path; Path(' + repr(str(args.resume.with_suffix('.pdparams'))) + ').write_bytes(b"updated")']
            with patch('daci.assets.check_dataset', return_value={'passed': True}), patch.object(pipeline, 'native_command', return_value=command):
                pipeline.run_models(args)
            report_path = next((root / 'training/ppyoloe').glob('resume-*/run.json'))
            report = read_json(report_path)
            self.assertIn('resume_inputs', report)
            self.assertEqual(report['resume_inputs']['model_final.pdparams'], before)
            self.assertNotEqual(before, sha256(args.resume.with_suffix('.pdparams')))
            self.assertEqual(report['originating_run']['sha256'], parent_hash)
            self.assertEqual(report['resume_inputs']['model_final.pdema'], sha256(args.resume.with_suffix('.pdema')))

    def test_training_output_manifest_includes_ema_companion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = resume_fixture(root, 'rtdetr')
            with patch('daci.assets.check_dataset', return_value={'passed': True}), patch.object(pipeline, 'native_command', return_value=[sys.executable, '-c', 'print("fixture")']):
                pipeline.run_models(args)
            report = read_json(next((root / 'training/rtdetr').glob('resume-*/checkpoints.json')))
            self.assertIn('model_final.pdema', report)

    def test_native_resume_rejects_already_completed_epoch_limit(self):
        path = Path(__file__).resolve().parents[1] / 'tools/train.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
        branch = next(node for node in run.body if isinstance(node, ast.If) and 'FLAGS.resume' in ast.unparse(node.test))
        code = compile(ast.Module(body=[branch], type_ignores=[]), str(path), 'exec')
        scope = {'FLAGS': SimpleNamespace(resume='fixture'),
                 'trainer': SimpleNamespace(start_epoch=2, resume_weights=lambda path: None),
                 'cfg': SimpleNamespace(epoch=2, save_dir='unused'),
                 'os': SimpleNamespace(path=SimpleNamespace(join=lambda *args: 'unused', isfile=lambda path: False))}
        with self.assertRaisesRegex(ValueError, 'already completed'):
            exec(code, scope)
        scope['cfg'].epoch = 3
        exec(code, scope)

    def test_restore_best_score_uses_the_trainers_callback_list(self):
        path = Path(__file__).resolve().parents[1] / 'tools/train.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
        loop = next(node for node in ast.walk(run) if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == 'callback')
        class Checkpointer:
            best_ap = -1000.
        checkpoint = Checkpointer()
        logger = SimpleNamespace()
        scope = {'trainer': SimpleNamespace(_callbacks=[logger, checkpoint]),
                 'Checkpointer': Checkpointer, 'paddle': SimpleNamespace(load=lambda path: {'metric': .9131}),
                 'best_state': 'unused-fixture'}
        exec(compile(ast.Module(body=[loop], type_ignores=[]), str(path), 'exec'), scope)
        self.assertEqual(checkpoint.best_ap, .9131)
        self.assertFalse(hasattr(logger, 'best_ap'))


if __name__ == '__main__':
    unittest.main()
