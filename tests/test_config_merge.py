"""Test tagged YAML override semantics without requiring Paddle in CPU CI."""

import ast
import collections.abc
from pathlib import Path
from types import SimpleNamespace
import unittest


def merge_function():
    source = Path(__file__).resolve().parents[1] / 'ppdet/core/workspace.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'dict_merge')
    scope = {'collectionsAbc': collections.abc}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
    return scope['dict_merge']


class TaggedOverrideTests(unittest.TestCase):
    def test_dataset_path_override_retains_tagged_type(self):
        merge = merge_function()
        dataset = SimpleNamespace(dataset_dir='old', anno_path='val_list.txt', sample_num=-1)
        config = {'EvalDataset': dataset}
        merge(config, {'EvalDataset': {'dataset_dir': 'new path', 'sample_num': 4}})
        self.assertIs(config['EvalDataset'], dataset)
        self.assertEqual(dataset.dataset_dir, 'new path')
        self.assertEqual(dataset.anno_path, 'val_list.txt')
        self.assertEqual(dataset.sample_num, 4)

    def test_plain_mapping_merge_and_explicit_type_replacement_unchanged(self):
        merge = merge_function()
        config = {'Reader': {'a': 1, 'b': 2}, 'Dataset': SimpleNamespace(path='old')}
        merge(config, {'Reader': {'a': 3}, 'Dataset': {'name': 'DifferentDataset'}})
        self.assertEqual(config['Reader'], {'a': 3, 'b': 2})
        self.assertEqual(config['Dataset'], {'name': 'DifferentDataset'})


if __name__ == '__main__':
    unittest.main()
