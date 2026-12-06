"""Integration boundaries and deterministic synthetic training, never a network call."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Day3CliTests(unittest.TestCase):
    def invoke(self, output, *arguments):
        return subprocess.run([sys.executable, str(ROOT / 'scripts/train_retriever.py'), '--output', str(output),
                               *map(str, arguments)], cwd=output.parent, capture_output=True,
                              text=True, encoding='utf-8', timeout=90)

    def test_training_rebuild_reload_and_no_overwrite(self):
        with TemporaryDirectory() as directory:
            first, second = Path(directory) / 'first', Path(directory) / 'second'
            a, b = self.invoke(first), self.invoke(second)
            self.assertEqual(a.returncode, 0, a.stderr)
            self.assertEqual(b.returncode, 0, b.stderr)
            before = {p.relative_to(first).as_posix(): p.read_bytes() for p in first.rglob('*') if p.is_file()}
            self.assertEqual(before, {p.relative_to(second).as_posix(): p.read_bytes() for p in second.rglob('*') if p.is_file()})
            summary = json.loads(a.stdout)
            self.assertTrue(summary['is_model_training'])
            self.assertNotEqual(summary['initial_parameter_sha256'], summary['final_parameter_sha256'])
            self.assertEqual(summary['selection']['test_evaluations_for_model_selection'], 0)
            self.assertEqual(summary['selection']['selected_epoch'], 1)  # K=20 exceeds tiny catalog: tie -> earliest.
            for phase in ('val', 'test'):
                self.assertEqual(summary['evaluation']['phases'][phase]['query_count'], summary['popularity']['phases'][phase]['query_count'])
            repeated = self.invoke(first)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn('output already exists', repeated.stderr)
            self.assertEqual(before, {p.relative_to(first).as_posix(): p.read_bytes() for p in first.rglob('*') if p.is_file()})

    def test_real_data_cannot_be_published_and_config_rejected(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'must-not-exist'
            rejected = self.invoke(output, '--mode', 'movielens', '--data-dir', Path(directory) / 'missing')
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('data/processed', rejected.stderr)
            self.assertFalse(output.exists())
            bad = Path(directory) / 'bad.json'
            bad.write_text('{"epochs": true}', encoding='utf-8')
            rejected = self.invoke(output, '--train-config', bad)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertFalse(output.exists())

    def test_selection_uses_validation_and_earliest_tie(self):
        spec = importlib.util.spec_from_file_location('day3_cli', ROOT / 'scripts/train_retriever.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rows = [{'epoch': 1, 'validation_recall_at_20': .1, 'test': .99},
                {'epoch': 2, 'validation_recall_at_20': .2, 'test': .01},
                {'epoch': 3, 'validation_recall_at_20': .2, 'test': .8}]
        self.assertEqual(module.select_epoch(rows), 2)
        with self.assertRaises(ValueError):
            module.select_epoch([])


if __name__ == '__main__':
    unittest.main()
