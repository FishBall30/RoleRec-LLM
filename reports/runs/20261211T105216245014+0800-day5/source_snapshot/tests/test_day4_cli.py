"""CLI evidence with synthetic frozen vectors; never load/download BGE here."""
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('content_cli_under_test', ROOT / 'scripts/train_content_retriever.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def fake_encoder(movies, model_dir, output_dir):
    """Original unit vectors, explicitly not pretrained semantic representations."""
    output_dir.mkdir(parents=True, exist_ok=False)
    features = {}
    for item in sorted(movies):
        row = [0.0] * 384
        row[item % 384] = 1.0
        features[item] = row
    metadata = {'data_origin': 'original_synthetic_test_vectors',
                'encoder': 'test_double_not_bge', 'dimension': 384}
    cli.write_json(output_dir / 'test_features.json',
                   {'features': features, 'metadata': metadata})
    return {'features': features, 'metadata': metadata}


class Day4CliTests(unittest.TestCase):
    def setUp(self):
        processed = ROOT / 'data/processed'
        processed.mkdir(parents=True, exist_ok=True)
        self.directory = TemporaryDirectory(prefix='day4-cli-test-', dir=processed)
        self.addCleanup(self.directory.cleanup)
        self.base = Path(self.directory.name)

    def arguments(self, name='output'):
        return Namespace(mode='synthetic', data_dir=ROOT / 'data/samples/synthetic-ml1m',
                         config=ROOT / 'configs/synthetic_day2.json',
                         train_config=ROOT / 'configs/synthetic_day4.json',
                         model_dir=self.base / 'never-read-model', output=self.base / name)

    def invoke(self, output, *arguments):
        return subprocess.run(
            [sys.executable, str(ROOT / 'scripts/train_content_retriever.py'),
             '--output', str(output), *map(str, arguments)],
            cwd=self.base, capture_output=True, text=True, encoding='utf-8', timeout=90)

    def run_with_fake_encoder(self, args):
        with patch.object(cli, 'encode_catalog', side_effect=fake_encoder), redirect_stderr(io.StringIO()):
            return cli.run(args)

    def test_configs_preserve_day3_hyperparameters(self):
        for mode in ('synthetic', 'movielens'):
            previous = json.loads((ROOT / f'configs/{mode}_day3.json').read_text(encoding='utf-8'))
            current = json.loads((ROOT / f'configs/{mode}_day4.json').read_text(encoding='utf-8'))
            self.assertEqual(current, previous)
            self.assertEqual(current['epochs'], 5)

    def test_real_small_training_reload_and_byte_rebuild_with_fake_encoder(self):
        first, second = self.arguments('first'), self.arguments('second')
        phases = []
        actual_evaluate = cli.evaluate_retriever

        def evaluate(*args, **kwargs):
            phases.append(kwargs.get('phases', ('val', 'test')))
            return actual_evaluate(*args, **kwargs)

        with patch.object(cli, 'evaluate_retriever', side_effect=evaluate):
            summary = self.run_with_fake_encoder(first)
        rebuilt = self.run_with_fake_encoder(second)
        self.assertEqual(phases, [('val',)] * 5 + [('val', 'test')])
        self.assertEqual(summary, rebuilt)
        first_bytes = {p.relative_to(first.output).as_posix(): p.read_bytes()
                       for p in first.output.rglob('*') if p.is_file()}
        self.assertEqual(first_bytes, {p.relative_to(second.output).as_posix(): p.read_bytes()
                                      for p in second.output.rglob('*') if p.is_file()})
        self.assertTrue(summary['is_model_training'])
        self.assertTrue(summary['frozen_features_unchanged_during_training'])
        self.assertNotEqual(summary['initial_parameter_sha256'], summary['final_parameter_sha256'])
        self.assertEqual(summary['selection']['selected_epoch'], 1)
        self.assertEqual(summary['selection']['test_evaluations_for_model_selection'], 0)
        self.assertEqual(summary['feature_coverage']['encoded_items'], 8)
        self.assertEqual(summary['feature_coverage']['val_cold_items_encoded'], 2)
        self.assertEqual(summary['feature_coverage']['test_cold_items_encoded'], 2)
        self.assertFalse(summary['model_scope']['text_encoder_finetuned'])
        self.assertEqual(summary['feature_metadata']['encoder'], 'test_double_not_bge')
        for phase in ('val', 'test'):
            self.assertEqual(summary['fallback_queries'][phase]['queries_without_target_content_features'], 0)
            self.assertEqual(summary['evaluation']['phases'][phase]['candidate_count'],
                             summary['popularity']['phases'][phase]['candidate_count'])
            fallback = summary['fallback_queries'][phase]
            self.assertEqual(fallback['artificial_cold_target_queries'],
                             fallback['artificial_cold_queries_scored_from_content']
                             + fallback['artificial_cold_queries_using_popularity'])
        with patch.object(cli, 'encode_catalog') as encoder:
            with self.assertRaisesRegex(ValueError, 'output already exists'):
                cli.run(first)
            encoder.assert_not_called()
        self.assertEqual(first_bytes, {p.relative_to(first.output).as_posix(): p.read_bytes()
                                      for p in first.output.rglob('*') if p.is_file()})

    def test_main_json_output_with_fake_encoder_and_explicit_paths(self):
        args = self.arguments()
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(cli, 'encode_catalog', side_effect=fake_encoder), redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.main(['--output', str(args.output), '--data-dir', str(args.data_dir),
                             '--config', str(args.config), '--train-config', str(args.train_config),
                             '--model-dir', str(args.model_dir)])
        self.assertEqual(code, 0, stderr.getvalue())
        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary['mode'], 'synthetic')
        self.assertEqual(summary, json.loads((args.output / 'summary.json').read_text(encoding='utf-8')))
        self.assertEqual(len(summary['history']), 5)

    def test_real_subprocess_protects_public_and_outside_paths(self):
        for mode in ('synthetic', 'movielens'):
            with self.subTest(mode=mode):
                output = ROOT / 'reports/runs' / ('must-not-write-day4-' + self.base.name + mode)
                result = self.invoke(output, '--mode', mode, '--data-dir', self.base / 'missing')
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('data/processed', result.stderr)
                self.assertFalse(output.exists())

    def test_subprocess_invalid_config_and_provenance_fail_without_output(self):
        bad = self.base / 'bad.json'
        bad.write_text('{"epochs":true}', encoding='utf-8')
        output = self.base / 'bad-config'
        result = self.invoke(output, '--train-config', bad)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(output.exists())
        output = self.base / 'bad-provenance'
        result = self.invoke(output, '--data-dir', self.base)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('synthetic fixture', result.stderr)
        self.assertFalse(output.exists())

    def test_movielens_pinning_rejects_synthetic_bytes(self):
        args = self.arguments()
        args.mode = 'movielens'
        with patch.object(cli, 'encode_catalog') as encoder:
            with self.assertRaisesRegex(ValueError, 'pinned manifest'):
                cli.run(args)
            encoder.assert_not_called()
        self.assertFalse(args.output.exists())

    def test_empty_validation_cannot_choose_checkpoint(self):
        args = self.arguments()
        dataset = cli.load_movielens(args.data_dir)
        split = cli.build_split(dataset, cli.load_config(args.config))
        with patch.object(cli, 'build_split', return_value=replace(split, val=())), patch.object(cli, 'encode_catalog') as encoder:
            with self.assertRaisesRegex(ValueError, 'no positive queries'):
                cli.run(args)
            encoder.assert_not_called()
        self.assertFalse(args.output.exists())

    def test_validation_selection_does_not_consult_test(self):
        rows = [{'epoch': 1, 'validation_recall_at_20': .1, 'test': .99},
                {'epoch': 2, 'validation_recall_at_20': .2, 'test': .01},
                {'epoch': 3, 'validation_recall_at_20': .2, 'test': .8}]
        self.assertEqual(cli.select_epoch(rows), 2)
        for invalid in ([], [{'epoch': 1, 'validation_recall_at_20': float('nan')}],
                        [{'epoch': 1, 'validation_recall_at_20': None}], rows + [rows[0]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                cli.select_epoch(invalid)

    def test_encoder_validation_rejects_missing_nonfinite_and_nonunit_features(self):
        movies = {1: object()}
        unit = [1.0] + [0.0] * 383
        valid = {'features': {1: unit}, 'metadata': {'scope': 'synthetic test'}}
        _, _, a, b = cli.validate_encoded(valid, movies)
        self.assertEqual(len(a), 64)
        self.assertEqual(len(b), 64)
        invalids = [
            {'features': {}, 'metadata': {}},
            {'features': {1: [0.0] * 384}, 'metadata': {}},
            {'features': {1: [float('nan')] + unit[1:]}, 'metadata': {}},
            {'features': {1: [True] + unit[1:]}, 'metadata': {}},
            {'features': {1: [10 ** 1000] + unit[1:]}, 'metadata': {}},
            {'features': {1: unit[:-1]}, 'metadata': {}},
            {'features': {1: unit}, 'metadata': {'bad': float('nan')}},
        ]
        for invalid in invalids:
            with self.subTest(invalid_kind=str(invalid)[:45]), self.assertRaises(ValueError):
                cli.validate_encoded(invalid, movies)

    def test_encoder_failure_keeps_partial_evidence_without_success_summary(self):
        args = self.arguments()
        with patch.object(cli, 'encode_catalog', side_effect=ValueError('model hash mismatch')):
            with self.assertRaisesRegex(ValueError, 'model hash mismatch'):
                cli.run(args)
        self.assertTrue((args.output / 'split').exists())
        self.assertFalse((args.output / 'summary.json').exists())

    def test_input_mutation_is_reported_instead_of_success(self):
        args = self.arguments()
        private_config = self.base / 'training.json'
        private_config.write_bytes(args.train_config.read_bytes())
        args.train_config = private_config

        def encode_and_mutate(movies, model_dir, output_dir):
            result = fake_encoder(movies, model_dir, output_dir)
            private_config.write_text(private_config.read_text(encoding='utf-8') + '\n', encoding='utf-8')
            return result

        with patch.object(cli, 'encode_catalog', side_effect=encode_and_mutate), redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'inputs changed'):
                cli.run(args)
        self.assertFalse((args.output / 'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
