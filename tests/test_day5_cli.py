"""Small real optimizer integrations; encoder is an explicit unit-vector double."""
from argparse import Namespace
from contextlib import redirect_stderr
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('rank_cli_under_test', ROOT / 'scripts/train_ranker.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def fake_encoder(movies, model_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    features = {}
    for item in sorted(movies):
        vector = [0.0] * 384
        vector[item % 384] = 1.0
        features[item] = vector
    metadata = {'data_origin': 'original_synthetic_unit_vectors', 'encoder': 'test_double_not_bge'}
    cli.write_json(output_dir / 'test_features.json', {'features': features, 'metadata': metadata})
    return {'features': features, 'metadata': metadata}


class Day5CliTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT / 'data/processed'
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = TemporaryDirectory(prefix='day5-cli-test-', dir=parent)
        self.addCleanup(self.directory.cleanup)
        self.base = Path(self.directory.name)

    def arguments(self, name='output', validation_only=False):
        return Namespace(mode='synthetic', data_dir=ROOT / 'data/samples/synthetic-ranking-day5',
                         config=ROOT / 'configs/synthetic_day2.json',
                         train_config=ROOT / 'configs/synthetic_day5.json',
                         model_dir=self.base / 'not-read', output=self.base / name,
                         validation_only=validation_only)

    def run_fake(self, args):
        with patch.object(cli, 'encode_catalog', side_effect=fake_encoder), redirect_stderr(io.StringIO()):
            return cli.run(args)

    def test_full_pipeline_rebuild_and_selection(self):
        a, b = self.arguments('a'), self.arguments('b')
        calls = []
        evaluate = cli.evaluate_observed
        def observed(*args, **kwargs):
            calls.append(kwargs.get('phases', ('val', 'test')))
            return evaluate(*args, **kwargs)
        with patch.object(cli, 'evaluate_observed', side_effect=observed):
            first = self.run_fake(a)
        second = self.run_fake(b)
        self.assertEqual(first, second)
        self.assertEqual(calls, ([('val',)] * 5 + [('val', 'test')]) * 2)
        def files(folder):
            return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
        self.assertEqual(files(a.output), files(b.output))
        for kind in ('mlp', 'din'):
            result = first['models'][kind]
            self.assertEqual(result['selected_epoch'], cli.select_epoch(result['history']))
            self.assertNotEqual(result['initial_parameter_sha256'], result['selected_parameter_sha256'])
            self.assertTrue(result['metadata']['inference_only'])
            self.assertEqual(result['ranking']['protocol']['ks'], [10, 20, 50])
        # Aggregate summary has no learned weights, user maps, or prediction rows.
        encoded = json.dumps(first)
        for forbidden in ('"user_ids"', '"state_dict"', '"event_id"', '"logit"'):
            self.assertNotIn(forbidden, encoded)

    def test_validation_only_does_not_score_test(self):
        result = self.run_fake(self.arguments(validation_only=True))
        for model in result['models'].values():
            self.assertEqual(list(model['observed']['phases']), ['val'])
            self.assertEqual(list(model['ranking']['phases']), ['val'])
        self.assertEqual(list(result['popularity_ranking']['phases']), ['val'])
        self.assertFalse(list((self.base / 'output').rglob('predictions.test.jsonl')))

    def test_checkpoint_selection_ties_and_invalid_gauc(self):
        self.assertEqual(cli.select_epoch([{'epoch': 2, 'validation_gauc': .7},
                                           {'epoch': 1, 'validation_gauc': .7}]), 1)
        for value in (None, True, float('nan'), float('inf'), -1, 2):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cli.select_epoch([{'epoch': 1, 'validation_gauc': value}])
        with self.assertRaises(ValueError):
            cli.select_epoch([])
        with self.assertRaises(ValueError):
            cli.select_epoch([{'epoch': 1, 'validation_gauc': .5}] * 2)

    def test_reject_public_output_and_existing_evidence(self):
        args = self.arguments()
        args.output = ROOT / 'reports' / 'forbidden-day5-output'
        with self.assertRaisesRegex(ValueError, 'ignored data/processed'):
            self.run_fake(args)
        args = self.arguments()
        args.output.mkdir()
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.run_fake(args)

    def test_heldout_test_label_change_cannot_change_training_or_selection(self):
        first = self.run_fake(self.arguments('original'))
        dataset = cli.load_movielens(ROOT / 'data/samples/synthetic-ranking-day5')
        cutoff = cli.load_split_config(ROOT / 'configs/synthetic_day2.json').val_end
        changed = replace(dataset, ratings=tuple(replace(e, rating=1 if e.rating >= 4 else 5)
                                                if e.timestamp >= cutoff else e for e in dataset.ratings))
        with patch.object(cli, 'load_movielens', return_value=changed):
            second = self.run_fake(self.arguments('changed'))
        for kind in ('mlp', 'din'):
            for key in ('history', 'selected_epoch', 'selected_parameter_sha256', 'checkpoint_sha256'):
                self.assertEqual(first['models'][kind][key], second['models'][kind][key])

    def test_old_retrieval_fixture_with_no_two_class_users_fails_closed(self):
        args = self.arguments('undefined-gauc')
        args.data_dir = ROOT / 'data/samples/synthetic-ml1m'
        with self.assertRaisesRegex(ValueError, 'validation GAUC'):
            self.run_fake(args)
        self.assertFalse((args.output / 'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
