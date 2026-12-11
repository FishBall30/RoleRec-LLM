"""Train mean-pooling MLP and simplified DIN on observed rating preferences.

Features are frozen BGE catalog text; all user-level artifacts stay local.
Only validation GAUC selects each earliest-best checkpoint. Test is scored
after selection, never supplied to the trainer or selection function.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rolerec.data import load_movielens
from rolerec.split import build_split, load_config as load_split_config, write_split_manifest
from rolerec.content_features import encode_catalog
from rolerec.ranking import RankerTrainer, load_config, load_ranker
from rolerec.ranking_metrics import evaluate_observed
from rolerec.retrieval import evaluate_retriever, PopularityScorer
from train_content_retriever import validate_encoded, write_json, _check_paths


def select_epoch(rows):
    """Finite validation GAUC only; ties choose the earliest epoch."""
    if not rows:
        raise ValueError('no validation checkpoints')
    epochs = set()
    for row in rows:
        epoch, metric = row['epoch'], row['validation_gauc']
        if type(epoch) is not int or epoch < 1 or epoch in epochs:
            raise ValueError('invalid or duplicate checkpoint epoch')
        if type(metric) not in (int, float) or not math.isfinite(metric) or not 0 <= metric <= 1:
            raise ValueError('validation GAUC must be finite in [0,1]; require eligible users')
        epochs.add(epoch)
    return max(rows, key=lambda row: (row['validation_gauc'], -row['epoch']))['epoch']


def run(args):
    _check_paths(args)
    config = load_split_config(args.config)
    training = load_config(args.train_config)
    # Keep the historical candidate/filter protocol; add K=10 explicitly.
    ranking_config = replace(config, ks=(10, 20, 50))
    paths = {'split_config': args.config, 'train_config': args.train_config,
             'ratings.dat': args.data_dir / 'ratings.dat', 'movies.dat': args.data_dir / 'movies.dat'}
    paths['dataset_manifest' if args.mode == 'movielens' else 'synthetic_provenance'] = (
        ROOT / 'data/manifests/movielens-1m.json' if args.mode == 'movielens' else args.data_dir / 'provenance.json')
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    if args.mode == 'movielens':
        pinned = json.loads(paths['dataset_manifest'].read_text(encoding='utf-8'))
        if any(hashes[name] != pinned['files'][name]['sha256'] for name in ('ratings.dat', 'movies.dat')):
            raise ValueError('MovieLens inputs differ from pinned manifest')
    dataset = load_movielens(args.data_dir)
    split = build_split(dataset, config)
    args.output.mkdir(parents=True, exist_ok=False)
    split_record = write_split_manifest(args.output / 'split', dataset, split, config)
    if not split_record['accounting_balanced'] or not all(split_record['checks'].values()):
        raise ValueError('split invariants failed')
    encoded = encode_catalog(dataset.movies, args.model_dir, args.output / 'features')
    features, feature_metadata, feature_sha, metadata_sha = validate_encoded(encoded, dataset.movies)
    phases = ('val',) if args.validation_only else ('val', 'test')
    summary = {
        'schema_version': 1, 'mode': args.mode, 'is_model_training': True,
        'stage': 'development_validation_only' if args.validation_only else 'selected_checkpoint_evaluation',
        'input_sha256': hashes, 'split_config': asdict(config), 'ranking_ks': list(ranking_config.ks),
        'train_config': asdict(training), 'split': split_record,
        'feature_metadata': feature_metadata, 'feature_sha256': feature_sha,
        'checkpoint_selection': {'metric': 'validation_observed_rating_gauc',
                                 'direction': 'max', 'tie_break': 'earliest_epoch',
                                 'test_used_for_selection': False},
        'models': {},
        'limitations': [
            'Ratings >=4 versus observed ratings 1-3; not click, conversation depth or retention labels.',
            'Simplified DIN local activation only; no Dice or mini-batch-aware regularization.',
            'Mean-pooling MLP and DIN share data/budget, but have different parameter counts.',
            'Full-catalog scoring is not a deployed recall-topN-ranking pipeline or latency benchmark.',
            'Historical test results were inspected on prior days; not a pristine unseen benchmark.',
            'One seed; no statistical significance or universal improvement claim.',
        ],
    }
    for kind in ('mlp', 'din'):
        folder = args.output / kind
        folder.mkdir()
        trainer = RankerTrainer(split.train, features, training, model_kind=kind,
                                positive_threshold=config.positive_threshold)
        initial_hash = trainer.parameter_hash()
        history, best_gauc = [], -1.0
        for epoch in range(1, training.epochs + 1):
            stats = trainer.train_epoch()
            validation = evaluate_observed(split, dataset.movies, config, trainer,
                folder / f'validation-epoch-{epoch}', phases=('val',), write_predictions=False)
            metric = validation['phases']['val']['slices']['all']['metrics']['gauc']
            row = {'epoch': epoch, 'training': stats, 'validation_gauc': metric,
                   'validation': validation['phases']['val']}
            select_epoch([row])
            history.append(row)
            if metric > best_gauc:
                trainer.save(folder / f'checkpoint-epoch-{epoch}.json')
                best_gauc = metric
            write_json(folder / f'epoch-{epoch}.json', row)
            print(json.dumps({'progress': 'epoch_finished', 'model': kind, 'epoch': epoch,
                              'validation_gauc': metric, 'training': stats}, allow_nan=False),
                  file=sys.stderr, flush=True)
        selected_epoch = select_epoch(history)
        checkpoint = folder / f'checkpoint-epoch-{selected_epoch}.json'
        selected = load_ranker(checkpoint, split.train, features)
        if initial_hash in (trainer.parameter_hash(), selected.parameter_hash()):
            raise ValueError('training or selected checkpoint has unchanged initial parameters')
        observed = evaluate_observed(split, dataset.movies, config, selected,
                                     folder / 'observed', phases=phases)
        ranking = evaluate_retriever(split, dataset.movies, ranking_config, selected,
                                     folder / 'ranking', phases=phases)
        summary['models'][kind] = {
            'initial_parameter_sha256': initial_hash, 'final_parameter_sha256': trainer.parameter_hash(),
            'selected_parameter_sha256': selected.parameter_hash(), 'selected_epoch': selected_epoch,
            'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'checkpoint_path': checkpoint.relative_to(args.output).as_posix(),
            'metadata': selected.metadata(), 'history': history,
            'observed': observed, 'ranking': ranking,
        }
        del trainer, selected
    summary['popularity_ranking'] = evaluate_retriever(split, dataset.movies, ranking_config,
        PopularityScorer(split.train, config.positive_threshold), args.output / 'popularity', phases=phases)
    if hashes != {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}:
        raise ValueError('input files changed during processing')
    if validate_encoded(encoded, dataset.movies)[2:] != (feature_sha, metadata_sha):
        raise ValueError('frozen BGE features changed during training')
    summary['input_unchanged_during_run'] = True
    write_json(args.output / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic', 'movielens'), default='synthetic')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--train-config', type=Path)
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'artifacts/models/bge-small-en-v1.5')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--validation-only', action='store_true', help='Do not score test during development.')
    args = parser.parse_args()
    args.data_dir = (args.data_dir or ROOT / ('data/samples/synthetic-ranking-day5' if args.mode == 'synthetic'
                                          else 'data/raw/ml-1m')).resolve()
    args.config = (args.config or ROOT / f'configs/{args.mode}_day2.json').resolve()
    args.train_config = (args.train_config or ROOT / f'configs/{args.mode}_day5.json').resolve()
    args.output = args.output.resolve()
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        print(f'ranking failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
