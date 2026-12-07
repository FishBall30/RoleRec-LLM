"""Train an ID two-tower model; select on validation, then evaluate test once."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rolerec.data import load_movielens
from rolerec.split import build_split, load_config, write_split_manifest
from rolerec.evaluation import evaluate_popularity
from rolerec.retrieval import evaluate_retriever
from rolerec.two_tower import Trainer, load, load_train_config


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def select_epoch(rows):
    """Max validation Recall@20, then earliest epoch; never consult test."""
    if not rows:
        raise ValueError('no validation checkpoints')
    return max(rows, key=lambda row: (row['validation_recall_at_20'], -row['epoch']))['epoch']


def run(args):
    if args.output.exists():
        raise ValueError('output already exists; choose a new directory')
    config = load_config(args.config)
    training = load_train_config(args.train_config)
    if 20 not in config.ks:
        raise ValueError('checkpoint selection requires Recall@20 in split ks')
    paths = {'split_config': args.config, 'train_config': args.train_config,
             'ratings.dat': args.data_dir / 'ratings.dat', 'movies.dat': args.data_dir / 'movies.dat'}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    if args.mode == 'movielens':
        pinned = json.loads((ROOT / 'data/manifests/movielens-1m.json').read_text(encoding='utf-8'))
        if any(hashes[name] != pinned['files'][name]['sha256'] for name in ('ratings.dat', 'movies.dat')):
            raise ValueError('MovieLens inputs differ from pinned manifest')
    dataset = load_movielens(args.data_dir)
    split = build_split(dataset, config)
    if not any(e.rating >= config.positive_threshold for e in split.val):
        raise ValueError('validation has no positive queries; cannot select a checkpoint')
    trainer = Trainer(split.train, config.positive_threshold, training)
    initial_hash = trainer.parameter_hash()
    args.output.mkdir(parents=True, exist_ok=False)
    split_record = write_split_manifest(args.output / 'split', dataset, split, config)
    if not split_record['accounting_balanced'] or not all(split_record['checks'].values()):
        raise ValueError('split invariants failed')
    # The training object cannot access validation/test labels. The caller selects checkpoints.
    history = []
    best_recall = -1.0
    for epoch in range(1, training.epochs + 1):
        stats = trainer.train_epoch()
        validation = evaluate_retriever(split, dataset.movies, config, trainer,
                                       args.output / f'validation-epoch-{epoch}', phases=('val',),
                                       write_predictions=False)
        recall = validation['phases']['val']['slices']['all']['metrics']['recall@20']
        row = {'epoch': epoch, 'training': stats, 'validation_recall_at_20': recall,
               'validation': validation['phases']['val']}
        history.append(row)
        # Keep only improving checkpoints, with unique paths and deterministic tie handling.
        if recall > best_recall:
            trainer.save(args.output / f'checkpoint-epoch-{epoch}.json')
            best_recall = recall
        write_json(args.output / f'epoch-{epoch}.json', row)
        print(json.dumps({'progress': 'epoch_finished', 'epoch': epoch,
                          'validation_recall_at_20': recall, 'training': stats}), file=sys.stderr, flush=True)
    selected_epoch = select_epoch(history)
    checkpoint = args.output / f'checkpoint-epoch-{selected_epoch}.json'
    selected = load(checkpoint)
    if initial_hash == trainer.parameter_hash():
        raise ValueError('training did not change parameters')
    if initial_hash == selected.parameter_hash():
        raise ValueError('selected checkpoint is still untrained; retain this failed run')
    # Test labels are consumed only after epoch selection. Loading is part of the evaluated path.
    evaluation = evaluate_retriever(split, dataset.movies, config, selected, args.output / 'evaluation')
    baseline = evaluate_popularity(split, dataset.movies, config, args.output / 'popularity')
    train_positive_users = {e.user_id for e in split.train if e.rating >= config.positive_threshold}
    train_positive_items = {e.item_id for e in split.train if e.rating >= config.positive_threshold}
    fallback = {}
    for phase in ('val', 'test'):
        events = [e for e in getattr(split, phase) if e.rating >= config.positive_threshold]
        fallback[phase] = {'queries_without_user_embedding': sum(e.user_id not in train_positive_users for e in events),
                           'queries_without_target_embedding': sum(e.item_id not in train_positive_items for e in events)}
        if evaluation['phases'][phase]['query_count'] != baseline['phases'][phase]['query_count']:
            raise ValueError('model and baseline query counts differ')
    after = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    if hashes != after:
        raise ValueError('inputs changed during training')
    summary = {'schema_version': 1, 'mode': args.mode, 'is_model_training': True,
               'input_sha256': hashes, 'input_unchanged_during_run': True,
               'config': asdict(config), 'train_config': asdict(training), 'split': split_record,
               'training_metadata': trainer.metadata(), 'initial_parameter_sha256': initial_hash,
               'final_parameter_sha256': trainer.parameter_hash(), 'history': history,
               'selection': {'metric': 'validation Recall@20', 'tie_break': 'earliest_epoch',
                             'selected_epoch': selected_epoch, 'test_evaluations_for_model_selection': 0,
                             'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                             'selected_parameter_sha256': selected.parameter_hash()},
               'fallback_queries': fallback, 'evaluation': evaluation, 'popularity': baseline,
               'limitations': ['One seed and one fixed training configuration; no significance claim.',
                               'Ratings are preference proxies, not clicks or conversations.',
                               'Static catalog, artificial cold-item holdouts, frozen training history.',
                               'No LLM, text encoder, LogQ, ANN, DIN, PLE or online experiment.']}
    write_json(args.output / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic', 'movielens'), default='synthetic')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--train-config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.data_dir = (args.data_dir or ROOT / ('data/samples/synthetic-ml1m' if args.mode == 'synthetic' else 'data/raw/ml-1m')).resolve()
    args.config = (args.config or ROOT / f'configs/{args.mode}_day2.json').resolve()
    args.train_config = (args.train_config or ROOT / f'configs/{args.mode}_day3.json').resolve()
    try:
        if args.mode == 'movielens' and not args.output.is_relative_to((ROOT / 'data/processed').resolve()):
            raise ValueError('MovieLens user-level output must be inside ignored data/processed')
        if args.mode == 'synthetic':
            provenance = args.data_dir / 'provenance.json'
            if (args.data_dir.is_relative_to((ROOT / 'data/raw').resolve()) or not provenance.is_file()
                    or json.loads(provenance.read_text(encoding='utf-8')).get('data_origin') != 'synthetic'):
                raise ValueError('synthetic mode requires an explicitly synthetic fixture outside data/raw')
        print(json.dumps(run(args), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, RuntimeError, FloatingPointError) as exc:
        print(f'training failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
