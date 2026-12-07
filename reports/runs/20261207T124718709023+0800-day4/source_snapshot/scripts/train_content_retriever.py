"""Train an ID/content retriever using frozen catalog text features on CPU.

Only training interactions reach the trainer. Validation chooses the earliest
best checkpoint; test is evaluated once after loading that frozen selection.
All outputs, including synthetic feature/checkpoint files, stay in data/processed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rolerec.data import load_movielens
from rolerec.split import build_split, load_config, write_split_manifest
from rolerec.evaluation import evaluate_popularity
from rolerec.retrieval import evaluate_retriever
from rolerec.two_tower import load_train_config
from rolerec.content_features import encode_catalog
from rolerec.content_two_tower import ContentTrainer, load


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def select_epoch(rows):
    """Use finite validation Recall@20 only; resolve ties by earliest epoch."""
    if not rows:
        raise ValueError('no validation checkpoints')
    epochs = set()
    for row in rows:
        epoch, recall = row['epoch'], row['validation_recall_at_20']
        if type(epoch) is not int or epoch < 1 or epoch in epochs:
            raise ValueError('invalid or duplicate checkpoint epoch')
        if type(recall) not in (int, float) or not math.isfinite(recall) or not 0 <= recall <= 1:
            raise ValueError('validation Recall@20 must be finite and in [0,1]')
        epochs.add(epoch)
    return max(rows, key=lambda row: (row['validation_recall_at_20'], -row['epoch']))['epoch']


def validate_encoded(encoded, movies):
    """Reject incomplete, nonfinite or unnormalized frozen BGE features."""
    if type(encoded) is not dict or set(encoded) != {'features', 'metadata'}:
        raise ValueError('encoder must return features and metadata')
    features, metadata = encoded['features'], encoded['metadata']
    if (type(features) is not dict or set(features) != set(movies)
            or any(type(item) is not int or item <= 0 for item in features)):
        raise ValueError('encoded features must cover exactly the catalog item IDs')
    if type(metadata) is not dict:
        raise ValueError('feature metadata must be a JSON object')
    # The content trainer supports other dimensions; this CLI fixes the BGE profile.
    for values in features.values():
        if type(values) is not list or len(values) != 384:
            raise ValueError('BGE profile requires 384-dimensional feature lists')
        if any(type(value) not in (int, float) or abs(value) > 1.0001 or not math.isfinite(value)
               for value in values):
            raise ValueError('encoded feature values must be finite normalized components excluding bool')
        squared_norm = math.fsum(float(value) ** 2 for value in values)
        if not math.isfinite(squared_norm) or abs(math.sqrt(squared_norm) - 1.0) > 1e-4:
            raise ValueError('encoded catalog features must be L2 normalized')
    metadata_sha = digest(metadata)
    feature_sha = digest([[item, features[item]] for item in sorted(features)])
    return features, metadata, feature_sha, metadata_sha


def _check_paths(args):
    output = args.output.resolve()
    allowed = (ROOT / 'data/processed').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError('all content training outputs must be inside ignored data/processed')
    if output.exists():
        raise ValueError('output already exists; choose a new directory')
    if args.mode == 'synthetic':
        provenance = args.data_dir / 'provenance.json'
        if (args.data_dir.resolve().is_relative_to((ROOT / 'data/raw').resolve())
                or not provenance.is_file()
                or json.loads(provenance.read_text(encoding='utf-8')).get('data_origin') != 'synthetic'):
            raise ValueError('synthetic mode requires an explicitly synthetic fixture outside data/raw')


def run(args):
    _check_paths(args)
    config = load_config(args.config)
    training = load_train_config(args.train_config)
    if 20 not in config.ks:
        raise ValueError('checkpoint selection requires Recall@20 in split ks')
    paths = {'split_config': args.config, 'train_config': args.train_config,
             'ratings.dat': args.data_dir / 'ratings.dat', 'movies.dat': args.data_dir / 'movies.dat'}
    if args.mode == 'movielens':
        paths['dataset_manifest'] = ROOT / 'data/manifests/movielens-1m.json'
    else:
        paths['synthetic_provenance'] = args.data_dir / 'provenance.json'
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    if args.mode == 'movielens':
        pinned = json.loads(paths['dataset_manifest'].read_text(encoding='utf-8'))
        if any(hashes[name] != pinned['files'][name]['sha256'] for name in ('ratings.dat', 'movies.dat')):
            raise ValueError('MovieLens inputs differ from pinned manifest')
    dataset = load_movielens(args.data_dir)
    split = build_split(dataset, config)
    if not any(event.rating >= config.positive_threshold for event in split.val):
        raise ValueError('validation has no positive queries; cannot select a checkpoint')
    args.output.mkdir(parents=True, exist_ok=False)
    split_record = write_split_manifest(args.output / 'split', dataset, split, config)
    if not split_record['accounting_balanced'] or not all(split_record['checks'].values()):
        raise ValueError('split invariants failed')
    # Static metadata is visible for the full catalog, including both cold sets.
    # No rating, user history, target label or split is passed into the encoder.
    encoded = encode_catalog(dataset.movies, args.model_dir, args.output / 'features')
    features, feature_metadata, feature_sha, metadata_sha = validate_encoded(encoded, dataset.movies)
    trainer = ContentTrainer(split.train, config.positive_threshold, training, features, feature_metadata)
    initial_hash = trainer.parameter_hash()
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
        select_epoch([row])  # Fail closed on an absent/nonfinite selection metric.
        history.append(row)
        if recall > best_recall:
            trainer.save(args.output / f'checkpoint-epoch-{epoch}.json')
            best_recall = recall
        write_json(args.output / f'epoch-{epoch}.json', row)
        print(json.dumps({'progress': 'epoch_finished', 'epoch': epoch,
                          'validation_recall_at_20': recall, 'training': stats}, allow_nan=False),
              file=sys.stderr, flush=True)
    selected_epoch = select_epoch(history)
    checkpoint = args.output / f'checkpoint-epoch-{selected_epoch}.json'
    selected = load(checkpoint)
    if initial_hash == trainer.parameter_hash():
        raise ValueError('training did not change parameters')
    if initial_hash == selected.parameter_hash():
        raise ValueError('selected checkpoint is still untrained; retain this failed run')
    # This is the first model evaluation that consumes test labels.
    evaluation = evaluate_retriever(split, dataset.movies, config, selected, args.output / 'evaluation')
    baseline = evaluate_popularity(split, dataset.movies, config, args.output / 'popularity')
    train_positive_users = {event.user_id for event in split.train if event.rating >= config.positive_threshold}
    train_positive_items = {event.item_id for event in split.train if event.rating >= config.positive_threshold}
    fallback = {}
    for phase in ('val', 'test'):
        events = [event for event in getattr(split, phase) if event.rating >= config.positive_threshold]
        cold = set(getattr(split, phase + '_cold_ids'))
        fallback[phase] = {
            'queries_without_user_embedding': sum(event.user_id not in train_positive_users for event in events),
            'queries_without_target_id_embedding': sum(event.item_id not in train_positive_items for event in events),
            'queries_without_target_content_features': sum(event.item_id not in features for event in events),
            'artificial_cold_target_queries': sum(event.item_id in cold for event in events),
            'artificial_cold_queries_scored_from_content': sum(
                event.item_id in cold and event.user_id in train_positive_users for event in events),
            'artificial_cold_queries_using_popularity': sum(
                event.item_id in cold and event.user_id not in train_positive_users for event in events),
        }
        model_phase, baseline_phase = evaluation['phases'][phase], baseline['phases'][phase]
        if (model_phase['query_count'] != baseline_phase['query_count']
                or model_phase['candidate_count'] != baseline_phase['candidate_count']
                or {key: value['count'] for key, value in model_phase['slices'].items()}
                != {key: value['count'] for key, value in baseline_phase['slices'].items()}):
            raise ValueError('model and baseline query protocol counts differ')
    after = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    if hashes != after:
        raise ValueError('inputs changed during training')
    _, _, final_features_sha, final_metadata_sha = validate_encoded(encoded, dataset.movies)
    if feature_sha != final_features_sha or metadata_sha != final_metadata_sha:
        raise ValueError('frozen encoded features or metadata changed during training')
    summary = {
        'schema_version': 1, 'mode': args.mode, 'is_model_training': True,
        'input_sha256': hashes, 'input_unchanged_during_run': True,
        'config': asdict(config), 'train_config': asdict(training), 'split': split_record,
        'feature_metadata': feature_metadata, 'item_features_sha256': feature_sha,
        'feature_metadata_sha256': metadata_sha, 'frozen_features_unchanged_during_training': True,
        'feature_coverage': {'catalog_items': len(dataset.movies), 'encoded_items': len(features),
                             'feature_dimension': 384,
                             'val_cold_items_encoded': sum(item in features for item in split.val_cold_ids),
                             'test_cold_items_encoded': sum(item in features for item in split.test_cold_ids)},
        'model_scope': {'device': 'cpu', 'text_encoder_finetuned': False,
                        'trained_component': 'user_id_and_item_id_content_retriever',
                        'ranking': 'exact_full_catalog_dot_product',
                        'cold_item_strategy': 'shared_content_projection_without_random_cold_id',
                        'unknown_user_strategy': 'train_positive_event_popularity',
                        'llm_text_generation': False},
        'training_metadata': trainer.metadata(), 'initial_parameter_sha256': initial_hash,
        'final_parameter_sha256': trainer.parameter_hash(), 'history': history,
        'selection': {'metric': 'validation Recall@20', 'tie_break': 'earliest_epoch',
                      'selected_epoch': selected_epoch, 'test_evaluations_for_model_selection': 0,
                      'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      'selected_parameter_sha256': selected.parameter_hash()},
        'fallback_queries': fallback, 'evaluation': evaluation, 'popularity': baseline,
        'limitations': [
            'One seed and one fixed training configuration; no significance claim.',
            'Ratings are preference proxies, not clicks or conversations.',
            'Static full catalog metadata is known, including cold items; their interactions are excluded from training.',
            'Pretrained BGE postdates MovieLens historical windows; this is not contemporaneous historical deployment.',
            'Day 3 test results have already been viewed; this is a new prespecified comparison, not a pristine unseen benchmark.',
            'No BGE finetuning, generated descriptions, LogQ, ANN, DIN, PLE or online experiment.',
            'Day 3 ID-only results remain a frozen historical baseline, not retuned in this entry point.',
        ],
    }
    write_json(args.output / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic', 'movielens'), default='synthetic')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--train-config', type=Path)
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'artifacts/models/bge-small-en-v1.5')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    args.data_dir = (args.data_dir or ROOT / ('data/samples/synthetic-ml1m' if args.mode == 'synthetic' else 'data/raw/ml-1m')).resolve()
    args.config = (args.config or ROOT / f'configs/{args.mode}_day2.json').resolve()
    args.train_config = (args.train_config or ROOT / f'configs/{args.mode}_day4.json').resolve()
    args.model_dir = args.model_dir.resolve()
    try:
        print(json.dumps(run(args), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, RuntimeError, FloatingPointError) as exc:
        print(f'content training failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
