"""Real CPU multi-task ranking with stage-local, censoring-aware return labels."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rolerec.content_features import encode_catalog
from rolerec.data import load_movielens
from rolerec.multitask import KINDS, MultiTaskTrainer, load_multitask, FusionScorer
from rolerec.multitask_data import derive_targets
from rolerec.multitask_metrics import evaluate_targets
from rolerec.ranking import load_config
from rolerec.retrieval import evaluate_retriever, PopularityScorer
from rolerec.split import build_split, load_config as split_config, write_split_manifest
from train_content_retriever import _check_paths, validate_encoded, write_json


def selection_metric(metrics):
    values = [metrics[t]["all"]["metrics"]["gauc"] for t in ("liked", "return_7d")]
    if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("both validation GAUCs must be defined; no test fallback")
    return .5 * (values[0] + values[1])


def run(args):
    _check_paths(args)
    config, training = split_config(args.config), load_config(args.train_config)
    horizon = 20 if args.mode == "synthetic" else 604800
    paths = {"split_config": args.config, "train_config": args.train_config,
             "ratings.dat": args.data_dir / "ratings.dat", "movies.dat": args.data_dir / "movies.dat"}
    paths["dataset_manifest" if args.mode == "movielens" else "synthetic_provenance"] = (
        ROOT / "data/manifests/movielens-1m.json" if args.mode == "movielens" else args.data_dir / "provenance.json")
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    if args.mode == "movielens":
        pin = json.loads(paths["dataset_manifest"].read_text(encoding="utf-8"))
        if any(hashes[k] != pin["files"][k]["sha256"] for k in ("ratings.dat", "movies.dat")):
            raise ValueError("official source hash differs")
    dataset = load_movielens(args.data_dir)
    split = build_split(dataset, config)
    # test observation end is a source-coverage boundary, never a label-driven
    # tunable cutoff. It is not consulted by train/validation target builders.
    ends = {"train": config.train_end, "val": config.val_end}
    phases = ("val",) if args.validation_only else ("val", "test")
    if not args.validation_only:
        ends["test"] = max(e.timestamp for e in dataset.ratings) + 1
    targets, label_audits = {}, {}
    for phase in ("train",) + phases:
        targets[phase], label_audits[phase] = derive_targets(getattr(split, phase), observation_end=ends[phase],
            horizon=horizon, positive_threshold=config.positive_threshold)
    args.output.mkdir(parents=True, exist_ok=False)
    split_record = write_split_manifest(args.output / "split", dataset, split, config)
    if not split_record["accounting_balanced"] or not all(split_record["checks"].values()):
        raise ValueError("fixed split invariant failed")
    if getattr(args, 'features_dir', None) is not None:
        from train_retrieval_completion import read_features
        imported, imported_metadata = read_features(args.features_dir)
        encoded = {'features': imported, 'metadata': imported_metadata}
        paths['features.json'] = args.features_dir / 'features.json'
        paths['feature_metadata.json'] = args.features_dir / 'metadata.json'
        hashes.update({key: hashlib.sha256(paths[key].read_bytes()).hexdigest() for key in ('features.json','feature_metadata.json')})
        write_json(args.output / 'feature_cache_reference.json', {'input_sha256': {key: hashes[key] for key in ('features.json','feature_metadata.json')}})
    else:
        encoded = encode_catalog(dataset.movies, args.model_dir, args.output / "features")
    features, metadata, feature_hash, metadata_hash = validate_encoded(encoded, dataset.movies)
    ranking_config = replace(config, ks=(10, 20, 50))
    summary = {"schema_version": 1, "mode": args.mode, "is_model_training": True,
        "validation_only": args.validation_only, "input_sha256": hashes, "split_config": asdict(config),
        "train_config": asdict(training), "split": split_record, "label_audits": label_audits,
        "feature_metadata": metadata, "feature_sha256": feature_hash,
        "selection": {"metric": "equal_mean_validation_task_GAUC", "tie": "earliest_epoch", "test_used": False},
        "fusion": "0.5*sigmoid(liked_logit)+0.5*sigmoid(return_logit)", "models": {},
        "limitations": ["Both labels are observed-rating proxies, not CTR or conversation depth.",
            "No rating during the window does not establish real churn; removed cold events are not counted.",
            "Same-timestamp batches do not count as return; each stage excludes right-censored windows.",
            "Equal task weights and five-epoch budget are frozen before this experiment.",
            "Single seed; historical test already seen in prior stages; no significance claim.",
            "DeepFM uses three learned dense fields (user, target, pooled interest), not a paper-identical feature set.",
            "MMoE/PLE routing does not guarantee removal of task conflicts."]}
    for kind in (getattr(args, 'models', None) or KINDS):
        folder = args.output / kind
        folder.mkdir()
        trainer = MultiTaskTrainer(split.train, features, training, kind=kind, observation_end=config.train_end,
                                    horizon=horizon, positive_threshold=config.positive_threshold)
        initial = trainer.parameter_hash()
        history, best, selected_epoch = [], -1.0, None
        for epoch in range(1, training.epochs + 1):
            stats = trainer.train_epoch()
            validation = evaluate_targets(targets["val"], trainer, split.val_cold_ids)
            metric = selection_metric(validation)
            row = {"epoch": epoch, "training": stats, "validation": validation, "selection_metric": metric}
            history.append(row)
            if metric > best:
                best, selected_epoch = metric, epoch
                trainer.save(folder / f"checkpoint-epoch-{epoch}.json")
            write_json(folder / f"epoch-{epoch}.json", row)
            print(json.dumps({"model": kind, "epoch": epoch, "selection_metric": metric,
                              "training": stats}, allow_nan=False), file=sys.stderr, flush=True)
        checkpoint = folder / f"checkpoint-epoch-{selected_epoch}.json"
        selected = load_multitask(checkpoint, split.train, features)
        if selected.parameter_hash() == initial:
            raise ValueError("selected model unchanged from initialization")
        observed = {phase: evaluate_targets(targets[phase], selected, getattr(split, phase + "_cold_ids"),
                                            folder / ("observed-" + phase)) for phase in phases}
        ranking = evaluate_retriever(split, dataset.movies, ranking_config, selected, folder / "ranking-liked", phases=phases)
        fusion = evaluate_retriever(split, dataset.movies, ranking_config, FusionScorer(selected), folder / "ranking-fusion", phases=phases)
        summary["models"][kind] = {"metadata": selected.metadata(), "history": history,
            "initial_parameter_hash": initial, "selected_epoch": selected_epoch,
            "checkpoint_path": checkpoint.relative_to(args.output).as_posix(),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "observed": observed, "ranking_liked": ranking, "ranking_fusion": fusion}
        del trainer, selected
    summary["popularity"] = evaluate_retriever(split, dataset.movies, ranking_config,
        PopularityScorer(split.train, config.positive_threshold), args.output / "popularity", phases=phases)
    if hashes != {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}:
        raise ValueError("source input changed")
    if validate_encoded(encoded, dataset.movies)[2:] != (feature_hash, metadata_hash):
        raise ValueError("frozen feature input changed")
    summary["input_unchanged"] = True
    write_json(args.output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "movielens"), default="synthetic")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--train-config", type=Path)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "artifacts/models/bge-small-en-v1.5")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--features-dir", type=Path, help="verified 384D frozen cache for the declared LLM ablation")
    parser.add_argument("--models", choices=KINDS, nargs='+', help="explicit architecture subset; full default unchanged")
    args = parser.parse_args()
    args.data_dir = (args.data_dir or ROOT / ("data/samples/synthetic-ranking-day5" if args.mode == "synthetic" else "data/raw/ml-1m")).resolve()
    args.config = (args.config or ROOT / f"configs/{args.mode}_day2.json").resolve()
    args.train_config = (args.train_config or ROOT / f"configs/{args.mode}_day6.json").resolve()
    args.output = args.output.resolve()
    try:
        print(json.dumps(run(args), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        print(f"multitask failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
