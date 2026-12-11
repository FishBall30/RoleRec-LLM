"""Shared CLI boundary; real user-level outputs must stay in ignored storage."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rolerec.data import load_movielens
from rolerec.split import build_split, load_config, write_split_manifest


def arguments(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--mode", choices=("synthetic", "movielens"), default="synthetic")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.data_dir = (args.data_dir or ROOT / ("data/samples/synthetic-ml1m" if args.mode == "synthetic" else "data/raw/ml-1m")).resolve()
    args.config = (args.config or ROOT / f"configs/{args.mode}_day2.json").resolve()
    args.output = args.output.resolve()
    if args.mode == "movielens" and not args.output.is_relative_to((ROOT / "data/processed").resolve()):
        parser.error("MovieLens user-level output must be inside this repository's ignored data/processed directory")
    if args.mode == "synthetic":
        provenance = args.data_dir / "provenance.json"
        if (args.data_dir.is_relative_to((ROOT / "data/raw").resolve()) or not provenance.is_file()
                or json.loads(provenance.read_text(encoding="utf-8")).get("data_origin") != "synthetic"):
            parser.error("synthetic mode requires an explicitly synthetic fixture outside data/raw")
    return args


def run(args, with_evaluation: bool) -> dict:
    if args.output.exists():
        raise ValueError("output already exists; choose a new directory to preserve prior evidence")
    config = load_config(args.config)
    inputs = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (args.config, args.data_dir / "ratings.dat", args.data_dir / "movies.dat")}
    dataset = load_movielens(args.data_dir)
    split = build_split(dataset, config)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = write_split_manifest(args.output / "split", dataset, split, config)
    if not summary["accounting_balanced"] or not all(summary["checks"].values()):
        raise ValueError("split invariants failed")
    result = {"schema_version": 1, "mode": args.mode, "is_model_training": False,
              "input_sha256": inputs, "config": asdict(config), "split": summary}
    if with_evaluation:
        from rolerec.evaluation import evaluate_popularity
        result["evaluation"] = evaluate_popularity(split, dataset.movies, config, args.output / "evaluation")
    after = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in inputs}
    if inputs != after:
        raise ValueError("input files changed during processing")
    result["input_unchanged_during_run"] = True
    (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(with_evaluation: bool) -> int:
    try:
        args = arguments("Build the fixed time/item-holdout protocol and optionally evaluate Popularity.")
        result = run(args, with_evaluation)
        # Public stdout contains only aggregate results and hashes, never user-level rows.
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(f"pipeline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
