"""Real local model catalog enrichment; raw licensed text stays ignored/local."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rolerec.data import load_movielens
from rolerec.split import build_split, load_config
from rolerec.local_llm import LocalQwen, enrichment_messages, parse_enrichment, verify_qwen


def run(args):
    args.output = args.output.resolve()
    if not args.output.is_relative_to((ROOT / "data/processed").resolve()):
        raise ValueError("private model inputs must stay in ignored data/processed")
    paths = [ROOT / "data/raw/ml-1m/ratings.dat", ROOT / "data/raw/ml-1m/movies.dat", ROOT / "configs/movielens_day2.json"]
    source_hash = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    pin = json.loads((ROOT / "data/manifests/movielens-1m.json").read_text(encoding="utf-8"))
    if any(source_hash[p.relative_to(ROOT).as_posix()] != pin["files"][p.name]["sha256"] for p in paths[:2]):
        raise ValueError("raw dataset differs from official pinned source")
    dataset = load_movielens(ROOT / "data/raw/ml-1m")
    split = build_split(dataset, load_config(paths[2]))
    counts = Counter(e.item_id for e in split.train if e.rating >= 4)
    if args.scope == "train_probe":
        items = sorted(counts)[:5]
    else:
        cold = set(split.val_cold_ids) | set(split.test_cold_ids)
        tail = sorted(counts, key=lambda item: (counts[item], item))[:200]
        items = sorted(cold | set(tail))
    args.output.mkdir(parents=True, exist_ok=False)
    model = LocalQwen(args.model_dir, args.device)
    summary = {"schema_version": 1, "scope": args.scope, "started_at": datetime.now(timezone.utc).isoformat(),
        "selection": "first_5_train_positive_item_ids" if args.scope == "train_probe" else "all_200_artificial_cold_items_plus_200_lowest_train_positive_frequency_items_tie_numeric_id",
        "selected_items": len(items), "catalog_items": len(dataset.movies), "attempts_per_item": 1,
        "source_sha256": source_hash, "backend": model.metadata, "parsed": 0, "invalid": 0,
        "input_tokens": 0, "output_tokens": 0, "inference_seconds": 0.0,
        "human_verified": False, "ground_truth": False, "test_labels_in_prompt": False}
    with (args.output / "generations.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for index, item in enumerate(items):
            call = model.complete(enrichment_messages(dataset.movies[item]), max_new_tokens=128)
            row = {"item_id": item, "call": call, "parsed": None, "error": None}
            try:
                row["parsed"] = parse_enrichment(call["raw_text"])
                summary["parsed"] += 1
            except (ValueError, TypeError) as exc:
                row["error"] = str(exc)
                summary["invalid"] += 1
            summary["input_tokens"] += call["input_tokens"]
            summary["output_tokens"] += call["output_tokens"]
            summary["inference_seconds"] += call["elapsed_seconds"]
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            print(json.dumps({"completed_items": index + 1, "selected_items": len(items), "valid": row["parsed"] is not None}), file=sys.stderr, flush=True)
    if verify_qwen(args.model_dir) != model.asset_hashes:
        raise ValueError("model assets changed")
    if source_hash != {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}:
        raise ValueError("source dataset changed")
    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    summary["generations_sha256"] = hashlib.sha256((args.output / "generations.jsonl").read_bytes()).hexdigest()
    summary["assets_unchanged"] = True
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("train_probe", "cold_tail_400"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"generation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
