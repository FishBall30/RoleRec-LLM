"""Independent, aggregate-only audit of one completed Day 3 experiment.

This script imports no project algorithm, does not train/score a model, and only
reads Git objects. Real IDs, rating rows, predictions and checkpoint values stay
in memory. The only writes are this audit directory's result/stdout/stderr.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
AUDIT = Path(__file__).resolve().parent
CODE_COMMIT = "63e976afcacbd160cf927e96381018d5d6bdd265"
DEFAULT_RUN = ROOT / "reports/runs/20261206T125316773624+0800-day3/run.json"
DAY2 = ROOT / "reports/runs/20261206T113810899036+0800-day2"
ZONE = timezone(timedelta(hours=8))
SLICES = ("all", "warm_item", "cold_item", "existing_user", "new_user",
          "warm_item/existing_user", "warm_item/new_user", "cold_item/existing_user", "cold_item/new_user")
FORBIDDEN_PUBLIC_KEYS = {"user_id", "user_ids", "event_id", "target_item_id", "item_ids", "top_k",
                         "candidate_ids", "state_dict", "user_to_index", "item_to_index", "positive_counts"}


class AuditError(ValueError):
    """Fixed safe diagnostic, distinct from exceptions containing input values."""


def now():
    return datetime.now(ZONE).isoformat()


def sha(content):
    return hashlib.sha256(content).hexdigest()


def require(condition, message):
    if not condition:
        # Messages are fixed aggregate diagnostics; never interpolate input rows.
        raise AuditError(message)


def read_json(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate JSON object key")
            result[key] = value
        return result

    def reject_constant(_):
        raise ValueError("nonfinite JSON constant")

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_pairs,
                      parse_constant=reject_constant)


def relative_path(base, value):
    path = (base / value).resolve()
    require(path.is_relative_to(base.resolve()), "recorded path escapes its declared artifact root")
    return path


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(item) for item in value.values())
    if isinstance(value, list):
        return all(finite_tree(item) for item in value)
    if type(value) is float:
        return math.isfinite(value)
    return True


def public_aggregate(value):
    if isinstance(value, dict):
        return not (set(value) & FORBIDDEN_PUBLIC_KEYS) and all(public_aggregate(item) for item in value.values())
    if isinstance(value, list):
        return all(public_aggregate(item) for item in value)
    return True


def close(actual, expected):
    return (type(actual) in (int, float) and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12))


def audit_run_record(run, run_path):
    require(run["status"] == "completed" and run["exit_code"] == 0, "formal run is not completed successfully")
    require(run["code_commit"] == CODE_COMMIT, "formal source commit differs from the requested source A")
    require(run["working_tree_clean"] is True and run["source_snapshot_path"] is None,
            "formal run was not declared clean-source")
    require(run["source_unchanged_during_run"] is True, "formal source changed during execution")
    names = {"tests", "synthetic_train", "synthetic_split_rebuild", "movielens_train", "movielens_split_rebuild", "scaffold"}
    require(len(run["steps"]) == 6 and {step["name"] for step in run["steps"]} == names,
            "formal run does not contain the six expected stages")
    started, finished = datetime.fromisoformat(run["started_at"]), datetime.fromisoformat(run["finished_at"])
    require(started <= finished, "formal run time interval is reversed")
    log_hashes = {}
    for step in run["steps"]:
        require(step["exit_code"] == 0 and step["passed"] is True, "a formal stage failed")
        first, last = datetime.fromisoformat(step["started_at"]), datetime.fromisoformat(step["finished_at"])
        require(started <= first <= last <= finished, "stage time interval is inconsistent")
        for field in ("stdout_path", "stderr_path"):
            path = relative_path(run_path.parent, step[field])
            log_hashes[step[field]] = sha(path.read_bytes())
    tests = next(step for step in run["steps"] if step["name"] == "tests")
    text = relative_path(run_path.parent, tests["stderr_path"]).read_text(encoding="utf-8").replace("\r\n", "\n")
    require(tests["tests_run"] == 80 and re.search(r"Ran 80 tests in", text) is not None
            and re.search(r"^OK$", text, re.MULTILINE) is not None, "80 passing tests are not supported by raw unittest output")
    return {"formal_status": run["status"], "code_commit": run["code_commit"], "clean_source_record": True,
            "source_unchanged_record": True, "stage_count": 6, "all_stage_exit_codes": 0, "tests": 80,
            "raw_log_sha256": log_hashes}


def read_git(*arguments):
    result = subprocess.run(["git", *arguments], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            check=False, timeout=30)
    require(result.returncode == 0, "read-only Git object inspection failed")
    return result.stdout


def audit_sources(run_path):
    manifest_path = run_path.parent / "source_manifest.json"
    manifest = read_json(manifest_path)
    tree = {}
    for record in read_git("ls-tree", "-r", "-z", "--full-tree", CODE_COMMIT).split(b"\0"):
        if not record:
            continue
        metadata, path = record.split(b"\t", 1)
        _, kind, oid = metadata.split(b" ")
        name = path.decode("utf-8")
        if name.startswith("reports/"):
            continue
        require(kind == b"blob", "source tree contains an unsupported non-blob entry")
        tree[name] = oid.decode("ascii")
    require(set(manifest) == set(tree), "source manifest file set differs from source A outside reports")
    exact, eol_only = [], []
    for name, oid in sorted(tree.items()):
        blob = read_git("cat-file", "blob", oid)
        recorded_hash = manifest[name]
        if sha(blob) == recorded_hash:
            exact.append(name)
            continue
        normalized = blob.replace(b"\r\n", b"\n")
        # Distinguish text EOL conversion from arbitrary byte differences.
        try:
            blob.decode("utf-8")
            is_text = b"\0" not in blob
        except UnicodeDecodeError:
            is_text = False
        crlf = normalized.replace(b"\n", b"\r\n")
        worktree = relative_path(ROOT, name).read_bytes()
        eol_proven = is_text and (
            sha(crlf) == recorded_hash
            or (sha(worktree) == recorded_hash and worktree.replace(b"\r\n", b"\n") == normalized)
        )
        require(eol_proven, "source manifest has a difference from source A beyond supported text EOL conversion")
        eol_only.append(name)
    return {"manifest_sha256": sha(manifest_path.read_bytes()), "files": len(manifest),
            "git_blob_byte_identical_files": len(exact), "eol_only_files": eol_only,
            "all_git_blobs_byte_identical": not eol_only, "source_content_matches_A": True,
            "comparison_note": "EOL-only worktree/Git differences are explicitly not byte-identical."}


def audit_artifacts(info):
    output = relative_path(ROOT, info["output_path"])
    expected = info["artifacts_sha256"]
    actual = {path.relative_to(output).as_posix(): sha(path.read_bytes())
              for path in output.rglob("*") if path.is_file()}
    require(actual == expected, "dataset artifact file set or SHA-256 differs from recorded evidence")
    return output, {"files": len(actual), "all_recorded_artifact_hashes_match": True}


def independent_split(mode, config, output):
    """Parse original bytes and rebuild the split without importing rolerec."""
    data_dir = ROOT / ("data/raw/ml-1m" if mode == "movielens" else "data/samples/synthetic-ml1m")
    movies_raw, ratings_raw = (data_dir / "movies.dat").read_bytes(), (data_dir / "ratings.dat").read_bytes()
    movie_lines = movies_raw.decode("latin-1").splitlines()
    catalog = set()
    for line in movie_lines:
        fields = line.split("::")
        require(len(fields) == 3 and re.fullmatch(r"[0-9]+", fields[0]) is not None,
                "invalid raw movie line in independent parser")
        identity = int(fields[0])
        require(identity > 0 and identity not in catalog, "invalid or duplicate raw catalog ID")
        catalog.add(identity)
    ordered_items = sorted(catalog, key=lambda item: (hashlib.sha256(f"{config['seed']}:{item}".encode("ascii")).digest(), item))
    cut = config["val_cold_count"]
    val_cold = set(ordered_items[:cut])
    test_cold = set(ordered_items[cut:cut + config["test_cold_count"]])
    all_cold = val_cold | test_cold
    groups = {name: [] for name in ("train", "val", "test", "train_cold", "val_test_cold", "test_val_cold")}
    deduplicated = {}
    lines = duplicates = 0
    for lines, raw_line in enumerate(ratings_raw.splitlines(), 1):
        fields = raw_line.decode("ascii").split("::")
        require(len(fields) == 4 and all(re.fullmatch(r"[0-9]+", value) for value in fields),
                "invalid raw rating line in independent parser")
        user, item, rating, stamp = map(int, fields)
        require(user > 0 and item in catalog and 1 <= rating <= 5 and stamp >= 0,
                "raw rating value outside contract")
        event_id = f"{user}:{item}:{stamp}"
        if event_id in deduplicated:
            require(deduplicated[event_id] == rating, "conflicting raw duplicate event")
            duplicates += 1
            continue
        deduplicated[event_id] = rating
        if stamp < config["train_end"]:
            name = "train_cold" if item in all_cold else "train"
        elif stamp < config["val_end"]:
            name = "val_test_cold" if item in test_cold else "val"
        else:
            name = "test_val_cold" if item in val_cold else "test"
        groups[name].append((stamp, user, item, event_id, rating))
    unique = len(deduplicated)
    del deduplicated, ratings_raw
    hashes = {}
    for name, rows in groups.items():
        rows.sort(key=lambda row: row[:4])
        filename = f"{name}.ids.txt" if name in ("train", "val", "test") else f"excluded.{name}.ids.txt"
        encoded = "".join(row[3] + "\n" for row in rows).encode("utf-8")
        hashes[filename] = sha(encoded)
        require(sha((output / "split" / filename).read_bytes()) == hashes[filename],
                "independently reconstructed split IDs differ from stored IDs")
    cold = {"val": sorted(val_cold), "test": sorted(test_cold)}
    hashes["cold_items.json"] = sha((json.dumps(cold, indent=2) + "\n").encode("utf-8"))
    require(read_json(output / "split/cold_items.json") == cold, "independent cold IDs differ")
    seen = defaultdict(set)
    positive_seen = defaultdict(set)
    positive_counts = Counter()
    for _, user, item, _, rating in groups["train"]:
        seen[user].add(item)
        if rating >= config["positive_threshold"]:
            positive_seen[user].add(item)
            positive_counts[item] += 1
    reconstructed = {
        "schema_version": 1, "config": config, "raw_counts": {"movies": len(movie_lines), "ratings": lines},
        "duplicates_removed": duplicates, "unique_events": unique, "catalog_items": len(catalog),
        "retained": {name: len(groups[name]) for name in ("train", "val", "test")},
        "excluded": {name: len(groups[name]) for name in ("train_cold", "val_test_cold", "test_val_cold")},
        "accounting_balanced": sum(map(len, groups.values())) == unique,
        "train_users": len(seen), "train_items": len({item for items in seen.values() for item in items}),
        "cold_counts": {"val": len(val_cold), "test": len(test_cold)},
        "checks": {"cold_sets_disjoint": not val_cold & test_cold,
                   "no_cold_train_interactions": all(not items & all_cold for items in seen.values()),
                   "train_precedes_validation": all(row[0] < config["train_end"] for row in groups["train"]),
                   "validation_in_window": all(config["train_end"] <= row[0] < config["val_end"] for row in groups["val"]),
                   "test_in_window": all(row[0] >= config["val_end"] for row in groups["test"])},
        "files_sha256": hashes,
    }
    require(all(reconstructed["checks"].values()), "independent temporal/cold invariant failed")
    require(read_json(output / "split/summary.json") == reconstructed, "independent split summary differs")
    state = {"groups": groups, "catalog": catalog, "val_cold": val_cold, "test_cold": test_cold,
             "seen": seen, "positive_seen": positive_seen, "positive_counts": positive_counts}
    return state, reconstructed, {
        "raw_ratings": lines, "unique_events": unique, "duplicates_removed": duplicates,
        "catalog_items": len(catalog), "retained": reconstructed["retained"],
        "excluded": reconstructed["excluded"], "independent_id_hashes_match": True,
        "positive_training_events": sum(positive_counts.values()),
    }


def checkpoint_hash(path):
    checkpoint = read_json(path)
    require(finite_tree(checkpoint), "checkpoint contains a nonfinite value")
    calculated = hashlib.sha256()
    parameter_count = 0
    for name, entry in sorted(checkpoint["state_dict"].items()):
        shape, values = entry["shape"], entry["values"]
        require(entry["dtype"] == "float32" and math.prod(shape) == len(values), "checkpoint shape/type mismatch")
        require(all(type(value) in (int, float) and math.isfinite(value) for value in values),
                "checkpoint parameter is not finite numeric data")
        calculated.update(json.dumps([name, shape, "float32"], separators=(",", ":")).encode())
        calculated.update(struct.pack(f"<{len(values)}f", *values))
        parameter_count += len(values)
    require(calculated.hexdigest() == checkpoint["parameter_hash"], "checkpoint parameter digest differs")
    return checkpoint, parameter_count


def audit_training(summary, output, state):
    require(summary["is_model_training"] is True and summary["input_unchanged_during_run"] is True,
            "training/unchanged-input status is not supported")
    history = summary["history"]
    require(summary["train_config"]["epochs"] == 5 and [row["epoch"] for row in history] == [1, 2, 3, 4, 5],
            "formal history must contain all five configured epochs")
    expected_positive_count = sum(state["positive_counts"].values())
    previous = summary["initial_parameter_sha256"]
    hashes, updates, losses = [], [], []
    for row in history:
        epoch = row["epoch"]
        stats = row["training"]
        require(finite_tree(row) and close(row["validation_recall_at_20"], row["validation"]["slices"]["all"]["metrics"]["recall@20"]),
                "epoch contains nonfinite stats or inconsistent validation metric")
        require(stats["epoch"] == epoch and stats["positive_events"] == expected_positive_count and stats["updates"] > 0,
                "epoch did not process all training positives with real updates")
        require(re.fullmatch(r"[0-9a-f]{64}", stats["parameter_hash"]) and stats["parameter_hash"] != previous,
                "epoch parameters did not change")
        require(read_json(output / f"epoch-{epoch}.json") == row, "epoch artifact differs from training history")
        validation = read_json(output / f"validation-epoch-{epoch}/summary.json")
        require(set(validation["phases"]) == {"val"} and validation["evaluated_phases"] == ["val"]
                and validation["predictions_written"] is False, "checkpoint evaluation includes a non-validation phase")
        require(validation["phases"]["val"] == row["validation"], "epoch validation summary differs")
        require(not list((output / f"validation-epoch-{epoch}").glob("predictions.*")), "selection stage unexpectedly wrote query predictions")
        previous = stats["parameter_hash"]
        hashes.append(previous)
        updates.append(stats["updates"])
        losses.append(stats["loss"])
    require(summary["final_parameter_sha256"] == hashes[-1], "final parameter hash is not the final epoch")
    selected = max(history, key=lambda row: (row["validation_recall_at_20"], -row["epoch"]))["epoch"]
    selection = summary["selection"]
    require(selection["selected_epoch"] == selected and selection["test_evaluations_for_model_selection"] == 0,
            "selected checkpoint is inconsistent with validation maximum/earliest tie")
    path = output / f"checkpoint-epoch-{selected}.json"
    require(sha(path.read_bytes()) == selection["checkpoint_sha256"], "selected checkpoint file hash differs")
    checkpoint, count = checkpoint_hash(path)
    require(checkpoint["completed_epochs"] == selected and checkpoint["parameter_hash"] == hashes[selected - 1]
            and selection["selected_parameter_sha256"] == checkpoint["parameter_hash"]
            and checkpoint["parameter_hash"] != summary["initial_parameter_sha256"],
            "selected checkpoint is untrained or inconsistent with its epoch")
    require(checkpoint["user_ids"] == sorted(state["positive_seen"])
            and checkpoint["item_ids"] == sorted(state["positive_counts"]), "checkpoint vocabularies are not training-positive-only")
    require(checkpoint["positive_counts"] == [state["positive_counts"][item] for item in checkpoint["item_ids"]],
            "checkpoint fallback frequencies are not training-positive counts")
    for candidate in output.glob("checkpoint-epoch-*.json"):
        checkpoint_hash(candidate)
    expected_counts = {"train_events": len(state["groups"]["train"]), "positive_events": expected_positive_count,
                       "positive_pairs": sum(map(len, state["positive_seen"].values())),
                       "users_with_any_train_event": len(state["seen"])}
    require(checkpoint["training_counts"] == expected_counts, "checkpoint training counts differ from original input")
    require(all(summary["training_metadata"][key] == value for key, value in expected_counts.items()),
            "reported training metadata differs from independent input counts")
    return {"epochs": 5, "positive_events_each_epoch": expected_positive_count, "updates": updates,
            "finite_losses": losses, "parameters_changed_every_epoch": True, "parameter_count": count,
            "selected_epoch": selected, "selection_recomputed_from_validation_only": True,
            "selected_parameter_sha256": checkpoint["parameter_hash"], "checkpoint_vocabularies_train_only": True}


def new_accumulator(ks):
    return {name: {"count": 0, "sums": {f"{metric}@{k}": 0.0 for k in ks for metric in ("recall", "ndcg")}}
            for name in SLICES}


def validate_prediction(row, expected, allowed, seen, ks, accumulator, popularity=None, popularity_order=None):
    stamp, user, target, event_id, _ = expected
    require(row["event_id"] == event_id and row["user_id"] == user and row["target_item_id"] == target
            and row["timestamp"] == stamp, "query ordering/identity differs from independent raw-data queries")
    candidates = allowed - seen.get(user, set()) | {target}
    require(type(row["candidate_count"]) is int and row["candidate_count"] == len(candidates),
            "query candidate count differs from frozen train-seen protocol")
    rank = row["target_rank"]
    require(type(rank) is int and 1 <= rank <= len(candidates), "invalid target rank")
    top = row["top_k"]
    require(type(top) is list and len(top) == min(max(ks), len(candidates))
            and all(type(item) is int and item in candidates for item in top) and len(set(top)) == len(top),
            "invalid/duplicate/filtered item in top-k ranking")
    if rank <= len(top):
        require(top[rank - 1] == target, "target rank disagrees with top-k location")
    else:
        require(target not in top, "target appears in top-k despite an out-of-range rank")
    if popularity is not None:
        # Independent full scan of the fixed global order for every query;
        # deliberately do not use the project's rank cache/binary insertion.
        ordered = [item for item in popularity_order if item in candidates]
        require(ordered[:max(ks)] == top and ordered.index(target) + 1 == rank,
                "Popularity rank differs from independently computed training frequencies")
        require(row["target_popularity"] == popularity.get(target, 0), "saved popularity score differs")
    calculated = {f"{metric}@{k}": (float(rank <= k) if metric == "recall" else (1 / math.log2(rank + 1) if rank <= k else 0.0))
                  for k in ks for metric in ("recall", "ndcg")}
    require(set(row["metrics"]) == set(calculated)
            and all(close(row["metrics"][key], value) for key, value in calculated.items()),
            "per-query Recall/NDCG is inconsistent with independently calculated rank metrics")
    names = ("all", row["item_slice"], row["user_slice"], f"{row['item_slice']}/{row['user_slice']}")
    require(all(name in accumulator for name in names), "invalid slice label")
    for name in names:
        accumulator[name]["count"] += 1
        for metric, value in calculated.items():
            accumulator[name]["sums"][metric] += value


def audit_predictions(output, summary, state):
    ks, threshold = summary["config"]["ks"], summary["config"]["positive_threshold"]
    result = {}
    for phase in ("val", "test"):
        cold, opposite = ((state["val_cold"], state["test_cold"]) if phase == "val"
                          else (state["test_cold"], state["val_cold"]))
        allowed = state["catalog"] - opposite
        popularity_order = sorted(allowed, key=lambda item: (-state["positive_counts"].get(item, 0), item))
        events = state["groups"][phase]
        queries = sorted((row for row in events if row[4] >= threshold), key=lambda row: (row[1], row[0], row[3]))
        expected_users = {row[1] for row in queries}
        accumulators = {name: new_accumulator(ks) for name in ("evaluation", "popularity")}
        min_count = max_count = None
        model_path, pop_path = (output / name / f"predictions.{phase}.jsonl" for name in ("evaluation", "popularity"))
        rows_checked = 0
        paired_hits = {str(k): {"both_hit": 0, "model_only": 0, "popularity_only": 0, "both_miss": 0}
                       for k in (20, 50)}
        with model_path.open(encoding="utf-8") as model, pop_path.open(encoding="utf-8") as popularity:
            for expected, model_line, pop_line in zip_longest(queries, model, popularity):
                require(expected is not None and model_line is not None and pop_line is not None,
                        "model/Popularity/raw-data query counts differ")
                rows = {"evaluation": json.loads(model_line), "popularity": json.loads(pop_line)}
                shared = ("event_id", "user_id", "target_item_id", "timestamp", "candidate_count", "user_slice", "item_slice")
                require(all(rows["evaluation"][key] == rows["popularity"][key] for key in shared),
                        "model and Popularity query identity/candidate count/slices are not aligned")
                user, target = expected[1], expected[2]
                expected_item_slice = "cold_item" if target in cold else "warm_item"
                expected_user_slice = "existing_user" if user in state["seen"] else "new_user"
                for name, row in rows.items():
                    require(row["item_slice"] == expected_item_slice and row["user_slice"] == expected_user_slice,
                            "query slice differs from independent train/cold definition")
                    validate_prediction(row, expected, allowed, state["seen"], ks, accumulators[name],
                                        state["positive_counts"] if name == "popularity" else None, popularity_order)
                for k in (20, 50):
                    model_hit = rows["evaluation"]["target_rank"] <= k
                    popularity_hit = rows["popularity"]["target_rank"] <= k
                    category = ("both_hit" if model_hit and popularity_hit else "model_only" if model_hit
                                else "popularity_only" if popularity_hit else "both_miss")
                    paired_hits[str(k)][category] += 1
                count = rows["evaluation"]["candidate_count"]
                min_count = count if min_count is None else min(min_count, count)
                max_count = count if max_count is None else max(max_count, count)
                rows_checked += 1
        require(all(sum(counts.values()) == rows_checked for counts in paired_hits.values()), "paired-hit accounting differs")
        phase_result = {"aligned_queries": rows_checked, "candidate_count": {"min": min_count, "max": max_count},
                        "paired_hit_transitions": paired_hits, "models": {}}
        for name, accumulator in accumulators.items():
            stored = summary[name]["phases"][phase]
            require(stored["heldout_event_count"] == len(events) and stored["query_count"] == len(queries)
                    and stored["heldout_low_rating_count"] == len(events) - len(queries), "heldout/query filtering count differs")
            require(stored["candidate_count"] == phase_result["candidate_count"], "candidate-count summary differs")
            require(stored["catalog_candidate_count_before_seen_filter"] == len(allowed), "phase catalog count differs")
            require(stored["coverage"]["evaluated_user_count"] == len(expected_users)
                    and stored["coverage"]["evaluated_existing_user_count"] == sum(user in state["seen"] for user in expected_users)
                    and stored["coverage"]["evaluated_new_user_count"] == sum(user not in state["seen"] for user in expected_users),
                    "user coverage summary differs")
            calculated_slices = {}
            require(set(stored["slices"]) == set(SLICES), "stored slice inventory differs")
            for label, values in accumulator.items():
                count = values["count"]
                metrics = {metric: total / count if count else None for metric, total in values["sums"].items()}
                recorded = stored["slices"][label]
                require(recorded["count"] == count and set(recorded["metrics"]) == set(metrics), "slice count/metric names differ")
                for metric, value in metrics.items():
                    require(recorded["metrics"][metric] is None if value is None else close(recorded["metrics"][metric], value),
                            "independently recomputed slice metric differs")
                require(recorded["excluded_reason"] == (None if count else "no_eligible_queries_in_slice"),
                        "empty slice reason differs")
                calculated_slices[label] = {"count": count, "metrics": metrics}
            phase_result["models"][name] = calculated_slices
        result[phase] = phase_result
    return result


def audit_dataset(mode, info, run_path):
    output, artifacts = audit_artifacts(info)
    require(info["published_user_rows"] is (mode == "synthetic"), "dataset publication flag is inconsistent")
    if mode == "movielens":
        require(output.is_relative_to((ROOT / "data/processed").resolve()), "real user artifacts are outside ignored local storage")
    summary = read_json(output / "summary.json")
    require(summary == read_json(relative_path(run_path.parent, info["public_summary_path"])), "public/local aggregate summaries differ")
    require(public_aggregate(summary) and finite_tree(summary), "public summary contains forbidden row/parameter fields or nonfinite values")
    require(summary["input_sha256"] == info["input_sha256"], "run and dataset input hashes differ")
    input_dir = ROOT / ("data/raw/ml-1m" if mode == "movielens" else "data/samples/synthetic-ml1m")
    paths = {"split_config": ROOT / f"configs/{mode}_day2.json", "train_config": ROOT / f"configs/{mode}_day3.json",
             "ratings.dat": input_dir / "ratings.dat", "movies.dat": input_dir / "movies.dat"}
    require({name: sha(path.read_bytes()) for name, path in paths.items()} == info["input_sha256"], "current input bytes differ from recorded training inputs")
    state, reconstructed, data_report = independent_split(mode, summary["config"], output)
    require(reconstructed == summary["split"], "training summary split differs from independent reconstruction")
    day2 = read_json(DAY2 / f"{mode}.summary.json")
    require(reconstructed == day2["split"], "independent Day 3 split differs from formal Day 2 split")
    require(summary["popularity"] == day2["evaluation"], "formal Day 2 Popularity baseline changed under Day 3")
    rebuild_step = next(step for step in read_json(run_path)["steps"] if step["name"] == mode + "_split_rebuild")
    command = rebuild_step["command"]
    rebuild = Path(command[command.index("--output") + 1]).resolve()
    require(rebuild.is_relative_to(ROOT) and read_json(rebuild / "summary.json")["split"] == reconstructed,
            "recorded independent subprocess split rebuild differs")
    training = audit_training(summary, output, state)
    metrics = audit_predictions(output, summary, state)
    return {"artifacts": artifacts, "input_hashes_match": True, "public_summary_is_aggregate_only": True,
            "data": data_report, "matches_formal_Day2_split": True, "matches_formal_Day2_popularity": True,
            "training": training, "independent_prediction_audit": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    args.run = args.run.resolve()
    # Preserve all earlier evidence; changing the audit requires a new directory.
    for name in ("result.json", "stdout.txt", "stderr.txt"):
        if (AUDIT / name).exists():
            print("audit outputs already exist; refusing overwrite", file=sys.stderr)
            return 2
    started = now()
    start_clock = time.perf_counter()
    result = {"schema_version": 1, "started_at": started, "finished_at": None, "status": "running",
              "exit_code": None, "code_commit": CODE_COMMIT, "audit_script_sha256": sha(Path(__file__).read_bytes()),
              "reference_run": args.run.relative_to(ROOT).as_posix(), "independent_standard_library_audit": True,
              "real_user_rows_published": False, "training_rerun": False, "checks": {}, "datasets": {},
              "limitations": ["Reported neural target ranks are checked against saved top-k and used to recompute metrics; the neural model is not re-executed.",
                              "Training-update claims are checked against recorded epochs, hashes and finite checkpoint values; optimization is not repeated.",
                              "Source EOL-only differences are reported explicitly and are not called byte-identical."]}
    exit_code = 1
    with (AUDIT / "stdout.txt").open("x", encoding="utf-8", newline="\n") as stdout, (AUDIT / "stderr.txt").open("x", encoding="utf-8", newline="\n") as stderr:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                run = read_json(args.run)
                result["checks"]["formal_run"] = audit_run_record(run, args.run)
                print("PASS formal run identity, six stages, 80 tests, timestamps and clean-source declarations", flush=True)
                result["checks"]["source_A"] = audit_sources(args.run)
                source = result["checks"]["source_A"]
                print(f"PASS source A: {source['files']} files; exact blobs={source['git_blob_byte_identical_files']}; EOL-only={len(source['eol_only_files'])}", flush=True)
                require(set(run["datasets"]) == {"synthetic", "movielens"}, "formal run is missing a dataset mode")
                for mode in ("synthetic", "movielens"):
                    result["datasets"][mode] = audit_dataset(mode, run["datasets"][mode], args.run)
                    counts = {phase: entry["aligned_queries"] for phase, entry in result["datasets"][mode]["independent_prediction_audit"].items()}
                    print(f"PASS {mode}: artifact hashes, five training epochs, validation selection, Day 2 split/baseline, aligned queries {counts}", flush=True)
                result["status"] = "completed"
                exit_code = 0
            except Exception as exc:
                result["status"] = "failed"
                # Exception class is safe. Avoid arbitrary parser/path/input text.
                message = str(exc) if type(exc) is AuditError else "audit stopped; inspect the named completed checks and local source evidence"
                result["error"] = {"type": type(exc).__name__, "message": message}
                print(json.dumps(result["error"], ensure_ascii=False), file=sys.stderr, flush=True)
            result.update(finished_at=now(), elapsed_seconds=time.perf_counter() - start_clock, exit_code=exit_code)
            print(json.dumps({"status": result["status"], "exit_code": exit_code,
                              "started_at": result["started_at"], "finished_at": result["finished_at"]}), flush=True)
    result["audit_log_sha256"] = {name: sha((AUDIT / name).read_bytes()) for name in ("stdout.txt", "stderr.txt")}
    require(public_aggregate(result), "audit output contains a forbidden user-level field")
    with (AUDIT / "result.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "exit_code": exit_code,
                      "result": (AUDIT / "result.json").relative_to(ROOT).as_posix()}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
