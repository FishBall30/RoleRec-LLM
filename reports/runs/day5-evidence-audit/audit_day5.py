"""Independent aggregate-only Day 5 evidence audit; never trains a model.

Metrics use independent rank-sum AUC and explicit rank formulas. Production
history is a subject compared against a raw-data bisect oracle, not the oracle.
Manual checkpoint scoring uses torch tensor primitives, not RankerTrainer.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys


class AuditFailure(Exception):
    pass


def require(condition, code):
    if not condition:
        raise AuditFailure(code)


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, "duplicate_json_key")
            result[key] = value
        return result
    def constant(_):
        raise AuditFailure("nonfinite_json_constant")
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs,
                      parse_constant=constant)


def lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def close(actual, expected, code, tolerance=2e-12):
    if expected is None:
        require(actual is None, code)
        return 0.0
    require(type(actual) in (int, float) and math.isfinite(actual), code)
    error = abs(actual - expected)
    require(error <= tolerance * max(1.0, abs(expected)), code)
    return error


def git_blob(root, commit, name):
    result = subprocess.run(["git", "show", f"{commit}:{name}"], cwd=root,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    require(result.returncode == 0, "git_blob_unavailable")
    return result.stdout


def slices(item_slice, user_slice):
    return ("all", item_slice, user_slice, item_slice + "/" + user_slice)


SLICE_NAMES = ("all", "warm_item", "cold_item", "existing_user", "new_user",
               "warm_item/existing_user", "warm_item/new_user",
               "cold_item/existing_user", "cold_item/new_user")


def auc(rows):
    """Mann-Whitney average-rank sum, distinct from production pair counting."""
    positive = sum(row[1] for row in rows)
    negative = len(rows) - positive
    if not positive or not negative:
        return None
    ordered = sorted((row[2], row[1]) for row in rows)
    rank_sum = 0.0
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        average_rank = (start + 1 + end) / 2
        rank_sum += average_rank * sum(label for _, label in ordered[start:end])
        start = end
    return (rank_sum - positive * (positive + 1) / 2) / (positive * negative)


def observed_statistics(rows):
    users = defaultdict(list)
    for row in rows:
        users[row[0]].append(row)
    eligible = [(len(group), auc(group)) for group in users.values() if 0 < sum(r[1] for r in group) < len(group)]
    eligible_events = sum(n for n, _ in eligible)
    gauc = math.fsum(n * value for n, value in eligible) / eligible_events if eligible_events else None
    losses = [max(z, 0.) - y * z + math.log1p(math.exp(-abs(z))) for _, y, z in rows]
    return {"auc": auc(rows), "gauc": gauc,
            "logloss": math.fsum(value / len(losses) for value in losses) if losses else None,
            "coverage": {"total_users": len(users), "eligible_users": len(eligible),
                         "excluded_single_class_users": len(users) - len(eligible),
                         "total_events": len(rows), "eligible_events": eligible_events,
                         "excluded_single_class_events": len(rows) - eligible_events,
                         "event_coverage": eligible_events / len(rows) if rows else None,
                         "user_coverage": len(eligible) / len(users) if users else None,
                         "weighting": "eligible_user_observed_event_count"}}


def read_raw(data_dir, config):
    catalog = set()
    with (data_dir / "movies.dat").open(encoding="latin1") as stream:
        for line in stream:
            parts = line.rstrip("\r\n").split("::")
            require(len(parts) == 3, "raw_movie_shape")
            item = int(parts[0])
            require(item > 0 and item not in catalog, "raw_movie_id")
            catalog.add(item)
    unique = {}
    raw_count = duplicates = 0
    with (data_dir / "ratings.dat").open(encoding="ascii") as stream:
        for line in stream:
            fields = line.rstrip("\r\n").split("::")
            require(len(fields) == 4, "raw_rating_shape")
            user, item, rating, timestamp = map(int, fields)
            require(user > 0 and item in catalog and 1 <= rating <= 5 and timestamp >= 0, "raw_rating_domain")
            identity = f"{user}:{item}:{timestamp}"
            row = (identity, user, item, rating, timestamp)
            raw_count += 1
            if identity in unique:
                require(unique[identity] == row, "conflicting_raw_duplicate")
                duplicates += 1
            else:
                unique[identity] = row
    cold_order = sorted(catalog, key=lambda item: (hashlib.sha256(f"{config['seed']}:{item}".encode("ascii")).hexdigest(), item))
    cut = config["val_cold_count"]
    val_cold = set(cold_order[:cut])
    test_cold = set(cold_order[cut:cut + config["test_cold_count"]])
    grouped = {key: [] for key in ("train", "val", "test", "train_cold", "val_test_cold", "test_val_cold")}
    for row in unique.values():
        _, _, item, _, timestamp = row
        if timestamp < config["train_end"]:
            part = "train_cold" if item in val_cold | test_cold else "train"
        elif timestamp < config["val_end"]:
            part = "val_test_cold" if item in test_cold else "val"
        else:
            part = "test_val_cold" if item in val_cold else "test"
        grouped[part].append(row)
    for values in grouped.values():
        values.sort(key=lambda row: (row[4], row[1], row[2], row[0]))
    return catalog, grouped, val_cold, test_cold, raw_count, duplicates


def event_hash(rows):
    digest = hashlib.sha256()
    for identity, user, item, rating, timestamp in rows:
        digest.update(canonical({"event_id": identity, "user_id": user, "item_id": item,
                                 "rating": rating, "timestamp": timestamp}) + b"\n")
    return digest.hexdigest()


def history_oracle(root, train, threshold, maximum):
    positive = defaultdict(list)
    seen = defaultdict(set)
    for identity, user, item, rating, timestamp in train:
        seen[user].add(item)
        if rating >= threshold:
            positive[user].append((timestamp, item, identity))
    times = {user: [r[0] for r in rows] for user, rows in positive.items()}
    # Production history is only the subject of an exhaustive differential
    # check. Neither metrics nor this independent prefix oracle call it.
    sys.path.insert(0, str(root / "src"))
    from rolerec.data import Rating
    from rolerec.ranking_data import PositiveHistoryIndex
    subject = PositiveHistoryIndex((Rating(*row) for row in train), threshold, maximum)
    empty = used = 0
    for _, user, _, _, timestamp in train:
        user_rows = positive.get(user, ())
        end = bisect_left(times.get(user, ()), timestamp)
        expected = tuple(row[1] for row in user_rows[max(0, end - maximum):end])
        require(all(row[0] < timestamp for row in user_rows[max(0, end - maximum):end]), "oracle_prefix_not_strict")
        require(subject.prefix(user, timestamp) == expected, "production_prefix_differs_from_raw_oracle")
        empty += not expected
        used += len(expected)
    frozen = {user: tuple(row[1] for row in rows[-maximum:]) for user, rows in positive.items()}
    require(all(subject.frozen(user) == frozen.get(user, ()) for user in seen), "production_frozen_history_mismatch")
    require(subject.train_events_sha256 == event_hash(train), "history_train_hash_mismatch")
    return seen, frozen, {"checked_train_events": len(train), "empty_prefix_histories": empty,
                          "positive_history_events_used": used, "strict_timestamp": True,
                          "production_used_only_as_subject_against_raw_bisect_oracle": True}


def verify_observed(rows, expected, phase_summary, seen, cold, threshold):
    raw = {row[0]: row for row in expected}
    require(len(rows) == len(raw), "observed_count_mismatch")
    encountered = set()
    grouped = {name: [] for name in SLICE_NAMES}
    for row in rows:
        identity = row["event_id"]
        require(identity in raw and identity not in encountered, "observed_identity_mismatch")
        encountered.add(identity)
        _, user, item, rating, timestamp = raw[identity]
        require((row["user_id"], row["item_id"], row["rating"], row["timestamp"], row["label"]) ==
                (user, item, rating, timestamp, int(rating >= threshold)), "observed_raw_fields_mismatch")
        label, logit = int(rating >= threshold), row["logit"]
        require(type(logit) in (int, float) and math.isfinite(logit), "nonfinite_observed_logit")
        probability = 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))
        close(row["probability"], probability, "observed_probability_mismatch")
        item_slice = "cold_item" if item in cold else "warm_item"
        user_slice = "existing_user" if user in seen else "new_user"
        require((row["item_slice"], row["user_slice"]) == (item_slice, user_slice), "observed_slice_mismatch")
        for name in slices(item_slice, user_slice):
            grouped[name].append((user, label, logit))
    max_error = 0.
    aggregates = {}
    for name, values in grouped.items():
        actual = phase_summary["slices"][name]
        require(actual["count"] == len(values) and actual["pos"] == sum(r[1] for r in values)
                and actual["neg"] == len(values) - sum(r[1] for r in values), "observed_slice_count_mismatch")
        recomputed = observed_statistics(values)
        for metric in ("auc", "gauc", "logloss"):
            max_error = max(max_error, close(actual["metrics"][metric], recomputed[metric], "observed_metric_mismatch"))
        for key, value in recomputed["coverage"].items():
            found = actual["gauc_coverage"][key]
            if type(value) is float or value is None:
                close(found, value, "gauc_coverage_mismatch")
            else:
                require(found == value, "gauc_coverage_mismatch")
        aggregates[name] = {"events": len(values), **recomputed}
    require(phase_summary["query_count"] == len(rows), "observed_query_count_mismatch")
    return {"slices": aggregates, "maximum_absolute_metric_error": max_error}


def verify_ranking(rows, expected, phase_summary, seen, catalog, cold, opposite, ks, threshold):
    raw = {row[0]: row for row in expected if row[3] >= threshold}
    require(len(rows) == len(raw), "ranking_count_mismatch")
    allowed = catalog - opposite
    encountered = set()
    grouped = {name: [] for name in SLICE_NAMES}
    counts = []
    for row in rows:
        identity = row["event_id"]
        require(identity in raw and identity not in encountered, "ranking_identity_mismatch")
        encountered.add(identity)
        _, user, target, _, timestamp = raw[identity]
        require((row["user_id"], row["target_item_id"], row["timestamp"]) == (user, target, timestamp), "ranking_raw_fields_mismatch")
        user_seen = seen.get(user, set())
        count = len(allowed) - len(allowed & user_seen) + int(target in user_seen)
        require(row["candidate_count"] == count, "candidate_count_mismatch")
        rank, top = row["target_rank"], row["top_k"]
        require(type(rank) is int and 1 <= rank <= count, "ranking_rank_bounds")
        require(len(top) == min(max(ks), count) and len(set(top)) == len(top), "ranking_topk_shape")
        require(all(item in allowed and (item not in user_seen or item == target) for item in top), "ranking_topk_membership")
        require((rank <= len(top) and top[rank - 1] == target) or (rank > len(top) and target not in top), "ranking_target_position")
        require(type(row["target_score"]) in (int, float) and math.isfinite(row["target_score"]), "ranking_score_finite")
        values = {}
        for k in ks:
            values[f"recall@{k}"] = float(rank <= k)
            values[f"ndcg@{k}"] = 1 / math.log2(rank + 1) if rank <= k else 0.
        require(set(row["metrics"]) == set(values), "ranking_metric_keys")
        for key, value in values.items():
            close(row["metrics"][key], value, "ranking_row_metric_mismatch")
        item_slice = "cold_item" if target in cold else "warm_item"
        user_slice = "existing_user" if user in seen else "new_user"
        require((row["item_slice"], row["user_slice"]) == (item_slice, user_slice), "ranking_slice_mismatch")
        for name in slices(item_slice, user_slice):
            grouped[name].append(values)
        counts.append(count)
    aggregates = {}
    max_error = 0.
    for name, values in grouped.items():
        actual = phase_summary["slices"][name]
        require(actual["count"] == len(values), "ranking_slice_count_mismatch")
        metrics = {}
        for k in ks:
            for key in (f"recall@{k}", f"ndcg@{k}"):
                expected_value = math.fsum(row[key] for row in values) / len(values) if values else None
                max_error = max(max_error, close(actual["metrics"][key], expected_value, "ranking_aggregate_mismatch"))
                metrics[key] = expected_value
        aggregates[name] = {"queries": len(values), "metrics": metrics}
    require(phase_summary["query_count"] == len(rows), "ranking_query_count_mismatch")
    return {"slices": aggregates, "candidate_count_min": min(counts) if counts else None,
            "candidate_count_max": max(counts) if counts else None,
            "maximum_absolute_metric_error": max_error,
            "scope": "all ranks-to-metrics and raw-input candidate membership/counts; no full neural reranking"}


def parameter_hash(state):
    digest = hashlib.sha256()
    for name, entry in sorted(state.items()):
        require(entry["dtype"] == "float32" and all(math.isfinite(v) for v in entry["values"]), "checkpoint_parameter_finite")
        require(math.prod(entry["shape"]) == len(entry["values"]), "checkpoint_shape")
        digest.update(canonical([name, entry["shape"], "float32"]))
        digest.update(struct.pack(f"<{len(entry['values'])}f", *entry["values"]))
    return digest.hexdigest()


def manual_logits(checkpoint, features, frozen, predictions, cold):
    """Direct linear/ReLU/weighted-sum math on three local examples, no model API."""
    import torch
    torch.set_num_threads(1)
    state = {name: torch.tensor(row["values"], dtype=torch.float32).reshape(row["shape"])
             for name, row in checkpoint["state_dict"].items()}
    user_index = {value: i + 1 for i, value in enumerate(checkpoint["user_ids"])}
    item_index = {value: i + 1 for i, value in enumerate(checkpoint["item_ids"])}
    candidates = [r for r in predictions if r["item_id"] in cold and r["user_id"] in user_index][:3]
    # Synthetic cold targets may be new users only; still audit real content
    # handling, and explicitly report how many examples have a known user.
    if not candidates:
        candidates = [r for r in predictions if r["item_id"] in cold][:3]
    require(bool(candidates), "no_cold_manual_examples")
    d = checkpoint["config"]["embedding_dim"]
    def linear(value, prefix):
        return torch.nn.functional.linear(value, state[prefix + ".weight"], state[prefix + ".bias"])
    def item_vector(item):
        ident = state["item_embedding.weight"][item_index.get(item, 0)]
        feature = torch.tensor(features[item], dtype=torch.float32)
        return torch.relu(linear(torch.cat((ident, feature)), "item_projection"))
    maximum = 0.
    for row in candidates:
        target = item_vector(row["item_id"])
        history_items = frozen.get(row["user_id"], ())
        if history_items:
            history = torch.stack([item_vector(item) for item in history_items])
            if checkpoint["model_kind"] == "mlp":
                interest = history.mean(0)
            else:
                tiled = target.expand_as(history)
                local = torch.cat((history, tiled, history - tiled, history * tiled), dim=-1)
                weights = linear(torch.relu(linear(local, "attention.0")), "attention.2")
                interest = (history * weights).sum(0)
        else:
            interest = torch.zeros(d)
        user = state["user_embedding.weight"][user_index.get(row["user_id"], 0)]
        value = linear(torch.relu(linear(torch.cat((user, target, interest)), "head.0")), "head.2").item()
        maximum = max(maximum, close(value, row["logit"], "manual_checkpoint_logit_mismatch", tolerance=2e-5))
    return {"samples": len(candidates), "known_user_samples": sum(r["user_id"] in user_index for r in candidates),
            "all_targets_cold": True, "maximum_absolute_logit_error": maximum,
            "tolerance_relative_or_absolute": 2e-5, "trained_or_loaded_production_model": False}


def audit(root, reference, result):
    record = load(reference)
    run_dir = reference.parent
    def passed(name, details):
        result["checks"].append({"name": name, "passed": True, "details": details})
        print(json.dumps({"check": name, "passed": True}, ensure_ascii=False), flush=True)
    require(record["status"] == "completed" and record["exit_code"] == 0 and record["working_tree_clean"] is True
            and record["source_unchanged_during_run"] is True and record["validation_only"] is False, "formal_run_not_clean_completed_full")
    require(set(record["datasets"]) == {"synthetic", "movielens"}, "formal_dataset_modes")
    require(all(step["exit_code"] == 0 and step["passed"] is True for step in record["steps"]), "failed_formal_step")
    test_step = next(step for step in record["steps"] if step["name"] == "tests")
    match = re.search(r"Ran (\d+) tests? in", (run_dir / test_step["stderr_path"]).read_text(encoding="utf-8"))
    require(match and int(match.group(1)) == test_step["tests_run"] > 0, "formal_test_count_not_genuine")
    result.update(reference_run=record["run_id"], reference_run_sha256=sha(reference), code_commit=record["code_commit"])
    passed("formal_status_and_raw_test_log", {"tests": test_step["tests_run"], "steps": len(record["steps"]),
           "raw_log_sha256": {step["name"]: {kind: sha(run_dir / step[kind + "_path"])
                               for kind in ("stdout", "stderr")} for step in record["steps"]}})
    commit = record["code_commit"]
    require(re.fullmatch("[0-9a-f]{40}", commit) is not None, "invalid_source_commit")
    manifest = load(run_dir / record["source_manifest_path"])
    for name, expected in manifest.items():
        require(hashlib.sha256(git_blob(root, commit, name)).hexdigest() == expected, "source_manifest_not_git_blob_byte_equal")
    # Only files imported as differential subjects need match current disk.
    for name in ("src/rolerec/data.py", "src/rolerec/ranking_data.py"):
        require(sha(root / name) == manifest[name], "history_subject_source_changed")
    passed("source_manifest_against_code_A_bytes", {"files": len(manifest), "EOL_normalization_used": False,
                                                   "current_documentation_not_used_as_source_identity": True})
    assets = json.loads(git_blob(root, commit, "data/manifests/bge-small-en-v1.5.json"))
    asset_dir = root / assets["default_local_path"]
    asset_hashes = {}
    for entry in assets["files"]:
        file = asset_dir / entry["path"]
        require(file.stat().st_size == entry["size_bytes"] and sha(file) == entry["sha256"], "BGE_asset_identity")
        asset_hashes[entry["path"]] = entry["sha256"]
    passed("actual_frozen_encoder_assets", {"files": len(asset_hashes), "model_id": assets["model_id"], "revision": assets["revision"]})
    for mode, info in record["datasets"].items():
        output = (root / info["output_path"]).resolve()
        require(output.is_relative_to((root / "data/processed").resolve()), "private_output_outside_ignored_directory")
        found = {p.relative_to(output).as_posix(): sha(p) for p in sorted(output.rglob("*")) if p.is_file()}
        require(found == info["artifacts_sha256"], "artifact_hash_mismatch")
        summary = load(output / "summary.json")
        require(load(run_dir / info["public_summary_path"]) == summary, "public_summary_differs")
        require(summary["input_unchanged_during_run"] is True, "input_stability_not_recorded")
        data_dir = root / ("data/raw/ml-1m" if mode == "movielens" else "data/samples/synthetic-ranking-day5")
        paths = {"ratings.dat": data_dir / "ratings.dat", "movies.dat": data_dir / "movies.dat",
                 "split_config": root / f"configs/{mode}_day2.json", "train_config": root / f"configs/{mode}_day5.json"}
        paths["dataset_manifest" if mode == "movielens" else "synthetic_provenance"] = (
            root / "data/manifests/movielens-1m.json" if mode == "movielens" else data_dir / "provenance.json")
        require({key: sha(path) for key, path in paths.items()} == info["input_sha256"] == summary["input_sha256"], "input_hash_mismatch")
        if mode == "movielens":
            pinned = json.loads(git_blob(root, commit, "data/manifests/movielens-1m.json"))
            require(all(sha(data_dir / name) == pinned["files"][name]["sha256"] for name in ("ratings.dat", "movies.dat")), "MovieLens_pinned_input_mismatch")
        passed(mode + "/artifacts_inputs_and_public_summary", {"artifacts": len(found), "inputs": len(paths),
                "real_user_rows_published": info["published_user_rows"] if mode == "movielens" else False})
        require(mode != "movielens" or info["published_user_rows"] is False, "real_rows_publication_flag")
        cfg = summary["split_config"]
        catalog, split, val_cold, test_cold, raw_count, duplicates = read_raw(data_dir, cfg)
        require(load(output / "split/cold_items.json") == {"val": sorted(val_cold), "test": sorted(test_cold)}, "cold_holdout_oracle_mismatch")
        for name, rows in split.items():
            filename = name + ".ids.txt" if name in ("train", "val", "test") else "excluded." + name + ".ids.txt"
            digest = hashlib.sha256()
            for row in rows:
                digest.update((row[0] + "\n").encode())
            require(sha(output / "split" / filename) == digest.hexdigest(), "split_full_identity_oracle_mismatch")
        require(summary["split"]["duplicates_removed"] == duplicates and sum(map(len, split.values())) == raw_count - duplicates, "raw_split_accounting")
        train = split["train"]
        threshold = cfg["positive_threshold"]
        seen, frozen, hist = history_oracle(root, train, threshold, summary["train_config"]["max_history"])
        require(not {row[2] for row in train} & (val_cold | test_cold), "cold_train_leak")
        passed(mode + "/full_raw_split_and_every_train_prefix", {"catalog_items": len(catalog), "raw_events": raw_count,
                  "duplicates_removed": duplicates, "split_counts": {k: len(v) for k, v in split.items()}, **hist})
        feature_rows = load(output / "features/features.json")
        feature_metadata = load(output / "features/metadata.json")
        feature_hash = hashlib.sha256(canonical(feature_rows)).hexdigest()
        features = {row[0]: row[1] for row in feature_rows}
        require(len(features) == len(feature_rows) and set(features) == catalog, "feature_catalog_mismatch")
        require(feature_hash == summary["feature_sha256"] == feature_metadata["feature_sha256"], "feature_cache_hash_mismatch")
        require(feature_metadata == summary["feature_metadata"] and feature_metadata["model_frozen"] is True
                and feature_metadata["encoder"]["asset_sha256"] == asset_hashes, "feature_frozen_asset_metadata_mismatch")
        require(all(len(row) == 384 and all(type(v) in (float, int) and math.isfinite(v) for v in row)
                    and abs(math.sqrt(math.fsum(v*v for v in row)) - 1) <= 1e-4 for row in features.values()), "feature_dimensions_or_norm")
        require(hashlib.sha256(canonical(load(output / "features/catalog_texts.json"))).hexdigest()
                == feature_metadata["catalog_text_sha256"], "feature_text_hash_mismatch")
        passed(mode + "/feature_cache_identity_and_frozen_assets", {"vectors": len(features), "dimension": 384,
               "feature_sha256": feature_hash, "BGE_reencoded_by_audit": False})
        model_prediction_identity = {}
        for kind, model in summary["models"].items():
            require(kind in ("mlp", "din"), "unexpected_model")
            history = model["history"]
            require(len(history) == summary["train_config"]["epochs"], "epoch_budget_mismatch")
            selection = min(history, key=lambda row: (-row["validation_gauc"], row["epoch"]))["epoch"]
            require(selection == model["selected_epoch"], "checkpoint_not_earliest_max_val_gauc")
            previous = model["initial_parameter_sha256"]
            for index, row in enumerate(history, 1):
                stats = row["training"]
                require(row["epoch"] == stats["epoch"] == index and math.isfinite(stats["loss"])
                        and stats["max_abs_gradient"] > 0 and stats["parameter_hash_before"] == previous
                        and stats["parameter_hash"] != previous, "training_update_evidence")
                require(stats["observed_events"] == len(train) and stats["positive_events"] == sum(r[3] >= threshold for r in train)
                        and stats["negative_events"] == sum(r[3] < threshold for r in train)
                        and stats["empty_prefix_histories"] == hist["empty_prefix_histories"]
                        and stats["positive_history_events_used"] == hist["positive_history_events_used"], "training_data_or_history_budget")
                validation_file = load(output / kind / f"validation-epoch-{index}/summary.json")
                require(validation_file["evaluated_phases"] == ["val"] and set(validation_file["phases"]) == {"val"}, "selection_has_test_phase")
                close(row["validation_gauc"], validation_file["phases"]["val"]["slices"]["all"]["metrics"]["gauc"], "selection_metric_source")
                previous = stats["parameter_hash"]
            require(previous == model["final_parameter_sha256"], "final_training_hash")
            checkpoint_path = output / model["checkpoint_path"]
            checkpoint = load(checkpoint_path)
            require(sha(checkpoint_path) == model["checkpoint_sha256"], "selected_checkpoint_file_hash")
            payload = {key: value for key, value in checkpoint.items() if key != "checkpoint_sha256"}
            require(hashlib.sha256(canonical(payload)).hexdigest() == checkpoint["checkpoint_sha256"], "checkpoint_payload_hash")
            require(checkpoint["train_events_sha256"] == event_hash(train) and checkpoint["item_features_sha256"] == feature_hash,
                    "checkpoint_training_feature_binding")
            require(checkpoint["config"] == summary["train_config"] and checkpoint["model_kind"] == kind
                    and checkpoint["completed_epochs"] == selection and checkpoint["positive_threshold"] == threshold, "checkpoint_configuration")
            require(checkpoint["user_ids"] == sorted(seen) and checkpoint["item_ids"] == sorted({r[2] for r in train}), "checkpoint_all_observed_vocabulary")
            require(parameter_hash(checkpoint["state_dict"]) == checkpoint["parameter_hash"] == model["selected_parameter_sha256"], "checkpoint_parameter_identity")
            d = checkpoint["config"]["embedding_dim"]
            require(all(v == 0 for name in ("user_embedding.weight", "item_embedding.weight")
                        for v in checkpoint["state_dict"][name]["values"][:d]), "unknown_padding_not_zero")
            passed(mode + "/" + kind + "/training_selection_checkpoint", {"epochs": len(history), "selected_epoch": selection,
                   "all_observed_training_events": len(train), "parameter_count": model["metadata"]["parameter_count"]})
            manual_candidates = []
            for phase, cold, opposite in (("val", val_cold, test_cold), ("test", test_cold, val_cold)):
                observed = lines(output / kind / "observed" / f"predictions.{phase}.jsonl")
                ranking = lines(output / kind / "ranking" / f"predictions.{phase}.jsonl")
                observed_result = verify_observed(observed, split[phase], model["observed"]["phases"][phase], seen, cold, threshold)
                ranking_result = verify_ranking(ranking, split[phase], model["ranking"]["phases"][phase], seen, catalog, cold, opposite,
                                                summary["ranking_ks"], threshold)
                identity = hashlib.sha256(canonical([[r["event_id"], r["target_item_id"], r["candidate_count"], r["item_slice"], r["user_slice"]]
                                                     for r in ranking])).hexdigest()
                if phase in model_prediction_identity:
                    require(model_prediction_identity[phase] == identity, "model_candidate_identity_disagrees")
                else:
                    model_prediction_identity[phase] = identity
                passed(mode + "/" + kind + "/" + phase + "/independent_observed_and_ranking_metrics",
                       {"observed": observed_result, "full_catalog_ranking": ranking_result})
                manual_candidates.extend(r for r in observed if r["item_id"] in cold)
            passed(mode + "/" + kind + "/manual_cold_checkpoint_logits",
                   manual_logits(checkpoint, features, frozen, manual_candidates, val_cold | test_cold))
        for phase, cold, opposite in (("val", val_cold, test_cold), ("test", test_cold, val_cold)):
            popularity = lines(output / "popularity" / f"predictions.{phase}.jsonl")
            recomputed = verify_ranking(popularity, split[phase], summary["popularity_ranking"]["phases"][phase], seen,
                                       catalog, cold, opposite, summary["ranking_ks"], threshold)
            passed(mode + "/popularity/" + phase + "/independent_rank_metrics", recomputed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = (args.repo_root.resolve() if args.repo_root else
            next(p for p in Path(__file__).resolve().parents if (p / "src/rolerec").is_dir()))
    reference = args.reference_run.resolve()
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    targets = [directory / name for name in ("audit_result.json", "stdout.txt", "stderr.txt")]
    if any(path.exists() for path in targets):
        parser.error("audit output already exists; preserve it and select a new --output-dir")
    result = {"schema_version": 1, "started_at": now(), "status": "running", "checks": [],
              "audit_script_sha256": sha(Path(__file__)), "python": sys.version,
              "command": sys.argv, "scope": "independent evidence checks, not formal IVV or new model training",
              "privacy": "aggregate results only; no observed user/item IDs, raw rows, texts or checkpoint weights published"}
    code = 1
    with targets[1].open("x", encoding="utf-8", newline="\n") as out, targets[2].open("x", encoding="utf-8", newline="\n") as err:
        with redirect_stdout(out), redirect_stderr(err):
            try:
                audit(root, reference, result)
                result["status"] = "completed"
                code = 0
            except Exception as exc:
                # Exception arguments can contain private rows/IDs; publish only
                # our fixed diagnostic codes and the exception class.
                safe_code = str(exc) if isinstance(exc, AuditFailure) else "unexpected_audit_exception"
                result.update(status="failed", error={"type": type(exc).__name__, "code": safe_code})
                print(json.dumps(result["error"]), file=sys.stderr, flush=True)
    result.update(finished_at=now(), exit_code=code, checks_passed=len(result["checks"]),
                  stdout_sha256=sha(targets[1]), stderr_sha256=sha(targets[2]),
                  audit_script_unchanged=sha(Path(__file__)) == result["audit_script_sha256"])
    with targets[0].open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "exit_code": code, "checks_passed": result["checks_passed"],
                      "result_path": str(targets[0])}, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
