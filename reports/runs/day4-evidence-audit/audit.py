"""Independent aggregate-only audit of completed Day 4 content retrieval.

No rolerec production module is imported and no training or BGE encoding runs.
The already independent Day 3 raw-data/split/metric audit helpers are reused
only after checking their bytes against Git A; their hash is recorded here.
Checkpoint scoring below directly applies torch linear/relu/normalize/dot.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
from itertools import zip_longest
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
ZONE = timezone(timedelta(hours=8))
LEGACY = "reports/runs/day3-evidence-audit/verify.py"
FORBIDDEN_KEYS = {"user_id", "user_ids", "event_id", "item_ids", "target_item_id", "top_k",
                  "candidate_ids", "state_dict", "item_features", "catalog_texts", "positive_counts"}


class AuditError(ValueError):
    pass


def need(value, message):
    if not value:
        # All messages are fixed diagnostics, never interpolated input rows.
        raise AuditError(message)


def now():
    return datetime.now(ZONE).isoformat()


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return sha_bytes(canonical(value))


def pairs(values):
    result = {}
    for key, value in values:
        need(key not in result, "duplicate JSON object key")
        result[key] = value
    return result


def invalid_constant(_):
    raise AuditError("nonfinite JSON numeric constant")


def parse(value):
    return json.loads(value, object_pairs_hook=pairs, parse_constant=invalid_constant)


def read(path):
    return parse(Path(path).read_text(encoding="utf-8"))


def inside(base, value):
    need(type(value) is str and not Path(value).is_absolute(), "unexpected absolute evidence path")
    path = (base / value).resolve()
    need(path.is_relative_to(base.resolve()), "evidence path escaped its root")
    return path


def hashes(folder):
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def git(*arguments, cwd=ROOT):
    return subprocess.check_output(["git", *arguments], cwd=cwd, stderr=subprocess.PIPE)


def public(value):
    if type(value) is dict:
        return not set(value).intersection(FORBIDDEN_KEYS) and all(public(v) for v in value.values())
    if type(value) is list:
        return all(public(v) for v in value)
    return not (type(value) is float and not math.isfinite(value))


def complete(record):
    need(record.get("status") == "completed" and record.get("exit_code") == 0, "run did not complete successfully")
    first, last = map(datetime.fromisoformat, (record["started_at"], record["finished_at"]))
    need(first.tzinfo is not None and last.tzinfo is not None and first <= last, "invalid run timestamps")
    for step in record.get("steps", []):
        need(step["exit_code"] == 0, "a recorded command failed")
        a, b = map(datetime.fromisoformat, (step["started_at"], step["finished_at"]))
        need(first <= a <= b <= last, "command timestamps are outside run")


class Audit:
    def __init__(self, reference, clone_run):
        self.reference_path, self.wrapper_path = reference.resolve(), clone_run.resolve()
        self.run, self.wrapper = read(reference), read(clone_run)
        self.run_dir, self.wrapper_dir = self.reference_path.parent, self.wrapper_path.parent
        self.commit = self.run["code_commit"]
        need(re.fullmatch("[0-9a-f]{40}", self.commit) is not None, "invalid formal source identity")
        self.clone = Path(self.wrapper["clone_path"]).resolve()
        need(self.clone.is_relative_to((ROOT / "artifacts").resolve()), "unexpected fresh clone path")
        self.cache, self.data = {}, {}

    def blob(self, path, commit=None):
        commit = commit or self.commit
        key = (commit, path)
        if key not in self.cache:
            inside(ROOT, path)
            self.cache[key] = git("show", commit + ":" + path)
        return self.cache[key]

    def execution(self):
        complete(self.run)
        complete(self.wrapper)
        need(self.run["working_tree_clean"] is True and self.run["source_snapshot_path"] is None
             and self.run["source_unchanged_during_run"] is True, "formal source was not clean and unchanged")
        need(self.wrapper["reference_run"] == self.run["run_id"] and self.wrapper["code_commit"] == self.commit, "clone and formal identity differ")
        for name in ("fresh_environment", "fresh_dataset_download", "fresh_model_download", "clean_before_training", "clone_working_tree_clean"):
            need(self.wrapper[name] is True, "fresh clone evidence is incomplete")
        for filename in ("before_training_git_status.txt", "after_training_git_status.txt"):
            need(not (self.wrapper_dir / filename).read_bytes().strip(), "clone source status was nonempty")
        expected = {"tests", "synthetic_train", "synthetic_split_rebuild", "movielens_train", "movielens_split_rebuild", "scaffold"}
        need({s["name"] for s in self.run["steps"]} == expected and len(self.run["steps"]) == len(expected), "formal steps differ from intended scope")
        test = next(s for s in self.run["steps"] if s["name"] == "tests")
        counts = []
        for raw_path in (self.run_dir / test["stderr_path"], self.wrapper_dir / "tests.stderr.txt"):
            raw = raw_path.read_text(encoding="utf-8")
            found = re.findall(r"Ran (\d+) tests? in", raw)
            need(len(found) == 1 and int(found[0]) > 0 and re.search(r"\nOK\s*$", raw), "raw unittest evidence is not a positive passing run")
            counts.append(int(found[0]))
        need(counts[0] == counts[1] == test["tests_run"] == self.wrapper["tests_run"], "formal and clone test counts differ")
        for step in self.run["steps"]:
            need(step["passed"] is True and (self.run_dir / step["stdout_path"]).is_file()
                 and (self.run_dir / step["stderr_path"]).is_file(), "command output evidence missing")
        return {"formal_tests": counts[0], "clone_tests": counts[1], "formal_successful_steps": len(expected),
                "clone_successful_steps": len(self.wrapper["steps"]), "clean_source_and_fresh_clone_verified": True}

    def source(self):
        manifest = read(self.run_dir / self.run["source_manifest_path"])
        need(bool(manifest), "empty source manifest")
        differences = eol_only = 0
        for name, expected in manifest.items():
            blob, checked_out = self.blob(name), inside(self.clone, name).read_bytes()
            if sha_bytes(blob) != expected or sha_bytes(checked_out) != expected:
                differences += 1
                eol_only += int(blob != checked_out and blob.replace(b"\r\n", b"\n") == checked_out.replace(b"\r\n", b"\n"))
        need(differences == 0, "source Git A/manifest/clone byte mismatch; EOL-only differences are not accepted as byte identity")
        need(git("rev-parse", "HEAD", cwd=self.clone).decode().strip() == self.commit, "clone HEAD differs from A")
        need(not git("status", "--porcelain=v1", "--untracked-files=all", cwd=self.clone).strip(), "clone source is currently dirty")
        legacy_bytes = (ROOT / LEGACY).read_bytes()
        need(legacy_bytes == self.blob(LEGACY), "independent Day 3 audit helper differs from Git A")
        spec = importlib.util.spec_from_file_location("independent_day3_evidence_helpers", ROOT / LEGACY)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        self.legacy = helper
        self.legacy_sha = sha_bytes(legacy_bytes)
        return {"source_files_byte_equal": len(manifest), "byte_mismatches": differences, "eol_only_mismatches": eol_only,
                "independent_legacy_audit_sha256": self.legacy_sha, "production_algorithm_imports": 0,
                "current_worktree_docs_used_as_source_oracle": False}

    def assets_environment(self):
        manifest = parse(self.blob("data/manifests/bge-small-en-v1.5.json"))
        need(len(manifest["files"]) == 8, "unexpected BGE asset count")
        expected = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
        for base in (ROOT, self.clone):
            folder = inside(base, manifest["default_local_path"])
            need(hashes(folder) == expected, "BGE files differ from official pinned assets")
            for entry in manifest["files"]:
                path = inside(folder, entry["path"])
                need(path.stat().st_size == entry["size_bytes"], "BGE asset size differs")
                if "git_blob_sha1" in entry:
                    raw = path.read_bytes()
                    need(hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == entry["git_blob_sha1"], "small BGE file Git blob identity differs")
        download = read(self.wrapper_dir / "model-download/run.json")
        complete(download)
        need(download["model_id"] == manifest["model_id"] and download["revision"] == manifest["revision"], "downloaded BGE revision differs")
        need(len(download["files"]) == 8 and all(row["action"] == "downloaded_verified" for row in download["files"]), "clone did not freshly fetch every BGE asset")
        need({row["path"]: row["sha256"] for row in download["verified_files"]} == expected, "recorded BGE checksums differ")
        need(download["tls_certificate_verification"] is True and download["tls_hostname_verification"] is True, "asset TLS verification disabled")
        lock = self.blob("requirements/day4.lock.txt")
        normalize = lambda key: re.sub(r"[-_.]+", "-", key.lower())
        pins = {}
        for line in lock.decode().splitlines():
            if line and not line.startswith("#"):
                match = re.fullmatch(r"([^= ]+)==([^ ]+) --hash=sha256:([0-9a-f]{64})", line)
                need(match is not None, "invalid dependency hash lock")
                pins[normalize(match[1])] = match[2]
        need(len(pins) == 25, "expected 25 locked dependency wheels")
        env_dir = self.wrapper_dir / "environment"
        environment = read(env_dir / "run.json")
        complete(environment)
        need(sha(env_dir / "day4.lock.executed.txt") == sha_bytes(lock) == environment["lock_sha256"], "installed dependency lock differs from A")
        before = environment["environment_before"]
        need({normalize(name) for name in before["packages"]} == {"pip"}, "fresh venv had unexpected preinstalled packages")
        after = {normalize(name): version for name, version in environment["environment_after"]["packages"].items()}
        need(set(after) == set(pins) | {"pip"} and all(after[name].split("+")[0] == version for name, version in pins.items()), "installed package versions differ from lock")
        for phase in ("before", "after"):
            need(read(env_dir / ("environment_" + phase + ".stdout.txt")) == environment["environment_" + phase], "environment raw stdout differs")
        install = next(s for s in environment["steps"] if s["name"] == "install")
        need("--require-hashes" in install["command"] and "--isolated" in install["command"], "dependency installation did not enforce hashes")
        smoke = read(env_dir / "import_smoke.stdout.txt")
        need(smoke["torch"] == "2.15.0+cpu" and smoke["cuda_available"] is False, "unexpected training runtime")
        probe = "import json,sys,importlib.metadata as m;print(json.dumps({'prefix':sys.prefix,'packages':{d.metadata['Name']:d.version for d in m.distributions()}}))"
        actual = subprocess.run([str(self.clone / ".venv/Scripts/python.exe"), "-B", "-c", probe], capture_output=True, timeout=30)
        need(actual.returncode == 0, "clone environment inspection failed")
        actual_env = parse(actual.stdout)
        need(Path(actual_env["prefix"]).resolve() == self.clone / ".venv", "wrong clone interpreter prefix")
        need({normalize(name): version for name, version in actual_env["packages"].items()} == after, "clone packages changed after execution")
        self.asset_manifest, self.asset_hashes = manifest, expected
        return {"BGE_asset_files_verified_in_both_checkouts": 8, "fresh_BGE_downloads": 8,
                "pinned_dependency_count": len(pins), "CPU_torch_version": smoke["torch"],
                "model_weights_hash": expected["model.safetensors"], "BGE_forward_passes_in_audit": 0}

    def artifacts_inputs(self):
        need(set(self.run["datasets"]) == {"synthetic", "movielens"} == set(self.wrapper["matches"]), "both datasets are required")
        manifest = parse(self.blob("data/manifests/day4_baseline.json"))
        for entry in manifest["files"].values():
            need(sha(inside(ROOT, entry["path"])) == entry["sha256"]
                 and sha_bytes(self.blob(entry["path"], manifest["source_evidence_commit"])) == entry["sha256"], "Day 3 baseline evidence differs")
        self.old_run = read(inside(ROOT, manifest["files"]["run.json"]["path"]))
        complete(self.old_run)
        need(self.old_run["code_commit"] == manifest["source_code_commit"] and self.old_run["run_id"] == manifest["source_run_id"], "baseline producing run identity differs")
        need(self.old_run["working_tree_clean"] is True and self.old_run["source_unchanged_during_run"] is True, "baseline source was dirty/changed")
        ml_manifest = parse(self.blob("data/manifests/movielens-1m.json"))
        for base in (ROOT, self.clone):
            need(sha(base / "data/raw/ml-1m.zip") == ml_manifest["archive_sha256"], "MovieLens archive bytes differ")
            for name, entry in ml_manifest["files"].items():
                path = base / "data/raw/ml-1m" / name
                need(sha(path) == entry["sha256"] and path.stat().st_size == entry["bytes"], "original MovieLens file differs")
        downloaded = read(self.clone / "data/raw/download.json")
        need(downloaded["archive_sha256"] == ml_manifest["archive_sha256"] and downloaded["users_dat_extracted"] is False, "fresh dataset download record differs")
        details = {}
        for mode, info in self.run["datasets"].items():
            output = inside(ROOT, info["output_path"])
            need(output.is_relative_to((ROOT / "data/processed").resolve()), "user-level artifacts escaped ignored storage")
            actual = hashes(output)
            match = self.wrapper["matches"][mode]
            clone_output = Path(match["output_path"]).resolve()
            need(clone_output.is_relative_to(self.clone / "data/processed"), "clone artifact path escaped ignored storage")
            need(actual == info["artifacts_sha256"] == match["artifacts_sha256"] == hashes(clone_output), "formal/clone artifact bytes differ")
            need(match["all_bytes_identical"] is True and match["mismatches"] == [] and match["artifacts_compared"] == len(actual), "wrapper artifact comparison is inaccurate")
            summary = read(output / "summary.json")
            need(summary == read(self.run_dir / info["public_summary_path"]), "public aggregate differs from private summary")
            raw = ROOT / ("data/raw/ml-1m" if mode == "movielens" else "data/samples/synthetic-ml1m")
            inputs = {"ratings.dat": sha(raw / "ratings.dat"), "movies.dat": sha(raw / "movies.dat"),
                      "split_config": sha_bytes(self.blob(f"configs/{mode}_day2.json")),
                      "train_config": sha_bytes(self.blob(f"configs/{mode}_day4.json"))}
            if mode == "movielens":
                inputs["dataset_manifest"] = sha_bytes(self.blob("data/manifests/movielens-1m.json"))
            else:
                inputs["synthetic_provenance"] = sha(raw / "provenance.json")
                need(read(raw / "provenance.json")["data_origin"] == "synthetic", "demo input is not declared synthetic")
            need(inputs == info["input_sha256"] == summary["input_sha256"], "raw input/config hash map differs")
            old = read(inside(ROOT, manifest["files"][mode + ".summary.json"]["path"]))
            self.data[mode] = {"output": output, "summary": summary, "old": old, "raw": raw, "clone_output": clone_output}
            details[mode] = {"artifact_files_byte_equal": len(actual), "raw_and_config_hashes_verified": len(inputs)}
        self.baseline_manifest = manifest
        return details

    def splits(self):
        result = {}
        for mode, entry in self.data.items():
            state, reconstructed, aggregate = self.legacy.independent_split(mode, entry["summary"]["config"], entry["output"])
            need(reconstructed == entry["summary"]["split"] == entry["old"]["split"], "independent/Day 3/Day 4 split differs")
            rebuilt = entry["output"].parent / (mode + "-split-rebuild")
            need(read(rebuilt / "summary.json")["split"] == reconstructed, "separate split reconstruction differs")
            need(hashes(rebuilt / "split") == hashes(entry["output"] / "split"), "independent split file bytes differ")
            all_cold = state["val_cold"] | state["test_cold"]
            need(not set(state["positive_counts"]) & all_cold and all(not seen & all_cold for seen in state["seen"].values()), "cold item interaction entered training")
            entry["state"] = state
            result[mode] = {**aggregate, "cold_training_interactions": 0, "cold_training_positive_ids": 0,
                            "fixed_Day3_split_matches": True}
        return result

    def feature_cache(self):
        result = {}
        for mode, entry in self.data.items():
            output, summary = entry["output"], entry["summary"]
            texts = []
            for line in (entry["raw"] / "movies.dat").read_text(encoding="latin-1").splitlines():
                identity, title, genres = line.split("::")
                texts.append([int(identity), f'Title: {title.strip()}. Genres: {", ".join(sorted(genres.split("|")))}.'])
            texts.sort(key=lambda row: row[0])
            saved_texts = read(output / "features/catalog_texts.json")
            need(texts == saved_texts, "BGE text contains data beyond original title/genres or omits metadata")
            features = read(output / "features/features.json")
            metadata = read(output / "features/metadata.json")
            ids = [row[0] for row in features]
            need(ids == sorted(entry["state"]["catalog"]) and len(ids) == len(set(ids)), "feature catalog IDs differ")
            max_norm_error = 0.
            for _, vector in features:
                need(type(vector) is list and len(vector) == 384 and all(type(v) in (int, float) and math.isfinite(v) for v in vector), "invalid fixed BGE feature vector")
                error = abs(math.sqrt(math.fsum(v * v for v in vector)) - 1.)
                max_norm_error = max(max_norm_error, error)
                need(error <= 1e-4, "feature norm exceeds contract")
            need((output / "features/features.json").read_bytes() == canonical(features) + b"\n", "feature file is not canonical JSON")
            need(digest(features) == metadata["feature_sha256"] == summary["item_features_sha256"], "feature cache canonical digest differs")
            need(digest(texts) == metadata["catalog_text_sha256"] and digest(metadata) == summary["feature_metadata_sha256"], "feature metadata/text hashes differ")
            need(metadata == summary["feature_metadata"] == summary["training_metadata"]["feature_metadata"], "feature metadata changed between encoding/training")
            encoder = metadata["encoder"]
            need(encoder["model_id"] == self.asset_manifest["model_id"] and encoder["revision"] == self.asset_manifest["revision"]
                 and encoder["pooling"] == "cls" and encoder["normalization"] == "l2" and encoder["dimension"] == 384
                 and encoder["asset_sha256"] == self.asset_hashes, "encoder profile differs from pinned BGE")
            need(metadata["model_frozen"] is True and metadata["inference"] == {"device": "cpu", "dtype": "float32", "threads": 1,
                 "batch_size": 32, "max_length": 128, "truncation": False, "attention_implementation": "eager"}, "encoder freezing/inference declaration differs")
            need(metadata["token_length"]["truncated_items"] == 0 and metadata["token_length"]["max"] <= 128, "content text was truncated")
            need(summary["frozen_features_unchanged_during_training"] is True and summary["model_scope"]["text_encoder_finetuned"] is False
                 and summary["training_metadata"]["content_encoder_trained"] is False
                 and summary["training_metadata"]["content_features_trainable"] is False, "frozen encoder claim differs")
            entry["features"], entry["feature_metadata"] = dict(features), metadata
            result[mode] = {"encoded_catalog_items": len(features), "dimension": 384, "maximum_L2_norm_error": max_norm_error,
                            "feature_sha256": digest(features), "input_is_original_title_and_genres_only": True,
                            "BGE_assets_unchanged_and_frozen_features_bound_to_training": True}
        return result

    def training(self):
        result = {}
        tree = ast.parse(self.blob("scripts/train_content_retriever.py"))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "evaluate_retriever"]
        need(len(calls) == 2, "selection/final evaluation call structure changed")
        phase_calls = [call for call in calls if any(key.arg == "phases" for key in call.keywords)]
        need(len(phase_calls) == 1 and ast.literal_eval(next(key.value for key in phase_calls[0].keywords if key.arg == "phases")) == ("val",), "selection accesses test phase")
        for mode, entry in self.data.items():
            summary, output, state = entry["summary"], entry["output"], entry["state"]
            stats = self.legacy.audit_training(summary, output, state)
            selected = summary["selection"]["selected_epoch"]
            checkpoint, count = self.legacy.checkpoint_hash(output / f"checkpoint-epoch-{selected}.json")
            need(checkpoint["format"] == "rolerec_content_two_tower_json" and checkpoint["feature_dimension"] == 384, "wrong hybrid checkpoint type/dimension")
            need(dict(checkpoint["item_features"]) == entry["features"] and checkpoint["feature_metadata"] == entry["feature_metadata"], "selected checkpoint altered frozen features/metadata")
            feature_hash, metadata_hash = digest(checkpoint["item_features"]), digest(checkpoint["feature_metadata"])
            binding = digest({"item_features_sha256": feature_hash, "feature_metadata_sha256": metadata_hash})
            need(feature_hash == checkpoint["item_features_sha256"] == summary["item_features_sha256"]
                 and metadata_hash == checkpoint["feature_metadata_sha256"] == summary["feature_metadata_sha256"]
                 and binding == checkpoint["feature_binding_sha256"] == summary["training_metadata"]["feature_binding_sha256"], "checkpoint feature/metadata binding differs")
            expected_keys = {tower + ".embedding.weight" for tower in ("user", "item")}
            expected_keys |= {tower + f".projection.{layer}.{parameter}" for tower in ("user", "item") for layer in (0, 2) for parameter in ("weight", "bias")}
            need(set(checkpoint["state_dict"]) == expected_keys, "checkpoint contains unexpected learned encoder/content tensors")
            need(checkpoint["state_dict"]["item.embedding.weight"]["shape"][0] == len(state["positive_counts"]), "cold item got a learned ID embedding")
            need(not set(checkpoint["item_ids"]) & (state["val_cold"] | state["test_cold"]), "held-out ID entered train vocabulary")
            need(summary["training_metadata"]["parameter_count"] == count, "parameter count differs from checkpoint")
            for path in output.glob("checkpoint-epoch-*.json"):
                other = read(path)
                need(digest(other["item_features"]) == feature_hash and digest(other["feature_metadata"]) == metadata_hash, "frozen features changed between saved checkpoints")
            entry["checkpoint"] = checkpoint
            result[mode] = {**stats, "frozen_checkpoint_feature_binding": True, "learned_BGE_tensors": 0,
                            "cold_item_ID_parameters": 0, "selection_test_label_evaluations": 0}
        return result

    def metrics(self):
        result = {}
        for mode, entry in self.data.items():
            recomputed = self.legacy.audit_predictions(entry["output"], entry["summary"], entry["state"])
            old_info = self.old_run["datasets"][mode]
            old_output = inside(ROOT, old_info["output_path"])
            aligned = {}
            for phase in ("val", "test"):
                name = f"evaluation/predictions.{phase}.jsonl"
                old_path = old_output / name
                need(old_path.is_file() and sha(old_path) == old_info["artifacts_sha256"][name], "original Day 3 local predictions are absent or changed")
                count = 0
                paired = {str(k): {"both_hit": 0, "content_only": 0, "id_only": 0, "both_miss": 0} for k in (20, 50)}
                with (entry["output"] / name).open(encoding="utf-8") as new, old_path.open(encoding="utf-8") as old:
                    for a, b in zip_longest(new, old):
                        need(a is not None and b is not None, "Day 3/4 prediction counts differ")
                        current, previous = parse(a), parse(b)
                        keys = ("event_id", "user_id", "target_item_id", "timestamp", "candidate_count", "user_slice", "item_slice")
                        need(all(current[key] == previous[key] for key in keys), "Day 3/4 query candidate or slice protocol differs")
                        for k in (20, 50):
                            a_hit, b_hit = current["target_rank"] <= k, previous["target_rank"] <= k
                            category = "both_hit" if a_hit and b_hit else "content_only" if a_hit else "id_only" if b_hit else "both_miss"
                            paired[str(k)][category] += 1
                        count += 1
                aligned[phase] = {"queries_aligned_to_fixed_ID_baseline": count, "paired_hits_against_ID_baseline": paired}
            result[mode] = {"independent_all_slice_metric_recalculation": recomputed, "fixed_baseline_query_alignment": aligned}
        return result

    def manual_scores(self):
        import torch
        from torch.nn import functional as F
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        result = {}
        for mode, entry in self.data.items():
            checkpoint = entry["checkpoint"]
            tensors = {name: torch.tensor(spec["values"], dtype=torch.float32).reshape(spec["shape"]) for name, spec in checkpoint["state_dict"].items()}
            user_index = {value: i for i, value in enumerate(checkpoint["user_ids"])}
            dim = checkpoint["config"]["dim"]
            examined, maximum_error, seen_pairs = 0, 0., set()
            with (entry["output"] / "evaluation/predictions.test.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    row = parse(line)
                    user, target = row["user_id"], row["target_item_id"]
                    if user not in user_index or target not in entry["state"]["test_cold"] or (user, target) in seen_pairs:
                        continue
                    need(target not in checkpoint["item_ids"], "manual cold target has a learned ID row")
                    def project(prefix, values):
                        hidden = F.relu(F.linear(values, tensors[prefix + ".projection.0.weight"], tensors[prefix + ".projection.0.bias"]))
                        return F.normalize(F.linear(hidden, tensors[prefix + ".projection.2.weight"], tensors[prefix + ".projection.2.bias"]), p=2, dim=-1, eps=1e-12)
                    with torch.inference_mode():
                        user_vector = project("user", tensors["user.embedding.weight"][user_index[user]])
                        item_input = torch.cat((torch.zeros(dim), torch.tensor(entry["features"][target], dtype=torch.float32)))
                        item_vector = project("item", item_input)
                        computed = float(torch.dot(user_vector, item_vector).clamp(-1, 1))
                    need(math.isfinite(computed) and math.isclose(computed, row["target_score"], rel_tol=0, abs_tol=2e-6), "manual cold checkpoint score differs from stored prediction")
                    maximum_error = max(maximum_error, abs(computed - row["target_score"]))
                    seen_pairs.add((user, target))
                    examined += 1
                    if examined == 3:
                        break
            need(examined == 3 if mode == "movielens" else examined > 0, "insufficient independent cold-target scoring probes")
            result[mode] = {"known_user_cold_target_scores_recomputed": examined, "maximum_absolute_score_error": maximum_error,
                            "absolute_tolerance": 2e-6, "cold_ID_input_was_fixed_zero": True,
                            "method": "checkpoint float32 linear/relu/normalize/dot; no ContentTrainer or production scorer"}
        return result

    def comparison_privacy(self):
        result = {}
        for mode, entry in self.data.items():
            summary, old = entry["summary"], entry["old"]
            need(all(summary["input_sha256"][key] == old["input_sha256"][key] for key in ("ratings.dat", "movies.dat", "split_config")), "baseline raw inputs/split config differ")
            need(summary["train_config"] == old["train_config"] and summary["split"] == old["split"], "baseline hyperparameters or split differ")
            need(summary["evaluation"]["protocol"] == old["evaluation"]["protocol"] and summary["popularity"] == old["popularity"], "baseline candidate/metric/popularity protocol differs")
            stored = read(self.run_dir / (mode + ".baseline_comparison.json"))
            need(stored["reference"] == self.baseline_manifest and all(stored["checks"].values()), "comparison provenance/check declarations differ")
            for phase, value in old["evaluation"]["phases"].items():
                for name, baseline in value["slices"].items():
                    current = summary["evaluation"]["phases"][phase]["slices"][name]
                    need(current["count"] == baseline["count"], "comparison slice denominator differs")
                    expected = {"count": baseline["count"], "id_day3": baseline["metrics"], "id_bge_day4": current["metrics"],
                                "absolute_delta": {key: current["metrics"][key] - metric if metric is not None else None for key, metric in baseline["metrics"].items()}}
                    need(stored["phases"][phase][name] == expected, "reported content-vs-ID metric delta differs")
            result[mode] = {"same_raw_split_candidates_hyperparameters_and_metric_denominators": True,
                            "ID_baseline_is_frozen_historical_run": True,
                            "test_was_already_seen_in_previous_project_day": True}
        need(self.run["datasets"]["movielens"]["published_user_rows"] is False, "real user rows marked publishable")
        need(not (self.run_dir / "movielens").exists(), "real-data output copied to public reports")
        for mode in self.data:
            need(public(read(self.run_dir / (mode + ".summary.json"))) and public(read(self.run_dir / (mode + ".baseline_comparison.json"))), "published aggregate contains a forbidden user-level field")
        result["privacy"] = {"real_user_rows_checkpoint_vectors_and_text_not_written_by_audit": True,
                             "public_reports_checked_for_forbidden_record_fields": 4}
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", required=True, type=Path)
    parser.add_argument("--clone-run", required=True, type=Path)
    args = parser.parse_args()
    targets = [OUT / filename for filename in ("audit_result.json", "stdout.txt", "stderr.txt")]
    if any(path.exists() for path in targets):
        parser.error("prior audit outputs exist; preserve them and use a new directory for a corrected retry")
    started, tick, script_hash = now(), time.perf_counter(), sha(__file__)
    result = {"schema_version": 1, "started_at": started, "script_sha256": script_hash,
              "command": [sys.executable, str(Path(__file__).resolve()), "--reference-run", str(args.reference_run), "--clone-run", str(args.clone_run)],
              "status": "running", "checks": [],
              "limitations": ["No training or BGE forward pass is repeated by the audit.",
                  "Frozen BGE extraction is supported by pinned assets/source, fixed-feature hashes and byte-identical fresh-clone reproduction.",
                  "All query metrics are independently recalculated from stored ranks; three real cold-target scores are separately recomputed from checkpoint tensors.",
                  "Day 3 test results were already inspected; this comparison is not a new untouched benchmark."]}
    with targets[1].open("x", encoding="utf-8", newline="\n") as stdout, targets[2].open("x", encoding="utf-8", newline="\n") as stderr:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                original = {"formal": sha(args.reference_run), "clone_wrapper": sha(args.clone_run)}
                audit = Audit(args.reference_run, args.clone_run)
                for name in ("execution", "source", "assets_environment", "artifacts_inputs", "splits", "feature_cache", "training", "metrics", "manual_scores", "comparison_privacy"):
                    start, before = now(), time.perf_counter()
                    item = {"name": name, "started_at": start}
                    try:
                        details = getattr(audit, name)()
                        need(public(details), "audit attempted to publish a user-level field or nonfinite aggregate")
                        item.update(passed=True, details=details)
                    except Exception as exc:
                        # No traceback/unknown exception text: KeyError and model
                        # exceptions can contain a private identifier or input.
                        safe = str(exc) if isinstance(exc, (AuditError, getattr(getattr(audit, "legacy", None), "AuditError", AuditError))) else "unexpected audit exception; type retained, private values withheld"
                        item.update(passed=False, error_type=type(exc).__name__, error=safe)
                        print(json.dumps({"check": name, "error_type": type(exc).__name__, "message": safe}), file=sys.stderr, flush=True)
                    item.update(finished_at=now(), elapsed_seconds=time.perf_counter() - before)
                    result["checks"].append(item)
                    print(json.dumps({"check": name, "passed": item["passed"]}), flush=True)
                need(original == {"formal": sha(args.reference_run), "clone_wrapper": sha(args.clone_run)} and sha(__file__) == script_hash, "audit source or run records changed during execution")
                result.update(input_record_sha256=original, audited_code_commit=audit.commit,
                              independent_legacy_audit_sha256=getattr(audit, "legacy_sha", None), audit_source_and_inputs_unchanged=True)
                result["status"] = "completed" if all(row["passed"] for row in result["checks"]) else "failed"
            except Exception as exc:
                result.update(status="failed", error_type=type(exc).__name__, error=str(exc) if isinstance(exc, AuditError) else "audit initialization/finalization failed; private values withheld")
                print(json.dumps({"error_type": result["error_type"], "message": result["error"]}), file=sys.stderr)
            result.update(finished_at=now(), elapsed_seconds=time.perf_counter() - tick,
                          checks_passed=sum(row["passed"] for row in result["checks"]), checks_total=len(result["checks"]),
                          exit_code=0 if result["status"] == "completed" else 1)
            print(json.dumps({key: result[key] for key in ("status", "checks_passed", "checks_total", "exit_code")}), flush=True)
    result["stdout_sha256"], result["stderr_sha256"] = sha(targets[1]), sha(targets[2])
    need(public(result), "final audit result contains a prohibited record field")
    with targets[0].open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "exit_code": result["exit_code"], "result": str(targets[0])}))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
