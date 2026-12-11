"""Archive real Day 2 checks and aggregate results; keep observed user rows local."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ZONE = timezone(timedelta(hours=8))


def now() -> str:
    return datetime.now(ZONE).isoformat()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sources() -> dict[str, bytes]:
    names = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT).decode().split("\0")
    return {name: (ROOT / name).read_bytes() for name in sorted(set(names))
            if name and not name.startswith("reports/") and (ROOT / name).is_file()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "movielens", "both"), default="both")
    parser.add_argument("--allow-dirty", action="store_true", help="Save a development source snapshot.")
    parser.add_argument("--timeout", type=int, default=180, help="Per-command timeout, 1..600 seconds.")
    args = parser.parse_args()
    if not 1 <= args.timeout <= 600:
        parser.error("timeout must be in [1, 600]")
    dirty = bool(git("status", "--porcelain=v1", "--untracked-files=all"))
    if dirty and not args.allow_dirty:
        print("Commit source first; use --allow-dirty only for development with an archived source snapshot.", file=sys.stderr)
        return 2
    modes = ["synthetic", "movielens"] if args.mode == "both" else [args.mode]
    run_id = datetime.now(ZONE).strftime("%Y%m%dT%H%M%S%f+0800-day2")
    run_dir = ROOT / "reports/runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    inputs = sources()
    source_sha = {name: hashlib.sha256(content).hexdigest() for name, content in inputs.items()}
    write_json(run_dir / "source_manifest.json", source_sha)
    if dirty:
        for name, content in inputs.items():
            target = run_dir / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    record = {"schema_version": 1, "is_template": False, "run_id": run_id,
              "status": "running", "started_at": now(), "finished_at": None,
              "code_commit": git("rev-parse", "HEAD"), "working_tree_clean": not dirty,
              "source_snapshot_path": "source_snapshot" if dirty else None,
              "source_manifest_path": "source_manifest.json", "modes": modes,
              "environment": {"python": platform.python_version(), "os": platform.platform(),
                              "git": git("--version"), "dependencies": "Python standard library"},
              "model": "training-positive-frequency Popularity; no learned parameters",
              "seed": {mode: json.loads((ROOT / f"configs/{mode}_day2.json").read_text())["seed"] for mode in modes},
              "timeout_seconds_per_step": args.timeout, "steps": [], "datasets": {},
              "limitations": ["Ratings are preference proxies, not clicks or conversations.",
                              "Static all-catalog availability; artificial item holdouts, not natural launches.",
                              "Observed user-level predictions and event lists are local ignored artifacts.",
                              "No neural training, LLM, GPU, AUC/GAUC or online-effect measurement."]}
    write_json(run_dir / "run.json", record)
    all_passed = True

    def execute(name: str, command: list[str]) -> bool:
        step = {"name": name, "command": command, "started_at": now(),
                "stdout_path": name + ".stdout.txt", "stderr_path": name + ".stderr.txt"}
        with (run_dir / step["stdout_path"]).open("xb") as stdout, (run_dir / step["stderr_path"]).open("xb") as stderr:
            try:
                result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, timeout=args.timeout)
                step["exit_code"] = result.returncode
            except subprocess.TimeoutExpired:
                step["exit_code"] = 124
                step["timed_out"] = True
                stderr.write(b"\nrecord_run: subprocess exceeded configured timeout.\n")
        step.update(finished_at=now(), passed=step["exit_code"] == 0)
        if name == "tests":
            match = re.search(r"Ran (\d+) tests? in", (run_dir / step["stderr_path"]).read_text(encoding="utf-8", errors="replace"))
            step["tests_run"] = int(match.group(1)) if match else 0
            step["passed"] = step["passed"] and step["tests_run"] > 0
        record["steps"].append(step)
        write_json(run_dir / "run.json", record)
        return step["passed"]

    try:
        all_passed &= execute("tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"])
        for mode in modes:
            data_dir = ROOT / ("data/samples/synthetic-ml1m" if mode == "synthetic" else "data/raw/ml-1m")
            hashes = {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest() for name in ("ratings.dat", "movies.dat")}
            if mode == "movielens":
                pinned = json.loads((ROOT / "data/manifests/movielens-1m.json").read_text(encoding="utf-8"))
                if any(hashes[name] != pinned["files"][name]["sha256"] for name in hashes):
                    raise ValueError("MovieLens inputs differ from pinned manifest")
            output = (run_dir if mode == "synthetic" else ROOT / "data/processed" / run_id) / mode
            rebuild = output.parent / (mode + "-rebuild")
            record["datasets"][mode] = {"input_sha256": hashes, "output_path": str(output.relative_to(ROOT)),
                                         "published_user_rows": mode == "synthetic"}
            ok = execute(mode + "_baseline", [sys.executable, "scripts/run_baseline.py", "--mode", mode, "--output", str(output)])
            rebuilt = execute(mode + "_rebuild", [sys.executable, "scripts/prepare_data.py", "--mode", mode, "--output", str(rebuild)])
            all_passed &= ok and rebuilt
            if ok and rebuilt:
                report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                second = json.loads((rebuild / "summary.json").read_text(encoding="utf-8"))
                match = report["split"] == second["split"]
                record["datasets"][mode]["independent_split_rebuild_matches"] = match
                after = {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest() for name in hashes}
                record["datasets"][mode]["input_unchanged_during_run"] = after == hashes
                all_passed &= match and after == hashes
                record["datasets"][mode]["artifacts_sha256"] = {
                    path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(output.rglob("*")) if path.is_file()}
                # summary contains counts, hashes and metrics, no ratings or user lists.
                write_json(run_dir / (mode + ".summary.json"), report)
                record["datasets"][mode]["public_summary_path"] = mode + ".summary.json"
            write_json(run_dir / "run.json", record)
        all_passed &= execute("scaffold", [sys.executable, "scripts/check_scaffold.py"])
        unchanged = sources() == inputs
        record["source_unchanged_during_run"] = unchanged
        all_passed &= unchanged
    except Exception as exc:
        all_passed = False
        record["runner_error"] = {"type": type(exc).__name__, "message": str(exc)}
    record.update(status="completed" if all_passed else "failed", finished_at=now(), exit_code=0 if all_passed else 1)
    write_json(run_dir / "run.json", record)
    print(json.dumps({"run_id": run_id, "status": record["status"], "code_commit": record["code_commit"],
                      "working_tree_clean": not dirty, "steps": record["steps"],
                      "datasets": record["datasets"], "record": str(run_dir.relative_to(ROOT) / "run.json")}, ensure_ascii=False, indent=2))
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
