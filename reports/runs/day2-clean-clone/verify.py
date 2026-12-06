"""Actual independent checkout verification; local observed rows are not copied."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--ca-bundle", type=Path)
args = parser.parse_args()
here = Path(__file__).resolve().parent
root = here.parents[2]
expected = "aaf723554a008f52dac091e3f8dd63c8a4afbdea"
reference = root / "reports/runs/20261206T113810899036+0800-day2"
if (here / "verification.json").exists():
    raise SystemExit("Refusing to overwrite existing clean-clone evidence.")
checkout = Path(tempfile.mkdtemp(prefix="rolerec-day2-")) / "RoleRec-LLM"
now = lambda: datetime.now(timezone(timedelta(hours=8))).isoformat()
record = {"schema_version": 1, "is_template": False, "status": "running",
          "started_at": now(), "expected_commit": expected, "clone_path": str(checkout), "steps": []}


def execute(name, command, cwd):
    step = {"name": name, "command": command, "started_at": now()}
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, timeout=120)
        (here / f"{name}.stdout.txt").write_bytes(result.stdout)
        (here / f"{name}.stderr.txt").write_bytes(result.stderr)
        step["exit_code"] = result.returncode
    except subprocess.TimeoutExpired as exc:
        (here / f"{name}.stdout.txt").write_bytes(exc.stdout or b"")
        (here / f"{name}.stderr.txt").write_bytes(exc.stderr or b"")
        step["exit_code"] = 124
    step["finished_at"] = now()
    record["steps"].append(step)
    if step["exit_code"]:
        raise RuntimeError(f"{name} failed with exit code {step['exit_code']}")


try:
    execute("clone", ["git", "clone", "--quiet", "https://github.com/FishBall30/RoleRec-LLM.git", str(checkout)], root)
    execute("checkout", ["git", "checkout", "--quiet", "--detach", expected], checkout)
    record["actual_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    assert record["actual_commit"] == expected
    execute("tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"], checkout)
    fetch = [sys.executable, "scripts/fetch_movielens.py"]
    if args.ca_bundle:
        fetch.extend(["--ca-bundle", str(args.ca_bundle.resolve())])
    execute("fetch", fetch, checkout)
    for mode in ("synthetic", "movielens"):
        execute(mode, [sys.executable, "scripts/run_baseline.py", "--mode", mode,
                       "--output", f"data/processed/clean-{mode}"], checkout)
    execute("scaffold", [sys.executable, "scripts/check_scaffold.py"], checkout)
    formal = json.loads((reference / "run.json").read_text(encoding="utf-8"))
    comparisons = {}
    for mode in ("synthetic", "movielens"):
        output = checkout / f"data/processed/clean-{mode}"
        actual = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        original = json.loads((reference / f"{mode}.summary.json").read_text(encoding="utf-8"))
        paths = [name for name in formal["datasets"][mode]["artifacts_sha256"]
                 if name.startswith(("split/", "evaluation/"))]
        matched = all(hashlib.sha256((output / name).read_bytes()).hexdigest()
                      == formal["datasets"][mode]["artifacts_sha256"][name] for name in paths)
        comparisons[mode] = {"split_and_evaluation_match": actual["split"] == original["split"] and actual["evaluation"] == original["evaluation"],
                             "artifact_hashes_match": matched, "artifacts_compared": len(paths)}
        assert comparisons[mode]["split_and_evaluation_match"] and matched
    record["comparisons"] = comparisons
    record["working_tree_clean_after_checks"] = not subprocess.check_output(["git", "status", "--porcelain"], cwd=checkout).strip()
    assert record["working_tree_clean_after_checks"]
    record["status"] = "completed"
except Exception as exc:
    record["status"] = "failed"
    record["error"] = {"type": type(exc).__name__, "message": str(exc)}
finally:
    record["finished_at"] = now()
    record["exit_code"] = 0 if record["status"] == "completed" else 1
    (here / "verification.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))
raise SystemExit(record["exit_code"])
