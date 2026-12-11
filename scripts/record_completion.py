"""Archive one immutable completion-stage experiment; never publish private rows."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from record_run import ROOT, ZONE, now, git, sources
from record_day4 import hashes, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("enrichment", "multitask", "retrieval", "chain", "listwise"), required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--inference-python", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--generations", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument('--retrieval-dir',type=Path)
    parser.add_argument('--multitask-dir',type=Path)
    parser.add_argument('--features-dir',type=Path)
    parser.add_argument('--chain-dir',type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 14400:
        parser.error("timeout must be within 1..14400 seconds")
    if args.stage in ("enrichment",'listwise') and args.model_dir is None:
        parser.error("local inference requires --model-dir")
    if args.stage == 'retrieval' and (args.generations is None or args.teacher is None):
        parser.error('retrieval requires frozen --generations and --teacher')
    if args.stage == 'chain' and any(value is None for value in (args.retrieval_dir,args.multitask_dir,args.features_dir)):
        parser.error('chain requires --retrieval-dir --multitask-dir --features-dir')
    if args.stage == 'listwise' and args.chain_dir is None:
        parser.error('listwise requires --chain-dir')
    dirty = bool(git("status", "--porcelain=v1", "--untracked-files=all"))
    if dirty and not args.allow_dirty:
        parser.error("commit source before formal execution, or mark development --allow-dirty")
    run_id = datetime.now(ZONE).strftime("%Y%m%dT%H%M%S%f+0800-completion-") + args.stage
    directory = ROOT / "reports/runs" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    output = ROOT / "data/processed" / run_id
    before = sources()
    write_json(directory / "source_manifest.json", {p: hashlib.sha256(b).hexdigest() for p, b in before.items()})
    if dirty:
        for path, data in before.items():
            target = directory / "source_snapshot" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    record = {"schema_version": 1, "run_id": run_id, "stage": args.stage, "status": "running",
        "started_at": now(), "code_commit": git("rev-parse", "HEAD"), "working_tree_clean": not dirty,
        "source_manifest_path": "source_manifest.json", "steps": [], "outputs": {}}
    write_json(directory / "run.json", record)

    def execute(name, command):
        step = {"name": name, "command": command, "cwd": str(ROOT), "started_at": now(),
                "stdout_path": name + ".stdout.txt", "stderr_path": name + ".stderr.txt"}
        with (directory / step["stdout_path"]).open("xb") as out, (directory / step["stderr_path"]).open("xb") as err:
            try:
                step["exit_code"] = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                step["exit_code"] = 124
                err.write(b"\ncompletion recorder: timeout\n")
        step["finished_at"], step["passed"] = now(), step["exit_code"] == 0
        record["steps"].append(step)
        write_json(directory / "run.json", record)
        print(json.dumps({"run_id": run_id, "step": name, "exit_code": step["exit_code"]}), flush=True)
        if not step["passed"]:
            raise RuntimeError(name + " failed; raw logs retained")

    try:
        execute("tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"])
        if args.stage == "enrichment":
            commands = [("enrichment", [str(args.inference_python or sys.executable), "scripts/generate_enrichment.py",
                "--scope", "cold_tail_400", "--device", args.device, "--model-dir", str(args.model_dir.resolve()),
                "--output", str(output / "enrichment")])]
        elif args.stage == 'listwise':
            commands=[('listwise',[str(args.inference_python or sys.executable),'scripts/run_listwise.py','--chain-dir',str(args.chain_dir.resolve()),'--model-dir',str(args.model_dir.resolve()),'--device',args.device,'--output',str(output/'listwise')])]
        elif args.stage == 'chain':
            commands=[('chain',[sys.executable,'scripts/evaluate_retrieval_chain.py','--retrieval-dir',str(args.retrieval_dir.resolve()),'--multitask-dir',str(args.multitask_dir.resolve()),'--features-dir',str(args.features_dir.resolve()),'--output',str(output/'chain')])]
        elif args.stage == 'retrieval':
            commands = [
                ('features', [sys.executable, 'scripts/encode_completion_features.py', '--output', str(output / 'features'), '--generations', str(args.generations.resolve())]),
                ('retrieval', [sys.executable, 'scripts/train_retrieval_completion.py', '--features-dir', str(output / 'features'), '--teacher', str(args.teacher.resolve()), '--output', str(output / 'retrieval')]),
                ('ple_llm', [sys.executable, 'scripts/train_multitask.py', '--mode', 'movielens', '--features-dir', str(output / 'features/enriched'), '--models', 'din_ple', '--output', str(output / 'ple_llm')])]
        else:
            commands = [(mode, [sys.executable, "scripts/train_multitask.py", "--mode", mode,
                                "--output", str(output / mode)]) for mode in ("synthetic", "movielens")]
        for name, command in commands:
            execute(name, command)
            folder = output / name
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            write_json(directory / (name + ".summary.json"), summary)
            record["outputs"][name] = {"local_path": folder.relative_to(ROOT).as_posix(),
                "public_summary_path": name + ".summary.json", "artifacts_sha256": hashes(folder),
                "user_level_rows_published": False}
            write_json(directory / "run.json", record)
        execute("scaffold", [sys.executable, "scripts/check_scaffold.py"])
        if sources() != before:
            raise ValueError("source changed during run")
        record.update(status="completed", exit_code=0)
    except Exception as exc:
        record.update(status="failed", exit_code=1, error={"type": type(exc).__name__, "message": str(exc)})
    record.update(finished_at=now(), source_unchanged_during_run=sources() == before)
    write_json(directory / "run.json", record)
    print(json.dumps({"run_id": run_id, "status": record["status"], "exit_code": record["exit_code"]}), flush=True)
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
