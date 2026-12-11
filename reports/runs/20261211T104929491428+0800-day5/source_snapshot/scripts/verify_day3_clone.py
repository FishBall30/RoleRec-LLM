"""Reproduce a recorded run from GitHub, a fresh venv and a fresh data download."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from record_run import ROOT, ZONE, git, now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--ca-bundle', type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference_run.read_text(encoding='utf-8'))
    if reference['status'] != 'completed' or not reference['working_tree_clean']:
        parser.error('reference must be a successful clean-source run')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    clone = ROOT / 'artifacts' / datetime.now(ZONE).strftime('day3-clone-%Y%m%dT%H%M%S%f')
    record = {'started_at': now(), 'reference_run': reference['run_id'],
              'code_commit': reference['code_commit'], 'clone_path': str(clone),
              'fresh_environment': False, 'fresh_dataset_download': False, 'steps': [], 'matches': {}}
    write_json(args.output / 'run.json', record)
    def run(name, command, cwd):
        step = {'name': name, 'command': command, 'cwd': str(cwd), 'started_at': now()}
        with (args.output / (name + '.stdout.txt')).open('xb') as out, (args.output / (name + '.stderr.txt')).open('xb') as err:
            try:
                result = subprocess.run(command, cwd=cwd, stdout=out, stderr=err, timeout=1800)
                step['exit_code'] = result.returncode
            except subprocess.TimeoutExpired:
                step['exit_code'] = 124
                err.write(b'\nclone verifier: command timeout exceeded.\n')
        step['finished_at'] = now()
        record['steps'].append(step)
        write_json(args.output / 'run.json', record)
        if step['exit_code']:
            raise RuntimeError(f'{name} failed; output preserved')
    try:
        clone.parent.mkdir(parents=True, exist_ok=True)
        remote = git('remote', 'get-url', 'origin')
        run('clone', ['git', 'clone', '--no-checkout', remote, str(clone)], ROOT)
        run('checkout', ['git', 'checkout', '--detach', reference['code_commit']], clone)
        actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=clone, text=True).strip()
        if actual != reference['code_commit']:
            raise ValueError('clone checked out unexpected commit')
        run('venv', [sys.executable, '-m', 'venv', str(clone / '.venv')], clone)
        python = str(clone / '.venv/Scripts/python.exe')
        cert = ['--ca-bundle', str(args.ca_bundle.resolve())] if args.ca_bundle else []
        run('environment', [python, 'scripts/setup_day3.py', '--output', str(args.output / 'environment'), *cert], clone)
        record['fresh_environment'] = True
        if (clone / 'data/raw').exists():
            raise ValueError('data/raw unexpectedly exists before fresh download')
        run('fetch', [python, 'scripts/fetch_movielens.py', *cert], clone)
        record['fresh_dataset_download'] = True
        run('tests', [python, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py', '-v'], clone)
        for mode, info in reference['datasets'].items():
            output = clone / 'data/processed' / ('day3-reproduction-' + mode)
            run(mode, [python, 'scripts/train_retriever.py', '--mode', mode, '--output', str(output)], clone)
            actual_hashes = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(output.rglob('*')) if p.is_file()}
            expected = info['artifacts_sha256']
            mismatches = sorted(k for k in set(actual_hashes) | set(expected) if actual_hashes.get(k) != expected.get(k))
            record['matches'][mode] = {'artifacts_compared': len(expected), 'mismatches': mismatches,
                                       'all_bytes_identical': not mismatches, 'artifacts_sha256': actual_hashes}
            if mismatches:
                raise ValueError(f'{mode}: artifact mismatch; see run.json')
        run('scaffold', [python, 'scripts/check_scaffold.py'], clone)
        status = subprocess.check_output(['git', 'status', '--porcelain=v1', '--untracked-files=all'], cwd=clone, text=True)
        record['clone_working_tree_clean'] = not bool(status.strip())
        if status.strip():
            raise ValueError('clone source tree changed')
        record.update(status='completed', exit_code=0)
    except Exception as exc:
        record.update(status='failed', exit_code=1, error={'type': type(exc).__name__, 'message': str(exc)})
    record['finished_at'] = now()
    write_json(args.output / 'run.json', record)
    print(json.dumps(record, indent=2))
    return record['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
