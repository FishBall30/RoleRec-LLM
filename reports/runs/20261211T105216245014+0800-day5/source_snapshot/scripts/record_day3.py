"""Archive Day 3 tests/training against a source commit; publish aggregates only."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

from record_run import ROOT, ZONE, git, now, sources, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic', 'movielens', 'both'), default='both')
    parser.add_argument('--allow-dirty', action='store_true')
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 7200:
        parser.error('timeout must be in [1, 7200] seconds')
    dirty = bool(git('status', '--porcelain=v1', '--untracked-files=all'))
    if dirty and not args.allow_dirty:
        print('Commit source first; --allow-dirty archives a development snapshot.', file=sys.stderr)
        return 2
    modes = ('synthetic', 'movielens') if args.mode == 'both' else (args.mode,)
    run_id = datetime.now(ZONE).strftime('%Y%m%dT%H%M%S%f+0800-day3')
    directory = ROOT / 'reports/runs' / run_id
    directory.mkdir(parents=True, exist_ok=False)
    before = sources()
    write_json(directory / 'source_manifest.json', {p: hashlib.sha256(b).hexdigest() for p, b in before.items()})
    if dirty:
        for name, content in before.items():
            path = directory / 'source_snapshot' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    record = {'schema_version': 1, 'is_template': False, 'run_id': run_id, 'status': 'running',
              'started_at': now(), 'code_commit': git('rev-parse', 'HEAD'), 'working_tree_clean': not dirty,
              'source_snapshot_path': 'source_snapshot' if dirty else None,
              'environment': {'python': platform.python_version(), 'os': platform.platform(),
                              'torch': importlib.metadata.version('torch'), 'device': 'cpu', 'threads': 1,
                              'dependencies': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}},
              'steps': [], 'datasets': {}, 'timeout_seconds_per_step': args.timeout}
    write_json(directory / 'run.json', record)
    def execute(name, command):
        step = {'name': name, 'command': command, 'started_at': now(),
                'stdout_path': name + '.stdout.txt', 'stderr_path': name + '.stderr.txt'}
        with (directory / step['stdout_path']).open('xb') as stdout, (directory / step['stderr_path']).open('xb') as stderr:
            try:
                result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, timeout=args.timeout)
                step['exit_code'] = result.returncode
            except subprocess.TimeoutExpired:
                step['exit_code'] = 124
                stderr.write(b'\nrecord_day3: configured command timeout exceeded.\n')
        step.update(finished_at=now(), passed=step['exit_code'] == 0)
        if name == 'tests':
            match = re.search(r'Ran (\d+) tests? in', (directory / step['stderr_path']).read_text(encoding='utf-8', errors='replace'))
            step['tests_run'] = int(match.group(1)) if match else 0
            step['passed'] &= step['tests_run'] > 0
        record['steps'].append(step)
        write_json(directory / 'run.json', record)
        if not step['passed']:
            raise RuntimeError(f'{name} failed; see retained stdout/stderr')
    try:
        execute('tests', [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py', '-v'])
        for mode in modes:
            output = (directory if mode == 'synthetic' else ROOT / 'data/processed' / run_id) / mode
            execute(mode + '_train', [sys.executable, 'scripts/train_retriever.py', '--mode', mode, '--output', str(output)])
            rebuilt = output.parent / (mode + '-split-rebuild')
            execute(mode + '_split_rebuild', [sys.executable, 'scripts/prepare_data.py', '--mode', mode, '--output', str(rebuilt)])
            summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            second = json.loads((rebuilt / 'summary.json').read_text(encoding='utf-8'))
            if summary['split'] != second['split']:
                raise ValueError('independent split rebuild differs')
            write_json(directory / (mode + '.summary.json'), summary)
            record['datasets'][mode] = {'output_path': output.relative_to(ROOT).as_posix(),
                'input_sha256': summary['input_sha256'], 'published_user_rows': mode == 'synthetic',
                'independent_split_rebuild_matches': True, 'public_summary_path': mode + '.summary.json',
                'artifacts_sha256': {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(output.rglob('*')) if p.is_file()}}
            write_json(directory / 'run.json', record)
        execute('scaffold', [sys.executable, 'scripts/check_scaffold.py'])
        record['source_unchanged_during_run'] = sources() == before
        if not record['source_unchanged_during_run']:
            raise ValueError('source files changed during the run')
        record.update(status='completed', exit_code=0)
    except Exception as exc:
        record.update(status='failed', exit_code=1, runner_error={'type': type(exc).__name__, 'message': str(exc)})
    record['finished_at'] = now()
    write_json(directory / 'run.json', record)
    print(json.dumps({'record': str(directory / 'run.json'), 'status': record['status'], 'steps': record['steps']}, indent=2))
    return record['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
