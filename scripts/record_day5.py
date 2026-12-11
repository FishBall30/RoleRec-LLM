"""Archive genuine rating-ranker runs with raw output and source identity."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from record_run import ROOT, ZONE, git, now, sources
from record_day4 import write_json, hashes


def baseline_comparison(summary, mode):
    if mode == 'synthetic':
        return {'comparison_kind': 'not_compared_new_synthetic_ranking_fixture',
                'checks': {}, 'phases': {},
                'reason': 'Day 5 adds four original low-rating validation/test examples for defined GAUC; '
                          'the original Day 4 fixture remains unchanged. No cross-fixture performance claim.'}
    manifest = json.loads((ROOT / 'data/manifests/day5_baseline.json').read_text(encoding='utf-8'))
    for info in manifest['files'].values():
        if hashlib.sha256((ROOT / info['path']).read_bytes()).hexdigest() != info['sha256']:
            raise ValueError('historical Day 4 evidence hash mismatch')
    record = json.loads((ROOT / manifest['files']['run.json']['path']).read_text(encoding='utf-8'))
    if (record['code_commit'] != manifest['source_code_commit'] or record['status'] != 'completed'
            or record['working_tree_clean'] is not True or record['source_unchanged_during_run'] is not True):
        raise ValueError('invalid historical baseline provenance')
    old = json.loads((ROOT / manifest['files'][mode + '.summary.json']['path']).read_text(encoding='utf-8'))
    checks = {
        'raw_inputs_and_split_config_identical': all(summary['input_sha256'][k] == old['input_sha256'][k]
                                                    for k in ('ratings.dat', 'movies.dat', 'split_config')),
        'split_manifest_identical': summary['split'] == old['split'],
        'bge_features_identical': summary['feature_sha256'] == old['feature_metadata']['feature_sha256'],
    }
    old_protocol = old['evaluation']['protocol']
    for kind, result in summary['models'].items():
        protocol = result['ranking']['protocol']
        checks[kind + '_candidate_protocol_identical_except_added_k10'] = (
            {k: v for k, v in protocol.items() if k != 'ks'} ==
            {k: v for k, v in old_protocol.items() if k != 'ks'})
        checks[kind + '_query_counts_identical'] = all(
            result['ranking']['phases'][phase]['slices'][name]['count'] == old_slice['count']
            for phase in result['ranking']['phases']
            for name, old_slice in old['evaluation']['phases'][phase]['slices'].items())
    if not all(checks.values()):
        raise ValueError('historical comparison differs: ' + str(checks))
    comparisons = {}
    for phase in summary['models']['mlp']['ranking']['phases']:
        comparisons[phase] = {}
        for name, data in old['evaluation']['phases'][phase]['slices'].items():
            comparisons[phase][name] = {
                'count': data['count'], 'day4_content_retriever': data['metrics'],
                'day5_mlp': summary['models']['mlp']['ranking']['phases'][phase]['slices'][name]['metrics'],
                'day5_din': summary['models']['din']['ranking']['phases'][phase]['slices'][name]['metrics'],
                'popularity': summary['popularity_ranking']['phases'][phase]['slices'][name]['metrics'],
            }
    return {'reference': manifest, 'checks': checks, 'phases': comparisons,
            'comparison_kind': 'Historical retriever vs newly trained full-catalog rankers; not an isolated DIN ablation.',
            'limitations': ['Objective, observed training labels, ID vocabulary and architecture differ from Day 4.',
                           'Day 4 has no K=10 or observed-label AUC/GAUC evidence; no values are invented.',
                           'One seed and previously inspected historical test set; no significance claim.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic', 'movielens', 'both'), default='both')
    parser.add_argument('--allow-dirty', action='store_true')
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--timeout', type=int, default=3600)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 7200:
        parser.error('timeout must be in [1,7200] seconds')
    dirty = bool(git('status', '--porcelain=v1', '--untracked-files=all'))
    if dirty and not args.allow_dirty:
        parser.error('commit source first; --allow-dirty retains a development source snapshot')
    modes = ('synthetic', 'movielens') if args.mode == 'both' else (args.mode,)
    run_id = datetime.now(ZONE).strftime('%Y%m%dT%H%M%S%f+0800-day5')
    directory = ROOT / 'reports/runs' / run_id
    directory.mkdir(parents=True, exist_ok=False)
    before = sources()
    write_json(directory / 'source_manifest.json', {p: hashlib.sha256(b).hexdigest() for p, b in before.items()})
    if dirty:
        for p, b in before.items():
            target = directory / 'source_snapshot' / p
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b)
    record = {'schema_version': 1, 'run_id': run_id, 'is_template': False, 'status': 'running',
        'started_at': now(), 'code_commit': git('rev-parse', 'HEAD'), 'working_tree_clean': not dirty,
        'validation_only': args.validation_only, 'source_manifest_path': 'source_manifest.json',
        'source_snapshot_path': 'source_snapshot' if dirty else None,
        'environment': {'python': platform.python_version(), 'os': platform.platform(), 'device': 'cpu',
                        'threads': 1, 'dependencies': {d.metadata['Name']: d.version
                                                      for d in importlib.metadata.distributions()}},
        'steps': [], 'datasets': {}, 'timeout_seconds_per_step': args.timeout}
    write_json(directory / 'run.json', record)

    def execute(name, command):
        step = {'name': name, 'command': command, 'cwd': str(ROOT), 'started_at': now(),
                'stdout_path': name + '.stdout.txt', 'stderr_path': name + '.stderr.txt'}
        with (directory / step['stdout_path']).open('xb') as out, (directory / step['stderr_path']).open('xb') as err:
            try:
                step['exit_code'] = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err,
                                                  timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                step['exit_code'] = 124
                err.write(b'\nrecord_day5: step timed out.\n')
        step.update(finished_at=now(), passed=step['exit_code'] == 0)
        if name == 'tests':
            match = re.search(r'Ran (\d+) tests? in', (directory / step['stderr_path']).read_text(
                encoding='utf-8', errors='replace'))
            step['tests_run'] = int(match.group(1)) if match else 0
            step['passed'] &= step['tests_run'] > 0
        record['steps'].append(step)
        write_json(directory / 'run.json', record)
        print(json.dumps({'step': name, 'passed': step['passed'], 'run_id': run_id}), flush=True)
        if not step['passed']:
            raise RuntimeError(name + ' failed; raw output retained')
    try:
        execute('tests', [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py', '-v'])
        for mode in modes:
            output = ROOT / 'data/processed' / run_id / mode
            command = [sys.executable, 'scripts/train_ranker.py', '--mode', mode, '--output', str(output)]
            if args.validation_only:
                command.append('--validation-only')
            execute(mode + '_train', command)
            rebuilt = output.parent / (mode + '-split-rebuild')
            rebuild_command = [sys.executable, 'scripts/prepare_data.py', '--mode', mode, '--output', str(rebuilt)]
            if mode == 'synthetic':
                rebuild_command += ['--data-dir', str(ROOT / 'data/samples/synthetic-ranking-day5')]
            execute(mode + '_split_rebuild', rebuild_command)
            summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            second = json.loads((rebuilt / 'summary.json').read_text(encoding='utf-8'))
            if summary['split'] != second['split']:
                raise ValueError('independent split rebuild differs')
            comparison = baseline_comparison(summary, mode)
            write_json(directory / (mode + '.summary.json'), summary)
            write_json(directory / (mode + '.baseline_comparison.json'), comparison)
            if mode == 'synthetic':
                shutil.copytree(output, directory / 'synthetic')
            record['datasets'][mode] = {'output_path': output.relative_to(ROOT).as_posix(),
                'input_sha256': summary['input_sha256'], 'published_user_rows': mode == 'synthetic',
                'independent_split_rebuild_matches': True,
                'historical_candidate_protocol_matches': True if mode == 'movielens' else None,
                'public_summary_path': mode + '.summary.json', 'artifacts_sha256': hashes(output)}
            write_json(directory / 'run.json', record)
        execute('scaffold', [sys.executable, 'scripts/check_scaffold.py'])
        if sources() != before:
            raise ValueError('source changed during execution')
        record.update(status='completed', exit_code=0)
    except Exception as exc:
        record.update(status='failed', exit_code=1, error={'type': type(exc).__name__, 'message': str(exc)})
    record['source_unchanged_during_run'] = sources() == before
    record['finished_at'] = now()
    write_json(directory / 'run.json', record)
    print(json.dumps({'run_id': run_id, 'status': record['status'], 'steps': record['steps']}, indent=2))
    return record['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
