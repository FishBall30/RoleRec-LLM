"""Resolve a pinned CPU experiment environment and preserve real pip output."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ca-bundle', type=Path)
    parser.add_argument('--resolve', action='store_true', help='Maintainer only: create a lock if absent.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    record = {'started_at': datetime.now(timezone(timedelta(hours=8))).isoformat(), 'steps': []}
    cert = ['--cert', str(args.ca_bundle.resolve())] if args.ca_bundle else []
    lock = ROOT / 'requirements/day3.lock.txt'
    def run(name, command):
        step = {'name': name, 'command': command, 'started_at': datetime.now().astimezone().isoformat()}
        with (args.output / (name + '.stdout.txt')).open('xb') as out, (args.output / (name + '.stderr.txt')).open('xb') as err:
            result = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=1200)
        step.update(exit_code=result.returncode, finished_at=datetime.now().astimezone().isoformat())
        record['steps'].append(step)
        (args.output / 'run.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        if result.returncode:
            raise RuntimeError(f'{name} failed: {result.returncode}')
    base = [sys.executable, '-m', 'pip', 'install', '--index-url', 'https://pypi.org/simple', '--only-binary=:all:', *cert]
    if args.resolve:
        if lock.exists():
            raise ValueError('Refusing to overwrite dependency lock')
        report_path = ROOT / '.venv/day3-resolve.json'
        run('resolve', [*base, '--dry-run', '--ignore-installed', '--report', str(report_path), 'torch==2.15.0'])
        report = json.loads(report_path.read_text(encoding='utf-8'))
        packages = []
        for entry in report['install']:
            meta, download = entry['metadata'], entry['download_info']
            packages.append({'name': meta['name'], 'version': meta['version'], 'url': download['url'],
                             'sha256': download['archive_info']['hashes']['sha256']})
        packages.sort(key=lambda p: p['name'].lower())
        lock.write_text('# Windows x86_64 / CPython 3.14; official PyPI wheel hashes.\n' + ''.join(
            f"{p['name']}=={p['version']} --hash=sha256:{p['sha256']}\n" for p in packages), encoding='utf-8', newline='\n')
        (args.output / 'packages.json').write_text(json.dumps(packages, indent=2) + '\n', encoding='utf-8')
    run('install', [*base, '--require-hashes', '-r', str(lock)])
    run('pip_check', [sys.executable, '-m', 'pip', 'check'])
    run('smoke', [sys.executable, '-c', 'import torch,json,platform; torch.set_num_threads(1); print(json.dumps(dict(torch=torch.__version__,python=platform.python_version(),cuda_available=torch.cuda.is_available(),threads=torch.get_num_threads(),matrix_sum=float((torch.ones(2,2)@torch.ones(2,2)).sum()))))'])
    record.update(finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(), status='completed',
                  lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest())
    (args.output / 'run.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
