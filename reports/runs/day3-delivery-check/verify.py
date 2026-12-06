"""Bounded final documentation, staged-path and source-drift checks."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
record = {'started_at': datetime.now(timezone(timedelta(hours=8))).isoformat(), 'steps': []}
for name, command in [('scaffold', [sys.executable, 'scripts/check_scaffold.py']),
                      ('diff_check', ['git', 'diff', '--cached', '--check'])]:
    result = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=30)
    (OUT / (name + '.stdout.txt')).write_bytes(result.stdout)
    (OUT / (name + '.stderr.txt')).write_bytes(result.stderr)
    record['steps'].append({'name': name, 'command': command, 'exit_code': result.returncode})
    if result.returncode:
        raise SystemExit(f'{name} failed')
paths = subprocess.check_output(['git', 'diff', '--cached', '--name-only', '-z'], cwd=ROOT).decode().split('\0')
paths = [p for p in paths if p]
assert all(p == 'README.md' or p.startswith(('docs/', 'reports/')) for p in paths), 'unexpected source change in evidence commit'
secret = re.compile(rb'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{30,})')
assert all(not secret.search((ROOT / p).read_bytes()) for p in paths), 'credential-like value found'
drift = subprocess.check_output(['git', 'diff', '63e976afcacbd160cf927e96381018d5d6bdd265', '--',
                                 'src', 'scripts', 'tests', 'configs', 'requirements', '.gitignore', '.gitattributes'], cwd=ROOT)
assert not drift, 'runtime source/config changed after formal experiment'
tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
assert not any(p.startswith(('data/raw/', 'data/processed/', '.venv/', 'artifacts/', 'checkpoints/')) for p in tracked)
record.update(status='completed', exit_code=0, staged_files_checked=len(paths), runtime_matches_source_A=True,
              restricted_directories_untracked=True, credential_pattern_matches=0,
              verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat())
(OUT / 'run.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
print(json.dumps(record, indent=2))
