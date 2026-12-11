"""Final documentation and publication checks; no training or result changes."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
ZONE = timezone(timedelta(hours=8))
def now(): return datetime.now(ZONE).isoformat()
def write(value):
    (OUT / 'run.json').write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n',
                                  encoding='utf-8', newline='\n')
if (OUT / 'run.json').exists():
    raise SystemExit('existing check evidence must not be overwritten')
record = {'purpose': 'documentation_and_publication_integrity_not_model_training',
          'started_at': now(), 'status': 'running', 'steps': [],
          'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
write(record)
for name, command in (
    ('scaffold', [sys.executable, 'scripts/check_scaffold.py']),
    ('diff', ['git', 'diff', '--check']),
    ('staged_diff', ['git', 'diff', '--cached', '--check']),
):
    step = {'name': name, 'command': command, 'cwd': str(ROOT), 'started_at': now()}
    with (OUT / (name+'.stdout.txt')).open('xb') as out, (OUT / (name+'.stderr.txt')).open('xb') as err:
        step['exit_code'] = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=60).returncode
    step['finished_at'] = now()
    record['steps'].append(step)
    write(record)
names = [p for p in subprocess.check_output(['git', 'diff', '--cached', '--name-only', '-z'],
                                           cwd=ROOT).decode().split('\0') if p]
blocked = [p for p in names if p.startswith(('data/raw/', 'data/processed/', 'artifacts/'))
           or p.endswith(('.pt', '.pth', '.safetensors'))]
secret = re.compile(r'ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{30,}|BEGIN (?:RSA |OPENSSH )?PRIVATE KEY')
matches = [p for p in names if secret.search((ROOT/p).read_text(encoding='utf-8', errors='replace'))]
changed_bytes = []
for name in names:
    staged = subprocess.check_output(['git', 'show', ':'+name], cwd=ROOT)
    if staged != (ROOT/name).read_bytes():
        changed_bytes.append(name)
record['publication'] = {'staged_files_checked': len(names), 'blocked_paths': blocked,
                         'secret_pattern_files': matches, 'staged_bytes_differ_from_working_files': changed_bytes,
                         'scope': 'Known path/token patterns and exact staged bytes; not a universal secret detector.'}
passed = bool(names) and not (blocked or matches or changed_bytes) and all(s['exit_code']==0 for s in record['steps'])
record.update(status='completed' if passed else 'failed', exit_code=0 if passed else 1, finished_at=now())
write(record)
print(json.dumps({'status': record['status'], 'publication': record['publication']}))
raise SystemExit(record['exit_code'])
