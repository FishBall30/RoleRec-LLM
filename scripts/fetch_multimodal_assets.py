"""Fetch pinned CLIP metadata or licensed poster bytes; never overwrite a mismatch."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import ssl
import sys
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler, HTTPSHandler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rolerec.downloads import official_url


def allowed_url(url):
    parsed=urlsplit(url)
    return official_url(url) or (parsed.scheme=='https' and parsed.hostname=='upload.wikimedia.org'
        and parsed.username is None and parsed.password is None and parsed.port in (None,443))


class ResourceRedirects(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        if not allowed_url(newurl):raise ValueError('non-official or non-HTTPS asset redirect')
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def valid(data, spec):
    if len(data) != spec['size_bytes']:
        return False
    if spec.get('sha256'):
        return hashlib.sha256(data).hexdigest() == spec['sha256']
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == spec['git_blob_sha1']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', choices=('clip-metadata', 'posters'), required=True)
    parser.add_argument('--ca-bundle', type=Path, default=Path('C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt'))
    args = parser.parse_args()
    is_clip = args.asset == 'clip-metadata'
    manifest = ROOT / 'data/manifests' / ('clip-vit-base-patch32.json' if is_clip else 'commons-posters.json')
    value = json.loads(manifest.read_text(encoding='utf-8'))
    target = ROOT / ('artifacts/models/clip-vit-base-patch32-v2' if is_clip else 'data/raw/commons-posters')
    target.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    report = ROOT / 'reports/runs' / ('completion-fetch-' + args.asset + '-' + stamp)
    report.mkdir(parents=True)
    record = {'started_at': datetime.now(timezone.utc).isoformat(), 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(), 'files': [], 'status': 'running'}
    context = ssl.create_default_context(cafile=str(args.ca_bundle))
    opener=build_opener(HTTPSHandler(context=context),ResourceRedirects())
    try:
        for spec in value['files']:
            if is_clip and spec['path'] == 'pytorch_model.bin':
                continue  # The bounded Range downloader handles the 605 MB weight.
            path = target / spec['path']
            url = (f"https://huggingface.co/{value['model_id']}/resolve/{value['revision']}/{spec['path']}"
                   if is_clip else spec['url'])
            if not allowed_url(url):raise ValueError('asset URL not allowed')
            existed = path.exists()
            if existed:
                data = path.read_bytes()
            else:
                with opener.open(Request(url, headers={'User-Agent': 'RoleRec-LLM-reproducible-research/1.0'}), timeout=90) as response:
                    data = response.read(spec['size_bytes'] + 1)
                if not valid(data, spec):
                    # Rejected source bytes remain ignored too; public reports
                    # contain metadata only, never partial images/model bytes.
                    with (target / (spec['path'].replace('/', '_') + '.invalid-' + stamp)).open('xb') as stream:
                        stream.write(data)
                    raise ValueError('download hash/size mismatch: ' + spec['path'])
                with path.open('xb') as stream:
                    stream.write(data)
            if not valid(data, spec):
                raise ValueError('existing asset hash mismatch: ' + spec['path'])
            record['files'].append({'path': spec['path'], 'size_bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'reused_verified': existed})
        record.update(status='completed', exit_code=0)
    except Exception as exc:
        # Do not expose signed redirect URLs in a public error message.
        record.update(status='failed', exit_code=1, error_type=type(exc).__name__)
    record['finished_at'] = datetime.now(timezone.utc).isoformat()
    (report / 'run.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': record['status'], 'files': len(record['files']), 'report': report.relative_to(ROOT).as_posix()}))
    return record['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
