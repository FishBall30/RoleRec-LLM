"""Reproduce BGE features and rating ranking in a fresh GitHub clone and venv."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from record_run import ROOT, ZONE, git, now
from record_day4 import write_json, hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--ca-bundle',required=True,type=Path)
    args=parser.parse_args()
    reference=json.loads(args.reference_run.read_text(encoding='utf-8'))
    if (reference.get('status')!='completed' or reference.get('exit_code')!=0
            or reference.get('validation_only') is not False
            or reference.get('working_tree_clean') is not True or reference.get('source_unchanged_during_run') is not True
            or not re.fullmatch('[0-9a-f]{40}',reference.get('code_commit',''))):
        parser.error('reference must be a completed full-evaluation, clean and unchanged source run')
    ref_tests=next(step['tests_run'] for step in reference['steps'] if step['name']=='tests')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    clone=ROOT/'artifacts'/datetime.now(ZONE).strftime('day5-clone-%Y%m%dT%H%M%S%f')
    record={'schema_version':1,'started_at':now(),'status':'running','reference_run':reference['run_id'],
            'code_commit':reference['code_commit'],'clone_path':str(clone),
            'orchestrator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'steps':[],'matches':{},'fresh_environment':False,'fresh_dataset_download':False,'fresh_model_download':False}
    write_json(folder/'run.json',record)
    def execute(name,command,cwd):
        step={'name':name,'command':command,'cwd':str(cwd),'started_at':now()}
        with (folder/(name+'.stdout.txt')).open('xb') as out,(folder/(name+'.stderr.txt')).open('xb') as err:
            try:step['exit_code']=subprocess.run(command,cwd=cwd,stdout=out,stderr=err,timeout=1800).returncode
            except subprocess.TimeoutExpired:step['exit_code']=124;err.write(b'\nclone verifier: step timed out.\n')
        step['finished_at']=now();record['steps'].append(step);write_json(folder/'run.json',record)
        if step['exit_code']:raise RuntimeError(name+' failed; original logs retained')
    try:
        clone.parent.mkdir(parents=True,exist_ok=True)
        execute('clone',['git','clone','--no-checkout',git('remote','get-url','origin'),str(clone)],ROOT)
        execute('checkout',['git','checkout','--detach',reference['code_commit']],clone)
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=clone,text=True).strip()!=reference['code_commit']:
            raise ValueError('clone source identity mismatch')
        execute('venv',[sys.executable,'-m','venv',str(clone/'.venv')],clone)
        python=str(clone/'.venv/Scripts/python.exe');ca=['--ca-bundle',str(args.ca_bundle.resolve())]
        execute('environment',[python,'scripts/setup_day4.py','--output',str(folder/'environment'),*ca],clone)
        record['fresh_environment']=True
        if (clone/'data/raw').exists() or (clone/'artifacts/models/bge-small-en-v1.5').exists():
            raise ValueError('fresh dataset/model directories unexpectedly preexist')
        execute('dataset_download',[python,'scripts/fetch_movielens.py',*ca],clone)
        record['fresh_dataset_download']=True
        execute('model_download',[python,'scripts/fetch_bge.py','--output',str(folder/'model-download'),*ca],clone)
        record['fresh_model_download']=True
        before=subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all'],cwd=clone)
        (folder/'before_training_git_status.txt').write_bytes(before)
        if before.strip():raise ValueError('clone source is dirty before training')
        record['clean_before_training']=True
        execute('tests',[python,'-m','unittest','discover','-s','tests','-p','test_*.py','-v'],clone)
        match=re.search(r'Ran (\d+) tests? in',(folder/'tests.stderr.txt').read_text(encoding='utf-8',errors='replace'))
        record['tests_run']=int(match.group(1)) if match else 0
        if record['tests_run']!=ref_tests or ref_tests<=0:raise ValueError('clone test count differs')
        for mode,info in reference['datasets'].items():
            output=clone/'data/processed'/('day5-reproduction-'+mode)
            execute(mode,[python,'scripts/train_ranker.py','--mode',mode,'--output',str(output)],clone)
            actual=hashes(output);expected=info['artifacts_sha256']
            mismatches=sorted(k for k in set(actual)|set(expected) if actual.get(k)!=expected.get(k))
            record['matches'][mode]={'artifacts_compared':len(expected),'mismatches':mismatches,
                'all_bytes_identical':not mismatches,'artifacts_sha256':actual,'output_path':str(output)}
            if mismatches:raise ValueError(mode+' model/features/training artifacts differ')
            write_json(folder/'run.json',record)
        execute('scaffold',[python,'scripts/check_scaffold.py'],clone)
        status=subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all'],cwd=clone)
        (folder/'after_training_git_status.txt').write_bytes(status)
        record['clone_working_tree_clean']=not bool(status.strip())
        if status.strip():raise ValueError('clone source changed')
        record.update(status='completed',exit_code=0)
    except Exception as exc:record.update(status='failed',exit_code=1,error={'type':type(exc).__name__,'message':str(exc)})
    record['finished_at']=now();write_json(folder/'run.json',record)
    print(json.dumps({k:v for k,v in record.items() if k!='matches'},indent=2))
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
