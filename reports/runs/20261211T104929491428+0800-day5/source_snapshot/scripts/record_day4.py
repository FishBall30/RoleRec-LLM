"""Record real frozen-BGE/hybrid training; MovieLens rows remain local."""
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


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                          encoding='utf-8', newline='\n')


def hashes(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(folder).rglob('*')) if p.is_file()}


def baseline_comparison(summary, mode):
    manifest = json.loads((ROOT/'data/manifests/day4_baseline.json').read_text(encoding='utf-8'))
    for info in manifest['files'].values():
        if hashlib.sha256((ROOT/info['path']).read_bytes()).hexdigest() != info['sha256']:
            raise ValueError('historical baseline evidence hash mismatch')
    record = json.loads((ROOT/manifest['files']['run.json']['path']).read_text(encoding='utf-8'))
    if (record['code_commit'] != manifest['source_code_commit'] or record['status'] != 'completed'
            or record['exit_code'] != 0 or record['working_tree_clean'] is not True
            or record['source_unchanged_during_run'] is not True):
        raise ValueError('historical baseline has invalid provenance')
    old = json.loads((ROOT/manifest['files'][mode+'.summary.json']['path']).read_text(encoding='utf-8'))
    checks = {
        'raw_data_and_split_config_identical': all(summary['input_sha256'][key] == old['input_sha256'][key]
                                                  for key in ('ratings.dat','movies.dat','split_config')),
        'training_hyperparameters_identical': summary['train_config'] == old['train_config'],
        'split_manifest_identical': summary['split'] == old['split'],
        'evaluation_protocol_identical': summary['evaluation']['protocol'] == old['evaluation']['protocol'],
        'popularity_full_summary_identical': summary['popularity'] == old['popularity'],
        'metric_denominators_identical': all(
            summary['evaluation']['phases'][phase]['slices'][name]['count'] == data['count']
            for phase, value in old['evaluation']['phases'].items() for name, data in value['slices'].items()),
    }
    if not all(checks.values()):
        raise ValueError('Day 3 and Day 4 protocol differs: '+str(checks))
    comparisons = {}
    for phase in ('val', 'test'):
        comparisons[phase] = {}
        for name, data in old['evaluation']['phases'][phase]['slices'].items():
            new = summary['evaluation']['phases'][phase]['slices'][name]
            comparisons[phase][name] = {'count': data['count'], 'id_day3': data['metrics'],
                'id_bge_day4': new['metrics'],
                'absolute_delta': {key: new['metrics'][key]-value if value is not None else None
                                   for key, value in data['metrics'].items()}}
    return {'reference': manifest, 'checks': checks, 'phases': comparisons,
            'comparison_kind':'frozen historical Day 3 ID baseline, not retrained in this run',
            'limitations':['The old test results were already inspected; this is a predeclared next-stage comparison, not a fresh untouched test set.',
                           'One seed/configuration per architecture; no confidence interval or statistical significance claim.',
                           'Hybrid changes item representation and parameter count; not a pure isolated LLM effect.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('synthetic','movielens','both'),default='both')
    parser.add_argument('--allow-dirty',action='store_true')
    parser.add_argument('--timeout',type=int,default=1800)
    args=parser.parse_args()
    if not 1 <= args.timeout <= 7200: parser.error('timeout must be in [1,7200] seconds')
    dirty=bool(git('status','--porcelain=v1','--untracked-files=all'))
    if dirty and not args.allow_dirty: parser.error('commit source first; --allow-dirty saves a development snapshot')
    modes=('synthetic','movielens') if args.mode=='both' else (args.mode,)
    run_id=datetime.now(ZONE).strftime('%Y%m%dT%H%M%S%f+0800-day4')
    directory=ROOT/'reports/runs'/run_id;directory.mkdir(parents=True,exist_ok=False)
    before=sources()
    write_json(directory/'source_manifest.json',{p:hashlib.sha256(b).hexdigest() for p,b in before.items()})
    if dirty:
        for p,b in before.items():
            target=directory/'source_snapshot'/p;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
    record={'schema_version':1,'run_id':run_id,'is_template':False,'status':'running','started_at':now(),
        'code_commit':git('rev-parse','HEAD'),'working_tree_clean':not dirty,
        'source_manifest_path':'source_manifest.json','source_snapshot_path':'source_snapshot' if dirty else None,
        'environment':{'python':platform.python_version(),'os':platform.platform(),'device':'cpu','threads':1,
            'dependencies':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}},
        'steps':[],'datasets':{},'timeout_seconds_per_step':args.timeout}
    write_json(directory/'run.json',record)
    def execute(name,command):
        step={'name':name,'command':command,'cwd':str(ROOT),'started_at':now(),
              'stdout_path':name+'.stdout.txt','stderr_path':name+'.stderr.txt'}
        with (directory/step['stdout_path']).open('xb') as out,(directory/step['stderr_path']).open('xb') as err:
            try:step['exit_code']=subprocess.run(command,cwd=ROOT,stdout=out,stderr=err,timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:step['exit_code']=124;err.write(b'\nrecord_day4: step timed out.\n')
        step.update(finished_at=now(),passed=step['exit_code']==0)
        if name=='tests':
            match=re.search(r'Ran (\d+) tests? in',(directory/step['stderr_path']).read_text(encoding='utf-8',errors='replace'))
            step['tests_run']=int(match.group(1)) if match else 0
            step['passed'] &= step['tests_run']>0
        record['steps'].append(step);write_json(directory/'run.json',record)
        if not step['passed']:raise RuntimeError(name+' failed; original output retained')
    try:
        execute('tests',[sys.executable,'-m','unittest','discover','-s','tests','-p','test_*.py','-v'])
        for mode in modes:
            output=ROOT/'data/processed'/run_id/mode
            execute(mode+'_train',[sys.executable,'scripts/train_content_retriever.py','--mode',mode,'--output',str(output)])
            rebuilt=output.parent/(mode+'-split-rebuild')
            execute(mode+'_split_rebuild',[sys.executable,'scripts/prepare_data.py','--mode',mode,'--output',str(rebuilt)])
            summary=json.loads((output/'summary.json').read_text(encoding='utf-8'))
            second=json.loads((rebuilt/'summary.json').read_text(encoding='utf-8'))
            if summary['split']!=second['split']:raise ValueError('independent split rebuild differs')
            comparison=baseline_comparison(summary,mode)
            write_json(directory/(mode+'.summary.json'),summary)
            write_json(directory/(mode+'.baseline_comparison.json'),comparison)
            if mode=='synthetic':shutil.copytree(output,directory/'synthetic')
            record['datasets'][mode]={'output_path':output.relative_to(ROOT).as_posix(),
                'input_sha256':summary['input_sha256'],'published_user_rows':mode=='synthetic',
                'independent_split_rebuild_matches':True,'baseline_protocol_matches':True,
                'public_summary_path':mode+'.summary.json','artifacts_sha256':hashes(output)}
            write_json(directory/'run.json',record)
        execute('scaffold',[sys.executable,'scripts/check_scaffold.py'])
        if sources()!=before:raise ValueError('source changed during execution')
        record.update(status='completed',exit_code=0)
    except Exception as exc:record.update(status='failed',exit_code=1,error={'type':type(exc).__name__,'message':str(exc)})
    record['source_unchanged_during_run']=sources()==before
    record['finished_at']=now();write_json(directory/'run.json',record)
    print(json.dumps({'run_id':run_id,'status':record['status'],'steps':record['steps']},indent=2))
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
