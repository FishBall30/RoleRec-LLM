"""Independent standard-library evidence audit; no neural inference or retraining.

Recomputes stage-local censoring labels, rank-sum AUC/event-weighted GAUC, and
ranking metrics from preserved predictions. It does not certify semantic truth,
external pretraining corpora, neural logits, or real business outcomes.
"""
import argparse,ast,bisect,hashlib,json,math,re,struct,subprocess,time
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def close(left,right):
    if left is None or right is None:
        assert left is right,(left,right)
    else:assert math.isclose(left,right,rel_tol=1e-11,abs_tol=1e-12),(left,right)


def auc(rows):
    """Independent average-rank sum implementation, including ties."""
    positives=sum(label for label,score in rows);negatives=len(rows)-positives
    if not positives or not negatives:return None
    ordered=sorted(rows,key=lambda row:row[1]);rank_sum=0.;start=0
    while start<len(ordered):
        end=start+1
        while end<len(ordered) and ordered[end][1]==ordered[start][1]:end+=1
        rank_sum+=sum(label for label,score in ordered[start:end])*(start+1+end)/2
        start=end
    return (rank_sum-positives*(positives+1)/2)/(positives*negatives)


def observed(rows):
    groups=defaultdict(list)
    for user,label,logit in rows:
        assert type(label) is int and label in (0,1) and type(logit) in (float,int) and math.isfinite(logit)
        groups[user].append((label,logit))
    weighted=[]
    for values in groups.values():
        value=auc(values)
        if value is not None:weighted.append((len(values),value))
    denominator=sum(n for n,value in weighted)
    return {'count':len(rows),'pos':sum(label for user,label,score in rows),
        'auc':auc([(label,score) for user,label,score in rows]),
        'gauc':sum(n*value for n,value in weighted)/denominator if denominator else None,
        'logloss':math.fsum(max(score,0)-label*score+math.log1p(math.exp(-abs(score))) for user,label,score in rows)/len(rows) if rows else None,
        'eligible_users':len(weighted),'total_users':len(groups),'eligible_events':denominator}


def git_blobs(commit,paths):
    payload=''.join(commit+':'+p+'\n' for p in paths).encode()
    result=subprocess.run(['git','cat-file','--batch'],cwd=ROOT,input=payload,capture_output=True,check=True).stdout
    offset=0;out={}
    for path in paths:
        end=result.index(b'\n',offset);header=result[offset:end].split();assert len(header)==3 and header[1]==b'blob'
        size=int(header[2]);offset=end+1;out[path]=result[offset:offset+size];offset+=size+1
    assert offset==len(result)
    return out


def verify_run(directory):
    directory=Path(directory);record=read(directory/'run.json')
    assert record['status']=='completed' and record['exit_code']==0 and record['working_tree_clean'] is True
    assert record['source_unchanged_during_run'] is True
    assert all(step['exit_code']==0 and step['passed'] for step in record['steps'])
    test_text=(directory/'tests.stderr.txt').read_text(encoding='utf-8')
    match=re.search(r'Ran (\d+) tests',test_text);assert match and test_text.strip().endswith('OK')
    source=read(directory/'source_manifest.json');blobs=git_blobs(record['code_commit'],list(source))
    byte_equal=text_checkout_equal=0
    for path,data in blobs.items():
        if hashlib.sha256(data).hexdigest()==source[path]:byte_equal+=1
        else:
            # Git text files may be checked out with Windows CRLF. Report this
            # separately; never call it raw-byte equality to the Git blob.
            assert b'\r\n' not in data and hashlib.sha256(data.replace(b'\n',b'\r\n')).hexdigest()==source[path],path
            text_checkout_equal+=1
    count=0
    for output in record['outputs'].values():
        local=ROOT/output['local_path'];expected=output['artifacts_sha256']
        actual={p.relative_to(local).as_posix():sha(p) for p in local.rglob('*') if p.is_file()}
        assert actual==expected,'local artifact manifest differs'
        assert read(local/'summary.json')==read(directory/output['public_summary_path'])
        count+=len(actual)
    return record,{'tests':int(match.group(1)),'steps':len(record['steps']),'source_git_byte_equal':byte_equal,
                   'source_git_equivalent_CRLF_checkout':text_checkout_equal,'local_artifacts_verified':count}


def raw_data():
    pin=read(ROOT/'data/manifests/movielens-1m.json')
    for name in ('ratings.dat','movies.dat'):assert sha(ROOT/'data/raw/ml-1m'/name)==pin['files'][name]['sha256']
    events={}
    with (ROOT/'data/raw/ml-1m/ratings.dat').open(encoding='ascii') as stream:
        for line in stream:
            u,i,r,t=map(int,line.strip().split('::'));identity=f'{u}:{i}:{t}'
            row=(u,i,r,t)
            assert identity not in events or events[identity]==row
            events[identity]=row
    movies={}
    with (ROOT/'data/raw/ml-1m/movies.dat').open(encoding='latin-1') as stream:
        for line in stream:
            item,title,genres=line.rstrip('\r\n').split('::');movies[int(item)]={'title':title,'genres':genres.split('|')}
    return events,movies


def independent_split(folder,events):
    config=read(ROOT/'configs/movielens_day2.json');cold=read(folder/'split/cold_items.json')
    val_cold,test_cold=set(cold['val']),set(cold['test'])
    assert not val_cold&test_cold and len(val_cold)==len(test_cold)==100
    phases={}
    for phase in ('train','val','test'):
        ids=(folder/'split'/f'{phase}.ids.txt').read_text(encoding='utf-8').splitlines()
        assert len(ids)==len(set(ids))
        if phase=='train':expected={k for k,(u,i,r,t) in events.items() if t<config['train_end'] and i not in val_cold|test_cold}
        elif phase=='val':expected={k for k,(u,i,r,t) in events.items() if config['train_end']<=t<config['val_end'] and i not in test_cold}
        else:expected={k for k,(u,i,r,t) in events.items() if t>=config['val_end'] and i not in val_cold}
        assert set(ids)==expected
        phases[phase]={k:events[k] for k in ids}
    return phases,cold,config


def labels(events,end):
    times=defaultdict(list)
    for u,i,r,t in events.values():times[u].append(t)
    for values in times.values():values.sort()
    result={}
    for key,(u,i,r,t) in events.items():
        position=bisect.bisect_right(times[u],t)
        returned=None if t+604800>=end else int(position<len(times[u]) and times[u][position]<=t+604800)
        result[key]=(int(r>=4),returned)
    return result


def observed_audit(folder,summary,phases,cold,label_map):
    checked=0
    for kind,model in summary['models'].items():
        chosen=max(model['history'],key=lambda row:(row['selection_metric'],-row['epoch']))
        assert model['selected_epoch']==chosen['epoch']
        for row in model['history']:
            close(row['selection_metric'],sum(row['validation'][task]['all']['metrics']['gauc'] for task in ('liked','return_7d'))/2)
        for phase in ('val','test'):
            path=folder/kind/('observed-'+phase)/'predictions.jsonl'
            rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            assert len(rows)==len(phases[phase]) and {r['event_id'] for r in rows}==set(phases[phase])
            for row in rows:
                key=row['event_id'];u,i,r,t=phases[phase][key]
                assert (row['user_id'],row['item_id'],row['timestamp'])==(u,i,t)
                assert (row['liked'],row['return_7d'])==label_map[phase][key]
                assert type(row['liked']) is int and (row['return_7d'] is None or type(row['return_7d']) is int)
                assert len(row['logits'])==2 and all(type(v) in (int,float) and math.isfinite(v) for v in row['logits'])
            for index,task in enumerate(('liked','return_7d')):
                for category in ('all','cold_item','warm_item'):
                    subset=[row for row in rows if category=='all' or (row['item_id'] in set(cold[phase]))==(category=='cold_item')]
                    usable=[(row['user_id'],row[task],row['logits'][index]) for row in subset if row[task] is not None]
                    got=observed(usable);want=model['observed'][phase][task][category]
                    assert got['count']==want['count'] and got['pos']==want['pos']
                    assert len(subset)-len(usable)==want['right_censored']
                    for metric in ('auc','gauc','logloss'):close(got[metric],want['metrics'][metric])
                    for key in ('eligible_users','total_users','eligible_events'):assert got[key]==want['gauc_coverage'][key]
                    checked+=1
    return {'observed_task_slices_recomputed':checked}


def ranking_audit(directory,phases,cold,events,movies):
    seen=defaultdict(set)
    for u,i,r,t in phases['train'].values():seen[u].add(i)
    checked_rows=checked_slices=0
    for path in sorted(directory.rglob('predictions.*.jsonl')):
        phase=path.name.split('.')[1]
        if phase not in ('val','test'):continue
        summary_path=path.parent/'summary.json'
        if not summary_path.exists():continue
        summary=read(summary_path)['phases'][phase]
        rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        expected={k for k,(u,i,r,t) in phases[phase].items() if r>=4}
        assert len(rows)==len(expected) and {r['event_id'] for r in rows}==expected
        accum=defaultdict(list);excluded=set(cold['test' if phase=='val' else 'val']);catalog=set(movies)-excluded
        for row in rows:
            u,i,r,t=events[row['event_id']];rank=row['target_rank'];items=row['top_k']
            assert (row['user_id'],row['target_item_id'],row['timestamp'])==(u,i,t)
            assert row['candidate_count']==len(catalog-(seen.get(u,set())-{i}))
            assert type(rank) is int and 1<=rank<=row['candidate_count'] and len(items)==len(set(items))
            assert set(items)<=catalog and not (set(items)&(seen.get(u,set())-{i}))
            assert (i in items)==(rank<=len(items))
            if i in items:assert items.index(i)+1==rank
            item_slice='cold_item' if i in set(cold[phase]) else 'warm_item';user_slice='existing_user' if u in seen else 'new_user'
            assert row['item_slice']==item_slice and row['user_slice']==user_slice
            for key,value in row['metrics'].items():
                kind,k=key.split('@');k=int(k);expected_value=(1. if kind=='recall' else 1/math.log2(rank+1)) if rank<=k else 0.
                close(value,expected_value)
            for key in ('all',item_slice,user_slice,item_slice+'/'+user_slice):accum[key].append(row['metrics'])
        for name,slice_summary in summary['slices'].items():
            values=accum[name];assert len(values)==slice_summary['count']
            for metric,value in slice_summary['metrics'].items():close(value,sum(row[metric] for row in values)/len(values) if values else None)
            checked_slices+=1
        checked_rows+=len(rows)
    assert checked_rows>0
    return {'ranking_rows_recomputed':checked_rows,'ranking_slices_recomputed':checked_slices,'neural_scores_recomputed':False}


def enrichment_audit(run,events,movies,phases,cold):
    record=read(run/'run.json');local=ROOT/record['outputs']['enrichment']['local_path'];summary=read(local/'summary.json')
    tree=ast.parse(subprocess.check_output(['git','show',record['code_commit']+':src/rolerec/local_llm.py'],cwd=ROOT))
    system=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ENRICHMENT_SYSTEM' for t in n.targets))
    counts=Counter(i for u,i,r,t in phases['train'].values() if r>=4)
    selected=sorted(set(cold['val'])|set(cold['test'])|set(sorted(counts,key=lambda item:(counts[item],item))[:200]))
    rows=[json.loads(line) for line in (local/'generations.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [row['item_id'] for row in rows]==selected and len(rows)==400
    valid=0
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError('duplicate key')
            result[key]=value
        return result
    for row in rows:
        movie=movies[row['item_id']]
        expected=[{'role':'system','content':system},{'role':'user','content':json.dumps(movie,ensure_ascii=False,sort_keys=True)}]
        assert row['call']['messages']==expected
        try:
            value=json.loads(row['call']['raw_text'],object_pairs_hook=unique)
            assert type(value) is dict and set(value)=={'tone','audience_preference','recommendation_hook'}
            assert all(type(v) is str and v.strip() and len(v.split())<=16 and len(v)<=200 and not any(m in v for m in ('<|','<tool','</tool')) for v in value.values())
            assert row['parsed']==value and row['error'] is None;valid+=1
        except (ValueError,AssertionError):assert row['parsed'] is None and row['error'] is not None
    assert valid==summary['parsed'] and len(rows)-valid==summary['invalid']
    for key in ('input_tokens','output_tokens'):assert sum(row['call'][key] for row in rows)==summary[key]
    close(sum(row['call']['elapsed_seconds'] for row in rows),summary['inference_seconds'])
    assert summary['backend']['device']=='cuda'
    return {'selected':len(rows),'format_valid':valid,'invalid':len(rows)-valid,'prompt_exact_and_no_interaction_labels':True,
            'usage_counts_reaggregated_not_retokenized':True,'semantic_truth_verified':False}


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def feature_audit(folder):
    count=0
    for name,dimension in [('original',384),('enriched',384),('posters',512),('multimodal',897)]:
        rows=read(folder/name/'features.json');metadata=read(folder/name/'metadata.json')
        assert hashlib.sha256(canonical(rows)).hexdigest()==metadata['feature_sha256']
        assert len(rows)==(16 if name=='posters' else 3883) and len(rows)==len({r[0] for r in rows})
        for item,values in rows:
            assert len(values)==dimension and all(type(v) in (int,float) and math.isfinite(v) for v in values)
            assert abs(math.hypot(*values)-1)<1e-4
        count+=len(rows)
    images=read(ROOT/'data/manifests/commons-posters.json')['files']
    for row in images:
        assert row['license']=='Public domain' and sha(ROOT/'data/raw/commons-posters'/row['path'])==row['sha256']
    text=dict(read(folder/'enriched/features.json'));images_features=dict(read(folder/'posters/features.json'))
    fused=dict(read(folder/'multimodal/features.json'))
    for item,vector in text.items():
        original=[*vector,*images_features.get(item,[0.]*512),float(item in images_features)]
        norm=math.hypot(*original)
        for a,b in zip(fused[item],original):close(a,b/norm)
    return {'normalized_feature_rows':count,'real_source_images_sha256':len(images),'fusion_components_independently_checked':3883,
            'encoder_forward_recomputed':False,'human_matching_review':False}


def chain_audit(folder,phases,movies):
    summary=read(folder/'summary.json');seen=defaultdict(set)
    for u,i,r,t in phases['train'].values():seen[u].add(i)
    checked=0;maximum_error=0.
    for phase in ('val','test'):
        vectors=dict(read(folder/phase/'vectors.json'));ids=sorted(vectors)
        digest=hashlib.sha256()
        for item in ids:digest.update(struct.pack('<'+str(len(vectors[item]))+'f',*vectors[item]))
        assert digest.hexdigest()==summary['phases'][phase]['indices']['flat']['vectors_sha256']
        agreement={name:{k:[] for k in (20,50,200)} for name in ('ivf','hnsw')};latencies=defaultdict(list)
        with (folder/phase/'ann_queries.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line);query=row['query_vector'];results=row['results']
                dots={item:math.fsum(x*y for x,y in zip(vector,query)) for item,vector in vectors.items()}
                exact=results['flat'];selected=set(exact['items'])
                for item,score in zip(exact['items'],exact['scores']):
                    error=abs(dots[item]-score);maximum_error=max(maximum_error,error);assert error<2e-6
                assert min(dots[item] for item in selected)>=max((v for item,v in dots.items() if item not in selected),default=-math.inf)-2e-6
                for name,result in results.items():
                    assert len(result['items'])==len(set(result['items'])) and set(result['items'])<=set(ids)
                    assert math.isfinite(result['search_seconds']) and result['search_seconds']>=0
                    latencies[name].append(result['search_seconds'])
                for name in agreement:
                    for k in (20,50,200):agreement[name][k].append(len(set(results[name]['items'][:k])&set(exact['items'][:k]))/k)
                checked+=1
        phase_summary=summary['phases'][phase]
        for name,metrics in agreement.items():
            for k,values in metrics.items():close(sum(values)/len(values),phase_summary['ann_recall_vs_exact'][name][str(k)])
        for name,values in latencies.items():
            for key,q in [('p50',.5),('p99',.99)]:close(sorted(values)[math.ceil(q*len(values))-1],phase_summary['search_latency_seconds'][name][key])
        with (folder/phase/'recommendations.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line);user=row['user_id'];rrf=defaultdict(float)
                for route in row['routes'].values():
                    assert len(route)<=100 and len(route)==len(set(route)) and not set(route)&seen.get(user,set())
                    for rank,item in enumerate(route,1):rrf[item]+=1/(60+rank)
                expected=sorted(rrf,key=lambda item:(-rrf[item],item))[:300]
                assert expected==row['rrf_candidates']
                assert sorted(expected,key=lambda item:(-row['scores'][str(item)],item))==row['ranked_unseen']
    return {'ann_queries_independent_dot_products':checked,'max_flat_float32_vs_python_dot_error':maximum_error,
            'boundary_tolerance':2e-6,'rrf_and_unseen_candidates_checked':True,'neural_ranker_forward_recomputed':False}


def listwise_audit(run,chain_folder,movies):
    record=read(run/'run.json');folder=ROOT/record['outputs']['listwise']['local_path'];summary=read(folder/'summary.json')
    jobs=[json.loads(line) for line in (chain_folder/'rerank_jobs.jsonl').read_text(encoding='utf-8').splitlines()]
    calls=[json.loads(line) for line in (folder/'calls.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(jobs)==len(calls)==60
    tree=ast.parse(subprocess.check_output(['git','show',record['code_commit']+':src/rolerec/listwise.py'],cwd=ROOT))
    system=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SYSTEM' for t in n.targets))
    def ild(items):
        distances=[]
        for index,item in enumerate(items):
            a=set(movies[item]['genres'])
            for other in items[index+1:]:
                b=set(movies[other]['genres']);distances.append(1-len(a&b)/len(a|b))
        return sum(distances)/len(distances)
    def unique(pairs):
        out={}
        for key,value in pairs:
            if key in out:raise ValueError('duplicate')
            out[key]=value
        return out
    valid=0;hits=0;base=[];effective=[];ild_base=[];ild_effective=[];times=[]
    for job,row in zip(jobs,calls):
        assert job['query_id']==row['query_id']
        expected=[{'role':'system','content':system},{'role':'user','content':canonical(job['visible']).decode()}]
        assert row['call']['messages']==expected
        try:
            value=json.loads(row['call']['raw_text'],object_pairs_hook=unique)
            assert type(value) is dict and set(value)=={'ranking'} and type(value['ranking']) is list
            rank=value['ranking'];assert len(rank)==15 and all(type(i) is int for i in rank) and set(rank)==set(job['base_ranking'])
            accepted=True;valid+=1
        except (ValueError,AssertionError,TypeError):rank=job['base_ranking'];accepted=False
        assert row['strict_permutation_valid']==accepted and row['used_fallback']==(not accepted) and row['effective_ranking']==rank
        target=job['evaluation_only']['target_item_id'];hits+=target in job['base_ranking']
        for name,items,values in [('base_metrics',job['base_ranking'],base),('effective_metrics',rank,effective)]:
            position=items.index(target)+1 if target in items else 100
            value=1/math.log2(position+1) if position<=10 else 0.;close(value,row[name]['ndcg@10']);values.append(value)
        ild_base.append(ild(job['base_ranking'][:10]));ild_effective.append(ild(rank[:10]))
        close(ild_base[-1],row['base_ild_at_10']);close(ild_effective[-1],row['effective_ild_at_10']);times.append(row['call_and_parse_seconds'])
    assert valid==summary['strict_permutation_success'] and hits==summary['target_in_top15_count']
    close(sum(base)/60,summary['base']['ndcg@10']);close(sum(effective)/60,summary['effective_with_fallback']['ndcg@10'])
    close(sum(ild_base)/60,summary['base']['genre_ild@10']);close(sum(ild_effective)/60,summary['effective_with_fallback']['genre_ild@10'])
    close(max(times),summary['latency_seconds']['p99'])
    for key in ('input_tokens','output_tokens'):assert sum(row['call'][key] for row in calls)==summary[key]
    return {'queries':60,'exact_permutations':valid,'fallbacks':60-valid,'target_in_base_top15':hits,
        'request_visible_only_exact':True,'ndcg_ild_latency_recomputed':True,'intent_relevance_ground_truth':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enrichment-run',type=Path,required=True);parser.add_argument('--multitask-run',type=Path,required=True)
    parser.add_argument('--retrieval-run',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--chain-run',type=Path);parser.add_argument('--listwise-run',type=Path)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();result={'schema_version':1,'started_at':datetime.now(timezone.utc).isoformat(),'checks':[],
        'audit_script_sha256':sha(Path(__file__)),'human_audit':False,
        'limitations':['No neural retraining or forward recomputation; preserved logits/ranks are independently scored.',
            'No proof of pretrained corpus provenance, semantic output truth, real user intent or business causal effect.',
            'Token usage is reaggregated from recorded backend fields, not independently retokenized.']}
    def check(name,fn):
        try:
            detail=fn();result['checks'].append({'name':name,'passed':True,'detail':detail})
        except Exception as exc:
            result['checks'].append({'name':name,'passed':False,'error_type':type(exc).__name__,'error':str(exc)[:500]})
        print(json.dumps({'check':name,'passed':result['checks'][-1]['passed']}),flush=True)
    records={}
    run_paths=[('enrichment',args.enrichment_run),('multitask',args.multitask_run)]
    run_paths.extend((name,path) for name,path in [('retrieval',args.retrieval_run),('chain',args.chain_run),('listwise',args.listwise_run)] if path is not None)
    for name,path in run_paths:
        def verify(name=name,path=path):
            record,detail=verify_run(path);records[name]=record;return detail
        check(name+'_clean_source_steps_and_artifact_hashes',verify)
    try:
        events,movies=raw_data();folder=ROOT/read(args.multitask_run/'run.json')['outputs']['movielens']['local_path']
        summary=read(folder/'summary.json');phases,cold,config=independent_split(folder,events)
        check('official_source_and_independent_phase_membership',lambda:{'raw_events':len(events),'catalog_items':len(movies),'phase_counts':{k:len(v) for k,v in phases.items()}})
        ends={'train':config['train_end'],'val':config['val_end'],'test':max(row[3] for row in events.values())+1}
        label_map={phase:labels(values,ends[phase]) for phase,values in phases.items()}
        def label_check():
            for phase,values in label_map.items():
                wanted=summary['label_audits'][phase];counts=Counter(v[1] for v in values.values())
                assert len(values)==wanted['events'] and sum(v[0] for v in values.values())==wanted['liked_positive']
                assert counts[None]==wanted['right_censored'] and counts[1]==wanted['return_positive'] and counts[0]==wanted['return_negative']
            return {'independent_event_labels':sum(len(v) for v in label_map.values()),'same_timestamp_excluded':True,'cross_phase_future_used':False}
        check('complete_windows_and_independent_proxy_labels',label_check)
        check('four_model_observed_auc_gauc_logloss_and_selection',lambda:observed_audit(folder,summary,phases,cold,label_map))
        check('four_model_full_catalog_ranking_metrics',lambda:ranking_audit(folder,phases,cold,events,movies))
        check('actual_qwen_prompts_parse_failures_and_usage',lambda:enrichment_audit(args.enrichment_run,events,movies,phases,cold))
        if args.retrieval_run:
            record=read(args.retrieval_run/'run.json');retrieval=ROOT/record['outputs']['retrieval']['local_path'];ple=ROOT/record['outputs']['ple_llm']['local_path']
            check('six_retrieval_arms_rankings',lambda:ranking_audit(retrieval,phases,cold,events,movies))
            check('llm_ple_observed_metrics',lambda:observed_audit(ple,read(ple/'summary.json'),phases,cold,label_map))
            check('llm_ple_ranking_metrics',lambda:ranking_audit(ple,phases,cold,events,movies))
            def selections():
                data=read(retrieval/'summary.json')
                for arm,value in data['arms'].items():
                    assert value['selected_epoch']==max(value['history'],key=lambda r:(r['validation_recall@20'],-r['epoch']))['epoch']
                    assert value['initial_parameter_hash']!=value['metadata']['parameter_hash']
                return {'arms':len(data['arms']),'earliest_validation_only_selection':True}
            check('six_arm_selection_and_real_parameter_changes',selections)
            check('frozen_features_real_posters_and_missing_modality',lambda:feature_audit(ROOT/record['outputs']['features']['local_path']))
        if args.chain_run:
            chain_record=read(args.chain_run/'run.json');chain_folder=ROOT/chain_record['outputs']['chain']['local_path']
            check('actual_faiss_independent_dots_rrf_and_unseen_policy',lambda:chain_audit(chain_folder,phases,movies))
            check('candidate_chain_full_catalog_metrics',lambda:ranking_audit(chain_folder,phases,cold,events,movies))
        if args.listwise_run:
            if not args.chain_run:raise ValueError('listwise audit also needs chain run')
            check('actual_local_top15_messages_permutations_metrics_latency',lambda:listwise_audit(args.listwise_run,chain_folder,movies))
    except Exception as exc:
        result['checks'].append({'name':'required_input_setup','passed':False,'error_type':type(exc).__name__,'error':str(exc)[:500]})
    result.update(finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-started,
        passed=sum(row['passed'] for row in result['checks']),total=len(result['checks']))
    result['exit_code']=0 if result['passed']==result['total'] else 1
    (args.output/'audit_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result['exit_code']


if __name__=='__main__':raise SystemExit(main())
