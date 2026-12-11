"""Run 60 actual local Qwen Top15 reranking calls with failures retained."""
import argparse
from datetime import datetime,timezone
import hashlib,json,time
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rolerec.ann import empirical_percentile
from rolerec.data import load_movielens
from rolerec.evaluation import binary_ranking_metrics
from rolerec.listwise import messages,parse_ranking
from rolerec.local_llm import LocalQwen,verify_qwen
from rolerec.retrieval_chain import category_ild
from rolerec.ranking_data import PositiveHistoryIndex
from rolerec.split import load_config,build_split


def run(args):
    output=args.output.resolve()
    if output==(ROOT/'data/processed').resolve() or not output.is_relative_to((ROOT/'data/processed').resolve()):raise ValueError('raw model calls must remain ignored')
    chain=json.loads((args.chain_dir/'summary.json').read_text(encoding='utf-8'))
    path=args.chain_dir/'rerank_jobs.jsonl';before=hashlib.sha256(path.read_bytes()).hexdigest()
    if before!=chain['rerank_jobs']['sha256']:raise ValueError('frozen jobs hash mismatch')
    jobs=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if len(jobs)!=60 or len({job['query_id'] for job in jobs})!=60:raise ValueError('fixed60 query count/identity mismatch')
    data=load_movielens(ROOT/'data/raw/ml-1m');config=load_config(ROOT/'configs/movielens_day2.json');split=build_split(data,config)
    source_pin=json.loads((ROOT/'data/manifests/movielens-1m.json').read_text(encoding='utf-8'))
    source_hash={name:hashlib.sha256((ROOT/'data/raw/ml-1m'/name).read_bytes()).hexdigest() for name in ('ratings.dat','movies.dat')}
    if any(source_hash[name]!=source_pin['files'][name]['sha256'] for name in source_hash):raise ValueError('source dataset differs from official pin')
    history=PositiveHistoryIndex(split.train,4,20)
    expected=sorted([e for e in split.test if e.rating>=4],key=lambda e:hashlib.sha256(('20261211:'+e.event_id).encode()).hexdigest())[:60]
    if [e.event_id for e in expected]!=[job['query_id'] for job in jobs]:raise ValueError('query sampling changed')
    for event,job in zip(expected,jobs):
        if job['evaluation_only']!={'user_id':event.user_id,'timestamp':event.timestamp,'target_item_id':event.item_id}:raise ValueError('evaluation identity mismatch')
        visible=job['visible'];messages(visible)
        if job['base_ranking']!=[item['item_id'] for item in visible['candidates']]:raise ValueError('candidate order mismatch')
        expected_history=[{'title':data.movies[item].title,'genres':list(data.movies[item].genres)} for item in history.frozen(event.user_id)[-10:]]
        if visible['history']!=expected_history:raise ValueError('history is not frozen train-only')
        for movie in visible['candidates']:
            source=data.movies[movie['item_id']]
            if movie!={'item_id':source.item_id,'title':source.title,'genres':list(source.genres)}:raise ValueError('candidate metadata differs from source')
    output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();model=LocalQwen(args.model_dir,args.device);load_seconds=time.perf_counter()-started
    rows=[]
    with (output/'calls.jsonl').open('x',encoding='utf-8') as stream:
        for job in jobs:
            start=time.perf_counter()
            # Only the visible object crosses the model interface. Evaluation
            # target, user ID, event timestamp and query ID never enter messages.
            call=model.complete(messages(job['visible']),max_new_tokens=160)
            error=None
            try:ranking=parse_ranking(call['raw_text'],job['base_ranking'])
            except (ValueError,TypeError) as exc:
                error=str(exc);ranking=list(job['base_ranking'])
            elapsed=time.perf_counter()-start
            target=job['evaluation_only']['target_item_id']
            row={'query_id':job['query_id'],'call':call,'strict_permutation_valid':error is None,'error':error,
                'used_fallback':error is not None,'effective_ranking':ranking,'call_and_parse_seconds':elapsed,
                'base_metrics':binary_ranking_metrics(job['base_ranking'],{target},(10,)),
                'effective_metrics':binary_ranking_metrics(ranking,{target},(10,)),
                'target_in_top15':target in job['base_ranking'],
                'base_ild_at_10':category_ild(job['base_ranking'][:10],data.movies),
                'effective_ild_at_10':category_ild(ranking[:10],data.movies)}
            rows.append(row);stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
            print(json.dumps({'completed':len(rows),'strict_permutation_valid':error is None}),file=sys.stderr,flush=True)
    if before!=hashlib.sha256(path.read_bytes()).hexdigest() or model.asset_hashes!=verify_qwen(args.model_dir):raise ValueError('jobs or model asset changed')
    if source_hash!={name:hashlib.sha256((ROOT/'data/raw/ml-1m'/name).read_bytes()).hexdigest() for name in source_hash}:raise ValueError('source changed during reranking')
    valid=[row for row in rows if row['strict_permutation_valid']]
    deltas=[row['effective_metrics']['ndcg@10']-row['base_metrics']['ndcg@10'] for row in rows]
    summary={'schema_version':1,'finished_at':datetime.now(timezone.utc).isoformat(),'backend':model.metadata,
        'jobs_sha256':before,'source_sha256':source_hash,'query_count':60,'strict_permutation_success':sum(r['strict_permutation_valid'] for r in rows),
        'failures_using_base_order':sum(r['used_fallback'] for r in rows),'attempts_per_query':1,'retry_count':0,
        'target_in_top15_count':sum(row['target_in_top15'] for row in rows),
        'paired_ndcg10_delta':{'denominator':60,'mean':sum(deltas)/60,'positive':sum(v>0 for v in deltas),'zero':sum(v==0 for v in deltas),'negative':sum(v<0 for v in deltas)},
        'valid_permutation_subset_diagnostic':{'count':len(valid),'base_ndcg@10':sum(r['base_metrics']['ndcg@10'] for r in valid)/len(valid) if valid else None,'effective_ndcg@10':sum(r['effective_metrics']['ndcg@10'] for r in valid)/len(valid) if valid else None,'primary_metric':False},
        'input_tokens':sum(r['call']['input_tokens'] for r in rows),'output_tokens':sum(r['call']['output_tokens'] for r in rows),
        'model_load_seconds':load_seconds,'generation_seconds':sum(r['call']['elapsed_seconds'] for r in rows),
        'latency_seconds':{'scope':'complete() including tokenize/transfer/generate/decode plus strict parse, excludes one-time model loading and candidate generation',
            'count':len(rows),'warmup_excluded':0,'p50':empirical_percentile([r['call_and_parse_seconds'] for r in rows],.5),
            'p99':empirical_percentile([r['call_and_parse_seconds'] for r in rows],.99),'includes_failed_calls':True},
        'base':{'ndcg@10':sum(r['base_metrics']['ndcg@10'] for r in rows)/60,'recall@10':sum(r['base_metrics']['recall@10'] for r in rows)/60,'genre_ild@10':sum(r['base_ild_at_10'] for r in rows)/60},
        'effective_with_fallback':{'ndcg@10':sum(r['effective_metrics']['ndcg@10'] for r in rows)/60,'recall@10':sum(r['effective_metrics']['recall@10'] for r in rows)/60,'genre_ild@10':sum(r['effective_ild_at_10'] for r in rows)/60},
        'metric_scope':'single-positive observed-rating queries; absent Top15 targets remain zero; simulated intent has no relevance ground truth',
        'human_review':'pending','online_latency_SLA':False,'semantic_intent_accuracy_measured':False}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chain-dir',type=Path,required=True);parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu');parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:print(json.dumps(run(args),ensure_ascii=False,indent=2,allow_nan=False))
    except (ValueError,OSError,RuntimeError,TypeError) as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr);raise SystemExit(2)
