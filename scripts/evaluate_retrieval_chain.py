"""Actual FAISS/sequence/popularity -> RRF -> frozen two-task ranking benchmark."""
import argparse
from dataclasses import replace
import hashlib,json,time
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rolerec.ann import FaissIndex,empirical_percentile
from rolerec.content_two_tower import load as load_content
from rolerec.data import load_movielens
from rolerec.multitask import load_multitask,FusionScorer
from rolerec.retrieval import evaluate_retriever
from rolerec.retrieval_chain import RetrievalChain,category_ild
from rolerec.sasrec import load_sequence
from rolerec.split import load_config,build_split
from train_retrieval_completion import read_features
from train_content_retriever import write_json

INTENTS=('I want a light and relaxing movie experience.','I want suspense and an engaging mystery.','I want a thoughtful emotional story.')


def run(args):
    output=args.output.resolve()
    if output==(ROOT/'data/processed').resolve() or not output.is_relative_to((ROOT/'data/processed').resolve()):raise ValueError('private artifacts must remain local')
    output.mkdir(parents=True,exist_ok=False)
    config=load_config(ROOT/'configs/movielens_day2.json');data=load_movielens(ROOT/'data/raw/ml-1m');split=build_split(data,config)
    source=ROOT/'data/manifests/movielens-1m.json';pin=json.loads(source.read_text(encoding='utf-8'))
    for name in ('ratings.dat','movies.dat'):
        if hashlib.sha256((ROOT/'data/raw/ml-1m'/name).read_bytes()).hexdigest()!=pin['files'][name]['sha256']:raise ValueError('source mismatch')
    retrieval=json.loads((args.retrieval_dir/'summary.json').read_text(encoding='utf-8'))
    multi=json.loads((args.multitask_dir/'summary.json').read_text(encoding='utf-8'))
    paths={'content':args.retrieval_dir/retrieval['arms']['content_original']['checkpoint_path'],
           'sequence':args.retrieval_dir/retrieval['arms']['sasrec']['checkpoint_path'],
           'ranker':args.multitask_dir/'din_ple'/Path(multi['models']['din_ple']['checkpoint_path']).name}
    expected={'content':retrieval['arms']['content_original']['checkpoint_sha256'],
              'sequence':retrieval['arms']['sasrec']['checkpoint_sha256'],'ranker':multi['models']['din_ple']['checkpoint_sha256']}
    if expected!={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}:raise ValueError('selected checkpoint binding mismatch')
    features,_=read_features(args.features_dir/'original')
    content=load_content(paths['content']);sequence=load_sequence(paths['sequence'],split.train)
    ranker=FusionScorer(load_multitask(paths['ranker'],split.train,features))
    summary={'schema_version':1,'input_checkpoint_sha256':expected,'phases':{},
        'protocol':{'route_budget':100,'union_budget':300,'fusion':'RRF(offset=60)',
            'ranker':'0.5 sigmoid(liked)+0.5 sigmoid(return_7d) frozen DIN+PLE',
            'checkpoint_selection':'fixed architecture choices; each checkpoint selected by its earlier validation rule',
            'serving_seen_policy':'exclude all train ratings',
            'legacy_evaluation_seen_policy':'score all seen IDs additionally, external evaluator retains only its current target',
            'static_catalog_available':True,'index_threads':1,'latency_scope':'single-process CPU kernels and separate target-blind recommendation wall time',
            'no_online_SLA_claim':True,'test_previously_seen':True}}
    chains={}
    for phase in ('val','test'):
        excluded=set(split.test_cold_ids if phase=='val' else split.val_cold_ids)
        ids=tuple(sorted(set(data.movies)-excluded))
        chain=RetrievalChain(content,sequence,ranker,split.train,ids)
        chains[phase]=chain;folder=output/phase;folder.mkdir()
        write_json(folder/'vectors.json',[[item,chain.vectors[item]] for item in ids])
        users=sorted({e.user_id for e in getattr(split,phase) if e.rating>=4 and e.user_id in content.user_to_index})
        train_ids=sorted(set(content.item_ids)&set(ids))
        indices={'flat':FaissIndex(chain.vectors,kind='flat'),'ivf':FaissIndex(chain.vectors,kind='ivf',training_ids=train_ids),'hnsw':chain.index}
        index_metadata={name:index.save(folder/('index-'+name)) for name,index in indices.items()}
        query_vectors={user:chain.query_vector(user) for user in users}
        # Ten actual query warmups per index; no labels enter this operation.
        for index in indices.values():
            for user in users[:10]:index.search(query_vectors[user],min(200,len(ids)))
        rows=[];latencies={k:[] for k in indices};agreement={name:{k:[] for k in (20,50,200)} for name in ('ivf','hnsw')}
        for user in users:
            results={name:index.search(query_vectors[user],min(200,len(ids))) for name,index in indices.items()}
            for name,result in results.items():latencies[name].append(result['search_seconds'])
            for name in agreement:
                for k in (20,50,200):agreement[name][k].append(len(set(results[name]['items'][:k])&set(results['flat']['items'][:k]))/min(k,len(ids)))
            rows.append({'user_id':user,'query_vector':query_vectors[user],'results':results})
        with (folder/'ann_queries.jsonl').open('x',encoding='utf-8') as stream:
            for row in rows:stream.write(json.dumps(row,allow_nan=False)+'\n')
        evaluation=evaluate_retriever(split,data.movies,replace(config,ks=(10,20,50)),chain,folder/'evaluation',phases=(phase,))
        events=[e for e in getattr(split,phase) if e.rating>=4]
        coverage={key:sum(e.item_id in chain.recommend(e.user_id)['routes'][key] for e in events) for key in ('content_hnsw','sequence','popularity')}
        coverage['union']=sum(e.item_id in chain.recommend(e.user_id)['rrf_candidates'] for e in events)
        with (folder/'recommendations.jsonl').open('x',encoding='utf-8') as stream:
            for user in sorted(chain.cache):stream.write(json.dumps(chain.cache[user],allow_nan=False)+'\n')
        summary['phases'][phase]={'indices':index_metadata,'ann_query_count':len(users),'warmup_queries_per_index':min(10,len(users)),
            'ann_recall_vs_exact':{name:{str(k):sum(values)/len(values) for k,values in metrics.items()} for name,metrics in agreement.items()},
            'search_latency_seconds':{name:{'p50':empirical_percentile(values,.5),'p99':empirical_percentile(values,.99),'count':len(values)} for name,values in latencies.items()},
            'recommendation_latency_seconds':{'p99':empirical_percentile([r['recommend_seconds'] for r in chain.cache.values()],.99),'count':len(chain.cache)},
            'unseen_candidate_coverage':{'query_count':len(events),'target_hits':coverage,'train_seen_target_queries':sum(e.item_id in chain.seen.get(e.user_id,set()) for e in events)},
            'evaluation':evaluation}
    # Fixed event-hash sample is chosen without filtering by hits or model success.
    queries=sorted([e for e in split.test if e.rating>=4],key=lambda e:hashlib.sha256(('20261211:'+e.event_id).encode()).hexdigest())[:60]
    with (output/'rerank_jobs.jsonl').open('x',encoding='utf-8') as stream:
        for index,event in enumerate(queries):
            top=chains['test'].recommend(event.user_id)['ranked_unseen'][:15]
            if len(top)!=15:raise ValueError('insufficient fixed Top15 candidates')
            history=sequence.history.frozen(event.user_id)[-10:]
            visible={'simulated_intent':INTENTS[index%len(INTENTS)],'history':[{'title':data.movies[item].title,'genres':list(data.movies[item].genres)} for item in history],
                'candidates':[{'item_id':item,'title':data.movies[item].title,'genres':list(data.movies[item].genres)} for item in top]}
            row={'query_id':event.event_id,'visible':visible,'evaluation_only':{'user_id':event.user_id,'timestamp':event.timestamp,'target_item_id':event.item_id},
                 'base_ranking':top,'base_ild_at_10':category_ild(top[:10],data.movies)}
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    summary['rerank_jobs']={'count':len(queries),'selection':'first60_sha256(20261211:event_id)_positive_test_events',
        'sha256':hashlib.sha256((output/'rerank_jobs.jsonl').read_bytes()).hexdigest(),'intent':'three fixed simulated intents round-robin; no user stated intent labels'}
    if expected!={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}:raise ValueError('checkpoint mutated')
    write_json(output/'summary.json',summary);return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('retrieval-dir','multitask-dir','features-dir','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    try:print(json.dumps(run(args),indent=2,allow_nan=False))
    except (ValueError,OSError,RuntimeError,TypeError) as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr);raise SystemExit(2)
