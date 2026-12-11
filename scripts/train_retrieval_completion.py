"""Frozen six-arm retrieval protocol: content, LogQ, LLM, CLIP, adapter, sequence."""
import argparse
from dataclasses import asdict, replace
import hashlib,json,math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rolerec.adapter import AdapterTrainer
from rolerec.content_two_tower import ContentTrainer,load as load_content,_features
from rolerec.data import load_movielens
from rolerec.logq import LogQContentTrainer
from rolerec.retrieval import evaluate_retriever,PopularityScorer
from rolerec.sasrec import SequenceConfig,SequenceTrainer,load_sequence
from rolerec.split import build_split,load_config,write_split_manifest
from rolerec.two_tower import load_train_config,load as load_teacher,_read_json
from rolerec.content_features import canonical
from train_content_retriever import write_json

ARMS=('content_original','content_logq','content_llm','content_multimodal','adapter_infonce','sasrec')
TEACHER_SHA='b87af3b6e45683d5377df3e25610164be031d633f56cbf15bb808b1757e48ca2'


def read_features(directory):
    directory=Path(directory)
    rows=_read_json(directory/'features.json',128*1024*1024)
    if type(rows) is not list or any(type(row) is not list or len(row)!=2 for row in rows):
        raise ValueError('invalid feature cache rows')
    if len(rows)!=len({row[0] for row in rows}):raise ValueError('duplicate feature cache item')
    features=dict(rows)
    metadata=_read_json(directory/'metadata.json',1024*1024)
    checked,metadata,_=_features(features,metadata)
    if hashlib.sha256(canonical([[item,list(checked[item])] for item in sorted(checked)])).hexdigest()!=metadata['feature_sha256']:
        raise ValueError('feature metadata/content digest mismatch')
    return {k:list(v) for k,v in checked.items()},metadata


def run(args):
    output=args.output.resolve();allowed=(ROOT/'data/processed').resolve()
    if output==allowed or not output.is_relative_to(allowed):raise ValueError('real artifacts must stay in data/processed')
    output.mkdir(parents=True,exist_ok=False)
    split_config=load_config(ROOT/'configs/movielens_day2.json')
    ranking=replace(split_config,ks=(10,20,50))
    config=load_train_config(ROOT/'configs/movielens_day3.json')
    paths={name:ROOT/'data/raw/ml-1m'/name for name in ('movies.dat','ratings.dat')}
    paths['teacher']=args.teacher
    for kind in ('original','enriched','multimodal'):
        for name in ('features.json','metadata.json'):paths[kind+'/'+name]=args.features_dir/kind/name
    hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}
    pin=json.loads((ROOT/'data/manifests/movielens-1m.json').read_text(encoding='utf-8'))
    if any(hashes[k]!=pin['files'][k]['sha256'] for k in ('movies.dat','ratings.dat')):raise ValueError('dataset hash mismatch')
    if hashes['teacher']!=TEACHER_SHA:raise ValueError('teacher is not frozen Day3 validation-selected checkpoint')
    data=load_movielens(ROOT/'data/raw/ml-1m');split=build_split(data,split_config)
    manifest=write_split_manifest(output/'split',data,split,split_config)
    if not manifest['accounting_balanced'] or not all(manifest['checks'].values()):raise ValueError('split invariant')
    caches={name:read_features(args.features_dir/name) for name in ('original','enriched','multimodal')}
    if any(set(value[0])!=set(data.movies) for value in caches.values()):raise ValueError('cache catalog mismatch')
    teacher=load_teacher(args.teacher)
    summary={'schema_version':1,'mode':'movielens','input_sha256':hashes,'split':manifest,
        'content_config':asdict(config),'sequence_config':asdict(SequenceConfig()),'arms':{},
        'selection':{'metric':'validation_recall@20','tie':'earliest_epoch','epochs':5,'test_used':False},
        'limitations':['Previously seen historical test; one seed, no significance claim.',
            'LogQ uses marginal batch inclusion; known-positive masks break a simple unbiased-full-softmax interpretation.',
            'Only 400 items were sent to Qwen; semantic truth is unreviewed; parse failures retain original text.',
            'Only 16/3883 actual historical-film posters; no claim of representative multimodal coverage.',
            'Adapter freezes the previous validation-selected ID model and pairs train items only.',
            'SASRec-style right-padding/one-loss-per-prefix variant is not paper-identical or equal-update to the tower arms.']}
    for arm in ARMS:
        folder=output/arm;folder.mkdir()
        key={'content_original':'original','content_logq':'original','content_llm':'enriched',
             'content_multimodal':'multimodal','adapter_infonce':'multimodal'}.get(arm)
        if arm=='sasrec':trainer=SequenceTrainer(split.train,split_config.positive_threshold)
        elif arm=='adapter_infonce':trainer=AdapterTrainer(teacher,*caches[key],config)
        else:trainer=(LogQContentTrainer if arm=='content_logq' else ContentTrainer)(
            split.train,split_config.positive_threshold,config,*caches[key])
        initial=trainer.parameter_hash();history=[];best=-1.;chosen=None
        for epoch in range(1,6):
            stats=trainer.train_epoch()
            val=evaluate_retriever(split,data.movies,ranking,trainer,folder/f'validation-{epoch}',phases=('val',),write_predictions=False)
            recall=val['phases']['val']['slices']['all']['metrics']['recall@20']
            if type(recall) not in (int,float) or not math.isfinite(recall):raise ValueError('undefined validation recall')
            row={'epoch':epoch,'training':stats,'validation_recall@20':recall,'validation':val}
            history.append(row);write_json(folder/f'epoch-{epoch}.json',row)
            if recall>best:
                best=recall;chosen=epoch;trainer.save(folder/f'checkpoint-{epoch}.json')
            print(json.dumps({'arm':arm,'epoch':epoch,'validation_recall@20':recall,'training':stats}),file=sys.stderr,flush=True)
        checkpoint=folder/f'checkpoint-{chosen}.json'
        if arm=='sasrec':selected=load_sequence(checkpoint,split.train)
        elif arm=='adapter_infonce':selected=AdapterTrainer(teacher,*caches[key],config).restore(checkpoint)
        else:selected=load_content(checkpoint)
        if selected.parameter_hash()==initial:raise ValueError('selected model did not learn')
        evaluation=evaluate_retriever(split,data.movies,ranking,selected,folder/'evaluation')
        summary['arms'][arm]={'history':history,'selected_epoch':chosen,'metadata':selected.metadata(),
            'training_protocol':trainer.metadata(),'initial_parameter_hash':initial,
            'checkpoint_path':checkpoint.relative_to(output).as_posix(),
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'evaluation':evaluation}
        del trainer,selected
    summary['popularity']=evaluate_retriever(split,data.movies,ranking,PopularityScorer(split.train,4),output/'popularity')
    if hashes!={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}:raise ValueError('input changed')
    summary['input_unchanged']=True;write_json(output/'summary.json',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features-dir',type=Path,required=True)
    parser.add_argument('--teacher',type=Path,default=ROOT/'data/processed/20261206T125316773624+0800-day3/movielens/checkpoint-epoch-1.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:print(json.dumps(run(args),ensure_ascii=False,indent=2,allow_nan=False))
    except (ValueError,OSError,RuntimeError,TypeError) as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr);raise SystemExit(2)
