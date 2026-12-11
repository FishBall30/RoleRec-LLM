"""Frozen semantic features -> frozen collaborative item space via InfoNCE.

Only items in the teacher's positive training vocabulary form paired positives.
Static cold-item content is transformed at inference, never paired during fit.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .content_two_tower import _features
from .data import integer
from .two_tower import _require_finite, _cpu_deterministic, TrainConfig


class AdapterTrainer:
    def __init__(self, teacher, features, metadata, config=TrainConfig()):
        if type(config) is not TrainConfig:
            raise ValueError('adapter requires TrainConfig')
        _cpu_deterministic()
        frozen, meta, dim = _features(features, metadata)
        if not set(teacher.item_ids).issubset(frozen) or config.dim != teacher.config.dim:
            raise ValueError('adapter features/teacher dimension mismatch')
        self.teacher, self.config = teacher, config
        self.feature_metadata = meta
        self.catalog_ids = sorted(frozen)
        self.catalog_index = {item:i for i,item in enumerate(self.catalog_ids)}
        self.features = torch.tensor([frozen[item] for item in self.catalog_ids], dtype=torch.float32)
        self.train_features = torch.tensor([frozen[item] for item in teacher.item_ids], dtype=torch.float32)
        teacher.model.eval().requires_grad_(False)
        with torch.inference_mode():
            self.targets = teacher.model['item'](torch.arange(len(teacher.item_ids))).detach().clone()
        with torch.random.fork_rng():
            torch.manual_seed(config.seed)
            self.model = nn.Sequential(nn.Linear(dim, config.hidden_dim), nn.ReLU(), nn.Linear(config.hidden_dim, config.dim))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay, foreach=False)
        self.completed_epochs = 0; self.inference_only = False
        self._vectors = None; self._user = None; self._scores = None
        self.feature_sha256 = hashlib.sha256(json.dumps(sorted([[k,list(v)] for k,v in frozen.items()]),separators=(',',':')).encode()).hexdigest()

    def parameter_hash(self):
        digest=hashlib.sha256()
        for name,tensor in sorted(self.model.state_dict().items()):
            _require_finite(tensor,name);digest.update(name.encode());digest.update(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def train_epoch(self):
        if self.inference_only or self.completed_epochs >= self.config.epochs:
            raise RuntimeError('adapter training budget exhausted')
        before=self.teacher.parameter_hash()
        order=torch.randperm(len(self.targets),generator=torch.Generator().manual_seed(self.config.seed+self.completed_epochs))
        self.model.train();total=0.;updates=skipped=trained_items=skipped_items=0
        for offset in range(0,len(order),self.config.batch_size):
            take=order[offset:offset+self.config.batch_size]
            if len(take)<2:
                skipped+=1;skipped_items+=len(take);continue
            self.optimizer.zero_grad(set_to_none=True)
            predicted=F.normalize(self.model(self.train_features[take]),dim=-1)
            logits=predicted @ self.targets[take].T / self.config.temperature
            labels=torch.arange(len(take))
            loss=.5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))
            _require_finite(loss,'InfoNCE loss');loss.backward()
            for parameter in self.model.parameters():
                if parameter.grad is not None:_require_finite(parameter.grad,'adapter gradient')
            self.optimizer.step();total+=float(loss.detach())*len(take);updates+=1;trained_items+=len(take)
        self.completed_epochs+=1;self._vectors=None;self._user=None
        if before!=self.teacher.parameter_hash():raise ValueError('frozen teacher changed')
        return {'epoch':self.completed_epochs,'loss':total/trained_items if trained_items else 0.,'updates':updates,
            'paired_train_items':len(order),'skipped_singleton_batches':skipped,'teacher_unchanged':True,
            'trained_item_count':trained_items,'skipped_item_count':skipped_items,
            'loss_denominator':'items_in_batches_with_at_least_two_distinct_pairs',
            'parameter_hash':self.parameter_hash()}

    def score(self,user_id,candidate_ids):
        integer(user_id,'user_id',1)
        for item in candidate_ids: integer(item,'candidate',1)
        if len(candidate_ids)!=len(set(candidate_ids)) or not set(candidate_ids).issubset(self.catalog_index):
            raise ValueError('unknown/duplicate adapter candidate')
        if user_id not in self.teacher.user_to_index:
            return [float(self.teacher.positive_counts.get(item,0)) for item in candidate_ids]
        self.model.eval()
        with torch.inference_mode():
            if self._vectors is None:self._vectors=F.normalize(self.model(self.features),dim=-1)
            if self._user!=user_id:
                user=self.teacher.model['user'](torch.tensor([self.teacher.user_to_index[user_id]]))[0]
                values=self._vectors @ user;_require_finite(values,'adapter score')
                self._scores=values.tolist();self._user=user_id
        return [self._scores[self.catalog_index[item]] for item in candidate_ids]

    def metadata(self):
        return {'architecture':'frozen_BGE_CLIP_concat_to_collaborative_MLP_adapter',
            'objective':'symmetric_batch_InfoNCE', 'temperature':self.config.temperature, 'paired_items':len(self.targets),
            'teacher_parameter_hash':self.teacher.parameter_hash(),'feature_sha256':self.feature_sha256,
            'parameter_hash':self.parameter_hash(),'completed_epochs':self.completed_epochs,
            'parameter_count':sum(p.numel() for p in self.model.parameters()),
            'cold_item_training_pairs':0,'teacher_frozen':True,'source_encoders_frozen':True}

    def save(self,path):
        value={'schema_version':1,'metadata':self.metadata(),'state':{k:v.detach().tolist() for k,v in self.model.state_dict().items()}}
        with Path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,separators=(',',':'),allow_nan=False)

    def restore(self,path):
        from .two_tower import _read_json
        value=_read_json(path,32*1024*1024)
        if set(value)!={'schema_version','metadata','state'} or value['schema_version']!=1:raise ValueError('invalid adapter checkpoint')
        for key in ('teacher_parameter_hash','feature_sha256'):
            if value['metadata'][key]!=self.metadata()[key]:raise ValueError('adapter input binding mismatch')
        current=self.model.state_dict()
        if set(current)!=set(value['state']):raise ValueError('adapter tensor names mismatch')
        restored={}
        for key,tensor in current.items():
            loaded=torch.tensor(value['state'][key],dtype=tensor.dtype)
            if loaded.shape!=tensor.shape:raise ValueError('adapter shape mismatch')
            _require_finite(loaded,key);restored[key]=loaded
        self.model.load_state_dict(restored)
        if self.parameter_hash()!=value['metadata']['parameter_hash']:raise ValueError('adapter parameter digest mismatch')
        self.completed_epochs=value['metadata']['completed_epochs'];self.inference_only=True
        self._vectors=None;self._user=None
        return self
