"""Target-blind multi-route retrieval and fixed two-task ranking."""
from collections import defaultdict
import math
import time
import torch
from .ann import FaissIndex,reciprocal_rank_fusion
from .data import integer


class RetrievalChain:
    def __init__(self,content,sequence,ranker,train_events,catalog_ids,*,route_budget=100,union_budget=300):
        integer(route_budget,'route_budget',1,1000);integer(union_budget,'union_budget',1,3000)
        self.content,self.sequence,self.ranker=content,sequence,ranker
        self.ids=tuple(sorted(catalog_ids));self.allowed=set(self.ids)
        if not self.ids or len(self.ids)!=len(self.allowed):raise ValueError('catalog must be nonempty unique')
        self.route_budget,self.union_budget=route_budget,union_budget
        self.seen=defaultdict(set)
        for event in train_events:self.seen[event.user_id].add(event.item_id)
        self.popular=sorted(self.ids,key=lambda item:(-content.positive_counts.get(item,0),item))
        content.model.eval()
        with torch.inference_mode():
            full=content.model['item'].catalog_vectors(content._catalog_id_indices,content._feature_matrix).tolist()
        self.vectors={item:full[content._catalog_index[item]] for item in self.ids}
        self.index=FaissIndex(self.vectors,kind='hnsw')
        self.cache={}

    def query_vector(self,user):
        if user not in self.content.user_to_index:return None
        with torch.inference_mode():
            return self.content.model['user'](torch.tensor([self.content.user_to_index[user]]))[0].tolist()

    def recommend(self,user):
        integer(user,'user',1)
        if user in self.cache:return self.cache[user]
        started=time.perf_counter();seen=self.seen.get(user,set()) & self.allowed
        vector=self.query_vector(user)
        if vector is None:
            content_route=[item for item in self.popular if item not in seen][:self.route_budget]
            search_seconds=0.
        else:
            # Overfetch enough to remove every seen item without consulting a target.
            searched=self.index.search(vector,min(len(self.ids),self.route_budget+len(seen)))
            content_route=[item for item in searched['items'] if item not in seen][:self.route_budget]
            search_seconds=searched['search_seconds']
        sequence_scores=self.sequence.score(user,self.ids)
        sequence_order=sorted(zip(self.ids,sequence_scores),key=lambda pair:(-pair[1],pair[0]))
        sequence_route=[item for item,score in sequence_order if item not in seen][:self.route_budget]
        popularity_route=[item for item in self.popular if item not in seen][:self.route_budget]
        routes=[content_route,sequence_route,popularity_route]
        candidates=reciprocal_rank_fusion(routes,self.union_budget)
        # Existing full-catalog evaluation retains a current target even when it
        # was seen in train. Score ALL seen IDs here, target-blind, so that its
        # external evaluator may retain that one ID. Serving top15 excludes all.
        evaluated=sorted(set(candidates)|seen)
        values=self.ranker.score(user,evaluated)
        if len(values)!=len(evaluated) or any(not math.isfinite(v) or v<=-1e25 for v in values):
            raise ValueError('invalid candidate ranker output')
        scores=dict(zip(evaluated,values))
        ranked=sorted(candidates,key=lambda item:(-scores[item],item))
        row={'user_id':user,'routes':{'content_hnsw':content_route,'sequence':sequence_route,'popularity':popularity_route},
             'rrf_candidates':candidates,'ranked_unseen':ranked,'scores':scores,
             'retrieved_unseen_count':len(candidates),'protocol_seen_restore_count':len(seen),
             'content_user_fallback':vector is None,'faiss_search_seconds':search_seconds,
             'recommend_seconds':time.perf_counter()-started}
        self.cache[user]=row
        return row

    def score(self,user_id,candidate_ids):
        if tuple(candidate_ids)!=self.ids:raise ValueError('phase candidate universe changed')
        row=self.recommend(user_id)
        return [row['scores'].get(item,-1e30) for item in candidate_ids]


def category_ild(items,movies):
    """Mean pairwise genre Jaccard distance; no semantic-quality claim."""
    if len(items)!=len(set(items)) or any(item not in movies for item in items):raise ValueError('invalid ILD items')
    if len(items)<2:return None
    total=0.;pairs=0
    for i,left in enumerate(items):
        first=set(movies[left].genres)
        for right in items[i+1:]:
            second=set(movies[right].genres);union=first|second
            total+=1-len(first&second)/len(union) if union else 0.
            pairs+=1
    return total/pairs
