from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rolerec.data import Rating,Movie
from rolerec.content_two_tower import ContentTrainer
from rolerec.two_tower import TrainConfig
from rolerec.sasrec import SequenceTrainer,SequenceConfig
from rolerec.retrieval_chain import RetrievalChain,category_ild


class FixedRanker:
    def score(self,user,items):return [float(item)/10 for item in items]


class ChainTests(unittest.TestCase):
    def test_actual_index_routes_and_target_blind_seen_policy(self):
        events=[Rating(str(i),user,item,5,t) for i,(user,item,t) in enumerate([(1,1,1),(1,2,2),(1,3,3),(2,4,1),(2,3,2)])]
        features={1:[1.,0.],2:[0.,1.],3:[-1.,0.],4:[0.,-1.],5:[.6,.8],6:[.8,-.6]}
        tower=ContentTrainer(events,4,TrainConfig(dim=2,hidden_dim=4,batch_size=3,epochs=1),features,{})
        tower.train_epoch()
        sequence=SequenceTrainer(events,config=SequenceConfig(dim=4,heads=2,length=3,blocks=1,epochs=1,dropout=0.))
        sequence.train_epoch()
        chain=RetrievalChain(tower,sequence,FixedRanker(),events,list(features),route_budget=2,union_budget=4)
        row=chain.recommend(1)
        self.assertFalse(set(row['ranked_unseen'])&{1,2,3})
        self.assertEqual(row['protocol_seen_restore_count'],3)
        self.assertLessEqual(row['retrieved_unseen_count'],4)
        self.assertEqual(row['ranked_unseen'],sorted(row['ranked_unseen'],reverse=True))
        scores=chain.score(1,tuple(sorted(features)))
        self.assertEqual(scores[0],.1) # retained only for the external legacy protocol
        self.assertTrue(chain.recommend(999)['content_user_fallback'])
        with self.assertRaises(ValueError):chain.score(1,(1,2))

    def test_ild_hand_calculation(self):
        movies={1:Movie(1,'a',('A',)),2:Movie(2,'b',('A','B')),3:Movie(3,'c',('C',))}
        self.assertAlmostEqual(category_ild([1,2,3],movies),2.5/3)
        self.assertIsNone(category_ild([1],movies))
        with self.assertRaises(ValueError):category_ild([1,1],movies)
