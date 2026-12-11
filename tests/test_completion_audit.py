from pathlib import Path
import itertools,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_completion import auc,observed,labels


class CompletionAuditTests(unittest.TestCase):
    def test_rank_sum_against_pairwise_oracle(self):
        for n in range(1,6):
            for ys in itertools.product((0,1),repeat=n):
                for scores in itertools.product((0.,1.),repeat=n):
                    positive=[s for y,s in zip(ys,scores) if y];negative=[s for y,s in zip(ys,scores) if not y]
                    expected=sum((p>q)+.5*(p==q) for p in positive for q in negative)/(len(positive)*len(negative)) if positive and negative else None
                    self.assertEqual(auc(list(zip(ys,scores))),expected)

    def test_single_class_exclusion_event_weighted(self):
        result=observed([(1,0,0.),(1,1,1.),(2,1,0.),(3,1,0.),(3,0,1.),(3,0,1.)])
        self.assertAlmostEqual(result['gauc'],2/5)
        self.assertEqual(result['eligible_users'],2);self.assertEqual(result['eligible_events'],5)

    def test_independent_strict_time_and_window_end(self):
        events={'a':(1,1,5,0),'b':(1,2,2,0),'c':(1,3,4,604800),'d':(2,1,5,0)}
        result=labels(events,604801)
        self.assertEqual(result,{'a':(1,1),'b':(0,1),'c':(1,None),'d':(1,0)})
        self.assertIsNone(labels(events,604800)['a'][1])
