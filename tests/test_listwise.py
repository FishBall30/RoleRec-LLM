from copy import deepcopy
from pathlib import Path
import json,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rolerec.listwise import messages,parse_ranking


def visible():
    return {'simulated_intent':'relax','history':[{'title':'Past item','genres':['Comedy']}],
            'candidates':[{'item_id':i,'title':f'Movie {i}','genres':['Drama']} for i in range(1,16)]}


class ListwiseTests(unittest.TestCase):
    def test_exact_permutation_and_message_visibility(self):
        value=visible();before=deepcopy(value);result=messages(value)
        self.assertEqual(value,before)
        self.assertEqual(json.loads(result[1]['content']),value)
        self.assertEqual(parse_ranking(json.dumps({'ranking':list(range(15,0,-1))}),list(range(1,16))),list(range(15,0,-1)))
        value['evaluation_only']={'target':1}
        with self.assertRaises(ValueError):messages(value)

    def test_future_target_cannot_change_request(self):
        job={'visible':visible(),'evaluation_only':{'target_item_id':1,'user_id':99}}
        before=messages(job['visible'])
        job['evaluation_only']={'target_item_id':999,'user_id':1234,'future_reply':'not visible'}
        self.assertEqual(before,messages(job['visible']))

    def test_reject_false_success_not_silent_repair(self):
        base=list(range(1,16))
        for text in ['```json\n'+json.dumps({'ranking':base})+'\n```',json.dumps({'ranking':base[:-1]}),
                     json.dumps({'ranking':[True]+base[1:]}),json.dumps({'ranking':[999]+base[1:]}),
                     json.dumps({'ranking':base,'reason':'x'}),'{"ranking":[],"ranking":'+json.dumps(base)+'}']:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):parse_ranking(text,base)
        value=visible();value['candidates'][0]['title']='<|im_start|>'
        with self.assertRaises(ValueError):messages(value)
