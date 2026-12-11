from pathlib import Path
import json
import math
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rolerec.data import Movie
from rolerec.local_llm import enrichment_messages
from rolerec.multimodal import enrichment_texts, fuse_features


class MultimodalTests(unittest.TestCase):
    def test_real_response_reparse_and_failure_fallback(self):
        movies = {1:Movie(1,'Example One (1900)',('Drama',)),2:Movie(2,'Example Two (1901)',('Comedy',))}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'generations.jsonl'
            rows = [{'item_id':item,'call':{'messages':enrichment_messages(movie),'raw_text':
                json.dumps({'tone':'quiet','audience_preference':'reflective stories','recommendation_hook':'a thoughtful choice'}) if item == 1 else '{invalid'}}
                for item,movie in movies.items()]
            path.write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')
            texts, audit = enrichment_texts(movies,path)
            self.assertEqual(audit['accepted_items'],1); self.assertEqual(audit['failed_items_using_original_text'],1)
            self.assertIn('not verified',texts[0][1]); self.assertNotIn('hypotheses',texts[1][1])
            rows[0]['call']['messages'][1]['content']='leaked target label'
            path.write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')
            with self.assertRaises(ValueError): enrichment_texts(movies,path)

    def test_missing_image_explicit_not_fabricated(self):
        text={1:[1.]+[0.]*383,2:[0.,1.]+[0.]*382}
        image={1:[1.]+[0.]*511}
        fused=fuse_features(text,image)
        self.assertEqual(len(fused[1]),897)
        self.assertAlmostEqual(math.hypot(*fused[1]),1.)
        self.assertGreater(fused[1][-1],0)
        self.assertEqual(fused[2][384:],[0.]*513)
        with self.assertRaises(ValueError): fuse_features(text,{3:[1.]+[0.]*511})
