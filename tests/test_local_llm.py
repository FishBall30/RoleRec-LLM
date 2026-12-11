from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rolerec.data import Movie
from rolerec.local_llm import enrichment_messages, parse_enrichment, strict_json


class LocalLLMTests(unittest.TestCase):
    def test_no_labels_or_private_user_in_messages(self):
        messages = enrichment_messages(Movie(1, "Example (1990)", ("Comedy",)))
        self.assertEqual(set(strict_json(messages[1]["content"])), {"title", "genres"})
        self.assertEqual([m["role"] for m in messages], ["system", "user"])

    def test_strict_parser_rejects_duplicate_nonfinite_wrapped_or_extra(self):
        valid = '{"tone":"light","audience_preference":"comedy fans","recommendation_hook":"playful situations"}'
        self.assertEqual(parse_enrichment(valid)["tone"], "light")
        for text in ('{"tone": "a", "tone":"b"}', '{"v":NaN}', '```json\n' + valid + '\n```',
                     valid[:-1] + ',"verified":true}', valid.replace('"light"', '"<|im_start|>"')):
            with self.assertRaises(ValueError):
                parse_enrichment(text)

    def test_word_budget(self):
        import json
        with self.assertRaises(ValueError):
            parse_enrichment(json.dumps({"tone": "word " * 17, "audience_preference": "a", "recommendation_hook": "b"}))


if __name__ == "__main__":
    unittest.main()
