import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import torch
from rolerec.content_features import catalog_texts, movie_text, encode_texts
from rolerec.data import Movie, Rating


class Tokenizer:
    all_special_tokens = ['[CLS]', '[SEP]', '[PAD]']
    def __call__(self, texts, *, padding, truncation, add_special_tokens, return_tensors=None):
        assert truncation is False and add_special_tokens is True
        rows = [[1] + [3] * len(t.split()) + [2] for t in texts]
        if return_tensors:
            width = max(map(len, rows))
            return {'input_ids': torch.tensor([r + [0] * (width - len(r)) for r in rows]),
                    'attention_mask': torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])}
        return {'input_ids': rows}


class Encoder(torch.nn.Module):
    def __init__(self, value=(3.0, 4.0)):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.tensor(value))
        self.calls = 0
    def forward(self, input_ids, attention_mask):
        self.calls += 1
        assert not self.training and not torch.is_grad_enabled()
        return SimpleNamespace(last_hidden_state=self.parameter.expand(*input_ids.shape, 2))


class ContentFeatureTests(unittest.TestCase):
    def test_text_template_and_catalog_order(self):
        movie = Movie(2, ' An Original Film ', ('Drama', 'Comedy'))
        self.assertEqual(movie_text(movie), 'Title: An Original Film. Genres: Comedy, Drama.')
        rows = catalog_texts({2: movie, 1: Movie(1, 'One', ('Action',))})
        self.assertEqual([r[0] for r in rows], [1, 2])

    def test_metadata_not_rating_input(self):
        for invalid in (Rating('a', 1, 1, 5, 0), {}, 'movie'):
            with self.assertRaises(ValueError): movie_text(invalid)

    def test_bad_catalog_id_and_empty_rejected(self):
        for invalid in ({}, {True: Movie(1, 'a', ('x',))}, {2: Movie(1, 'a', ('x',))}):
            with self.assertRaises(ValueError): catalog_texts(invalid)

    def test_control_and_oversized_text_rejected(self):
        for title in ('bad\nline', 'x' * 4097):
            with self.assertRaises(ValueError): movie_text(Movie(1, title, ('x',)))

    def test_cls_normalization_and_freeze(self):
        model = Encoder()
        before = model.parameter.detach().clone()
        vectors, lengths = encode_texts(Tokenizer(), model, ['hello', 'hello world'], batch_size=1)
        self.assertEqual(lengths, [3, 4])
        self.assertEqual(model.calls, 2)
        self.assertFalse(model.parameter.requires_grad)
        self.assertTrue(torch.equal(before, model.parameter))
        for vector in vectors:
            self.assertAlmostEqual(vector[0], 0.6, places=6)
            self.assertAlmostEqual(vector[1], 0.8, places=6)
            self.assertAlmostEqual(math.sqrt(sum(x*x for x in vector)), 1, places=6)

    def test_overlength_rejects_before_any_forward(self):
        model = Encoder()
        with self.assertRaises(ValueError):
            encode_texts(Tokenizer(), model, ['ok', 'one two three four'], max_length=4, batch_size=1)
        self.assertEqual(model.calls, 0)

    def test_reserved_literal_rejected(self):
        model = Encoder()
        with self.assertRaises(ValueError): encode_texts(Tokenizer(), model, ['a [CLS] b'])
        self.assertEqual(model.calls, 0)

    def test_nan_and_zero_embedding_rejected(self):
        for value in ((float('nan'), 1.0), (0.0, 0.0)):
            with self.assertRaises(ValueError): encode_texts(Tokenizer(), Encoder(value), ['ok'])

    def test_invalid_batch_and_input_types(self):
        for batch in (True, 0, 257):
            with self.assertRaises(ValueError): encode_texts(Tokenizer(), Encoder(), ['ok'], batch_size=batch)
        for texts in ([], [''], [1], 'hello'):
            with self.assertRaises(ValueError): encode_texts(Tokenizer(), Encoder(), texts)


if __name__ == '__main__': unittest.main()
