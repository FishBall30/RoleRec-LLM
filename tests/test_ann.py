from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rolerec.ann import FaissIndex, reciprocal_rank_fusion, empirical_percentile


class AnnTests(unittest.TestCase):
    def test_actual_three_faiss_indices_and_ties(self):
        vectors = {3: [1., 0.], 1: [1., 0.], 2: [0., 1.], 4: [-1., 0.]}
        for kind in ('flat', 'hnsw', 'ivf'):
            with self.subTest(kind=kind):
                index = FaissIndex(vectors, kind=kind, training_ids=[1, 2, 3, 4])
                result = index.search([1., 0.], 4)
                self.assertEqual(result['items'], [1, 3, 2, 4])
                self.assertEqual(result['scores'], [1., 1., 0., -1.])
                with tempfile.TemporaryDirectory() as folder:
                    output = Path(folder) / 'index'
                    metadata = index.save(output)
                    self.assertGreater(metadata['serialized_bytes'], 0)
                    with self.assertRaises(FileExistsError): index.save(output)

    def test_bad_vectors_queries_and_training_ids(self):
        for vectors in ({1: [0., 0.]}, {1: [float('nan'), 0.]}, {True: [1., 0.]}, {1: [True, 0.]}):
            with self.assertRaises(ValueError): FaissIndex(vectors)
        index = FaissIndex({1: [1., 0.]})
        for vector in ([0., 0.], [float('inf'), 0.], [True, 0.]):
            with self.assertRaises(ValueError): index.search(vector, 1)
        with self.assertRaises(ValueError): FaissIndex({1: [1., 0.]}, kind='ivf', training_ids=[2])
        with self.assertRaises(ValueError): index.search([1., 0.], True)

    def test_fusion_independent_hand_calculation(self):
        self.assertEqual(reciprocal_rank_fusion([[3, 1, 2], [2, 1, 3]], 3), [2, 3, 1])
        self.assertEqual(reciprocal_rank_fusion([[3], [1]], 2), [1, 3])
        with self.assertRaises(ValueError): reciprocal_rank_fusion([[1, 1]], 2)
        self.assertEqual(empirical_percentile([3., 1., 2.], .5), 2.)
        self.assertEqual(empirical_percentile([3., 1., 2.], .99), 3.)


if __name__ == '__main__':
    unittest.main()
