from pathlib import Path
import sys
import tempfile
import unittest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rolerec.data import Rating
from rolerec.sasrec import SequenceConfig, SequenceModel, SequenceTrainer, load_sequence


def events():
    return [Rating(str(i), user, item, 5, timestamp) for i, (user, item, timestamp) in enumerate(
        [(1,1,1),(1,2,2),(1,3,3),(2,4,1),(2,3,2),(2,2,2),(2,4,4)])]


class SequenceTests(unittest.TestCase):
    def config(self):
        return SequenceConfig(dim=4, length=4, heads=2, blocks=2, dropout=0., batch_size=3, epochs=1)

    def test_prefix_and_same_time_exclusion(self):
        model = SequenceTrainer(events(), config=self.config())
        self.assertEqual(model.history.prefix(2, 2), (4,))
        self.assertEqual(model.counts['excluded_empty_prefix'], 2)
        self.assertEqual(model.counts['training_prefixes'], 5)
        self.assertEqual(model.score(999, [1, 4]), [1., 2.])

    def test_actual_update_save_reload(self):
        model = SequenceTrainer(events(), config=self.config())
        before = model.parameter_hash()
        stats = model.train_epoch()
        self.assertEqual(stats['updates'], 2)
        self.assertNotEqual(before, model.parameter_hash())
        self.assertEqual(model.score(1, [99]), [-1e9])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.json'; model.save(path)
            restored = load_sequence(path, events())
            self.assertEqual(model.score(1, [1,2,3,4]), restored.score(1, [1,2,3,4]))
            with self.assertRaises(RuntimeError): restored.train_epoch()
            with self.assertRaises(ValueError): load_sequence(path, events()[:-1])

    def test_causal_attention_and_padding(self):
        torch.manual_seed(3)
        model = SequenceModel(4, self.config()).eval()
        observed = []
        handle = model.blocks[0].register_forward_hook(lambda module, inputs, out: observed.append(out.detach().clone()))
        with torch.inference_mode():
            model(torch.tensor([[1,2,3,0]])); model(torch.tensor([[1,3,2,0]]))
            self.assertTrue(torch.allclose(observed[0][:,0], observed[1][:,0], atol=1e-6))
            self.assertTrue(torch.allclose(model(torch.tensor([[1,2,0,0]])), model(torch.tensor([[1,2]])), atol=1e-6))
        handle.remove()
        with self.assertRaises(ValueError): model(torch.tensor([[1,0,2,0]]))

    def test_reject_untrainable_and_budget(self):
        with self.assertRaises(ValueError): SequenceTrainer([Rating('a',1,1,5,1)], config=self.config())
        with self.assertRaises(ValueError): SequenceConfig(dim=3, heads=2)
        model = SequenceTrainer(events(), config=self.config()); model.train_epoch()
        with self.assertRaises(RuntimeError): model.train_epoch()
