from pathlib import Path
import sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rolerec.data import Rating
from rolerec.two_tower import TrainConfig,Trainer
from rolerec.adapter import AdapterTrainer


class AdapterTests(unittest.TestCase):
    def test_singleton_is_excluded_from_loss_denominator(self):
        config=TrainConfig(dim=2,hidden_dim=4,batch_size=2,epochs=1)
        teacher=Trainer([Rating(str(i),i,i,5,i) for i in range(1,4)],4,config)
        model=AdapterTrainer(teacher,{1:[1.,0.],2:[0.,1.],3:[-1.,0.]},{},config)
        stats=model.train_epoch()
        self.assertEqual(stats['trained_item_count'],2)
        self.assertEqual(stats['skipped_item_count'],1)
        self.assertEqual(stats['skipped_singleton_batches'],1)

    def test_real_infoNCE_update_frozen_teacher_and_roundtrip(self):
        config=TrainConfig(dim=2,hidden_dim=4,batch_size=2,epochs=1)
        teacher=Trainer([Rating('a',1,1,5,1),Rating('b',2,2,5,2)],4,config)
        teacher.train_epoch();before=teacher.parameter_hash()
        features={1:[1.,0.],2:[0.,1.],3:[-1.,0.]}
        model=AdapterTrainer(teacher,features,{},config)
        initial=model.parameter_hash();stats=model.train_epoch()
        self.assertEqual(stats['paired_train_items'],2)
        self.assertEqual(stats['updates'],1)
        self.assertNotEqual(initial,model.parameter_hash())
        self.assertEqual(before,teacher.parameter_hash())
        self.assertEqual(model.score(999,[1,3]),[1.,0.])
        self.assertEqual(len(model.score(1,[3])),1)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.json';model.save(path)
            restored=AdapterTrainer(teacher,features,{},config).restore(path)
            self.assertEqual(model.score(1,[1,2,3]),restored.score(1,[1,2,3]))
            with self.assertRaises(RuntimeError):restored.train_epoch()
            with self.assertRaises(ValueError):AdapterTrainer(teacher,{1:[0.,1.],2:[1.,0.],3:[-1.,0.]},{},config).restore(path)
