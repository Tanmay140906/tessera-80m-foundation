import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from training.dataset import BinaryTokenDataset, SequentialBatchLoader
from training.recovery import IndexedLoader, make_plan, validation_plan


class RecoveryTests(unittest.TestCase):
    def test_plan_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f'{i}.bin' for i in range(2)]
            for i, path in enumerate(paths):
                np.arange(i * 401, (i + 1) * 401, dtype='<u2').tofile(path)
            ds = BinaryTokenDataset(paths, 4)
            try:
                plan = make_plan(ds, 40, 160)
                self.assertEqual(len(np.unique(plan)), 160)
                self.assertEqual(int((plan < 40).sum()), 8)
                np.testing.assert_array_equal(plan, make_plan(ds, 40, 160))
                loader = IndexedLoader(ds, 4, plan)
                x, y = loader.next_batch()
                for row, idx in enumerate(plan[:4]):
                    expected = ds[int(idx)]
                    self.assertTrue(torch.equal(x[row], expected[0]))
                    self.assertTrue(torch.equal(y[row], expected[1]))
                restored = IndexedLoader(ds, 4, plan)
                restored.load_state_dict(loader.state_dict())
                for a, b in zip(loader.next_batch(), restored.next_batch()):
                    self.assertTrue(torch.equal(a, b))
                with self.assertRaises(ValueError):
                    IndexedLoader(ds, 4, plan[::-1]).load_state_dict(loader.state_dict())
                sample = validation_plan(ds, 32)
                self.assertEqual(len(np.unique(sample)), 32)
                np.testing.assert_array_equal(sample, validation_plan(ds, 32))
                val = IndexedLoader(ds, 4, sample)
                first = val.next_batch()
                val.reset()
                for a, b in zip(first, val.next_batch()):
                    self.assertTrue(torch.equal(a, b))
            finally:
                for mapped in ds.maps:
                    mapped._mmap.close()


if __name__ == '__main__':
    unittest.main()
