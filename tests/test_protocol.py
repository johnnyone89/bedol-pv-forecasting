"""Small regression tests for the public data and decoder. No model training."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bedol_repro import (BEDOL, TARGET, HORIZON, LOOKBACK, build_origins,
                         load_public_data, prepare_frames, moving_block_bootstrap)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        _, frames = load_public_data(ROOT / "data", ROOT / "configs/site_manifest.csv")
        cls.splits = pd.read_csv(ROOT / "configs/chronological_splits.csv")
        cls.proc, cls.meta, _, cls.hist, cls.fut = prepare_frames(frames, cls.splits)

    def test_whole_paths_and_scales(self):
        total = 0
        for site, df in self.proc.items():
            sp = self.splits.set_index("site_id").loc[site]
            i, j = int(sp.train_hours), int(sp.train_hours + sp.val_hours)
            self.assertAlmostEqual(self.meta[site]["capacity"], df[TARGET].iloc[:i].quantile(.995))
            for split, start, end, step in [("train", LOOKBACK, i, 6), ("val", i, j, 12),
                                           ("val", i, j, 6), ("test", j, len(df), 6)]:
                ids = build_origins(self.proc, self.splits, site, split, step)
                self.assertGreater(len(ids), 0)
                self.assertTrue((ids >= start).all() and (ids + HORIZON <= end).all())
                flag = "recommended_for_training_filled" if split == "train" else "recommended_for_evaluation"
                self.assertTrue(df[flag].eq(1).to_numpy()[ids[:, None] + np.arange(HORIZON)].all())
                if split == "test":
                    total += len(ids)
        self.assertEqual(total, 8565)

    def test_teacher_forcing_is_causal(self):
        torch.manual_seed(11)
        model = BEDOL(len(self.hist), len(self.fut), 6).train()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 126731)
        x, ft = torch.randn(4, 168, 22), torch.randn(4, 24, 6)
        sites, y = torch.arange(4), torch.rand(4, 24)
        changed = y.clone()
        changed[:, 6:] += 3
        # Fix dropout masks. Lead 7 may depend on target 6 but never target 7.
        def predict(target):
            torch.manual_seed(99)
            with torch.no_grad():
                return model(x, ft, sites, target, 1., False)[0]
        torch.testing.assert_close(predict(y)[:, :7], predict(changed)[:, :7], rtol=0, atol=0)

    def test_paired_blocks(self):
        a = pd.DataFrame({"site_id": ["A"]*5+["B"]*5, "origin": list(range(5))*2, "loss": [1.]*10})
        b = a.assign(loss=3.)
        self.assertEqual(moving_block_bootstrap(a, b, block=2, reps=20), (-2., -2., -2.))
        with self.assertRaises(ValueError):
            moving_block_bootstrap(a, b.iloc[:-1], block=2, reps=20)


if __name__ == "__main__":
    unittest.main()
