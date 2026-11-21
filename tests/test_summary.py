"""Exercise a complete saved-run summary without loading a model."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from summarize_steering import summarize


class SavedSummaryTest(unittest.TestCase):
    def test_complete_comparison(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            meta = dict(status="complete", model="synthetic", word_set="fixture",
                        eval_frames=["a", "b"], random_draws=2)
            (run / "metadata.json").write_text(json.dumps(meta))
            (run / "summary.json").write_text(json.dumps([
                dict(layer=3, direction="probe", draw=draw, mean_delta=delta)
                for draw, delta in [(-1, 2.0), (0, 0.5), (1, -0.5)]
            ]))
            coeff = np.linspace(-3, 3, 61)
            for draw, scale in [(-1, 1), (0, .25), (1, -.25)]:
                tiers = np.full((2, 61, 3), .2)
                tiers[:, 30, 1] = .5
                np.savez_compressed(
                    run / f"layer3_probe_{draw}.npz", e_tier=np.tile(scale * coeff, (2, 1)),
                    tier_probability=tiers, mass=tiers.sum(axis=-1),
                )
            report = summarize(run)
            self.assertEqual(report["contexts"], 2)
            self.assertEqual(len(report["comparisons"]), 1)
            result = report["comparisons"][0]
            self.assertEqual(result["contexts_above_random_95"], 2)
            self.assertEqual(result["random_absolute_deltas_at_least_learned"], 0)
            self.assertEqual(result["intermediate_tiers_with_interior_peak"], 2)
            self.assertEqual(result["intermediate_tier_context_pairs"], 2)
