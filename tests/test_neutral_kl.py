import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from neutral_kl_control import clean_to_patched_kl, match_magnitude, relative_gap


class NeutralKLTest(unittest.TestCase):
    def test_matches_nonlinear_signal_inside_bound(self):
        x, measured = match_magnitude(lambda v: v**2, 6, 5)
        self.assertLess(abs(x / 5**0.5 - 1), 0.005)
        self.assertLess(abs(measured / 5 - 1), 0.01)

    def test_refuses_extrapolation_and_zero_target(self):
        for target in (0, 5):
            with self.subTest(target=target), self.assertRaises(ValueError):
                match_magnitude(lambda v: v**2, 2, target)

    def test_kl_uses_clean_weights(self):
        clean = torch.tensor([0.9, 0.1], dtype=torch.double).log()
        changed = torch.tensor([0.5, 0.5], dtype=torch.double).log()
        self.assertAlmostEqual(float(clean_to_patched_kl(clean, changed)), 0.368064207, places=8)
        self.assertEqual(float(clean_to_patched_kl(clean, clean)), 0.0)

    def test_relative_gap_is_symmetric(self):
        self.assertEqual(relative_gap(1.0, 2.0), relative_gap(2.0, 1.0))
