import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import torch
from steering_probe import directions, evaluate, paired_readouts, random_direction, shared_displacements
from scale_config import FRAMES, EVAL_FRAMES

class FakeModel:
    cfg = SimpleNamespace(device='cpu', dtype=torch.float32)
    def to_single_token(self, word):
        return {' low': 0, ' middle': 1, ' high': 2}[word]
    def to_tokens(self, frame):
        return torch.ones((1, 2), dtype=torch.long)
    def __call__(self, tokens):
        return torch.zeros((*tokens.shape, 3))
    def run_with_hooks(self, tokens, fwd_hooks):
        resid = torch.zeros((*tokens.shape, 3))
        return fwd_hooks[0][1](resid, None)

class SteeringTests(unittest.TestCase):
    def test_contexts_disjoint(self):
        self.assertEqual(len(set(EVAL_FRAMES)), 20)
        self.assertFalse(set(FRAMES) & set(EVAL_FRAMES))
    def test_equal_norm_controls(self):
        shifts = torch.tensor([-4., 0., 4.])
        for seed in range(30):
            v = random_direction(24, seed)
            torch.testing.assert_close((shifts[:, None] * v).norm(dim=-1), shifts.abs())
            torch.testing.assert_close(v, random_direction(24, seed))
    def test_shared_grid_uses_smaller_training_span(self):
        shifts = shared_displacements({'probe': 2.0, 'mean-diff': 5.0})
        np.testing.assert_allclose(shifts, np.linspace(-2, 2, 9))
        for vector in (random_direction(16, 0), random_direction(16, 1)):
            torch.testing.assert_close(
                (torch.from_numpy(shifts)[:, None] * vector).norm(dim=-1),
                torch.from_numpy(abs(shifts)))
        with self.assertRaises(ValueError):
            shared_displacements({'probe': 0.0, 'mean-diff': 5.0})

    def test_paired_readouts_use_each_context_baseline(self):
        shifts = np.array([-3., 0., 3.])
        probe = dict(e_tier=np.array([[1., 2., 3.], [5., 6., 7.]]))
        mean_diff = dict(e_tier=np.array([[3., 5., 7.], [3., 3., 4.]]))
        for result in (probe, mean_diff):
            result['mass'] = result['e_tier'] / 10
            result['tier_probability'] = (result['mass'][..., None] *
                                          np.array([.25, .75]))
        paired = paired_readouts(probe, mean_diff, shifts)
        np.testing.assert_allclose(paired['mean_diff_minus_probe_e_tier_change'],
                                   [[-1., 0., 1.], [1., 0., 0.]])
        np.testing.assert_allclose(
            paired['mean_diff_minus_probe_tier_probability_change'].sum(-1),
            paired['mean_diff_minus_probe_mass_change'], atol=1e-14)

    def test_raw_direction_and_readouts(self):
        ranks = np.array([0, 1, 2])
        acts = torch.tensor([[[0., 1., 1.], [1., 2., 1.], [2., 3., 1.]]] * 3)
        for v in directions(acts, ranks).values():
            self.assertAlmostEqual(float(v.norm()), 1., places=5)
        model = FakeModel()
        args = (model, ['a', 'b'], 1, torch.tensor([-1., 0., 1.]), np.array([-1., 0., 1.]), ['low', 'middle', 'high'], ranks)
        a, b = evaluate(*args, 1), evaluate(*args, 3)
        for key in a:
            np.testing.assert_allclose(a[key], b[key])
        np.testing.assert_allclose(a['tier_probability'].sum(-1), a['mass'])
        np.testing.assert_allclose(a['word_probability'].sum(-1), a['mass'])
        np.testing.assert_allclose(a['kl'][:, 1], 0)
        self.assertTrue((np.diff(a['e_tier'], axis=1) > 0).all())


class SummaryTests(unittest.TestCase):
    def test_partial_comparisons_excluded(self):
        import json
        import tempfile
        from summarize_steering import summarize
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            meta = dict(status='running', model='test', word_set='test', eval_frames=['a'], random_draws=30)
            (run / 'metadata.json').write_text(json.dumps(meta))
            (run / 'summary.json').write_text(json.dumps([dict(layer=3, direction='probe', draw=-1)]))
            self.assertEqual(summarize(run)['comparisons'], [])

if __name__ == '__main__':
    unittest.main()
