"""Compare layer-9 steering directions at calibrated neutral next-token KL."""
import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from transformer_lens import HookedTransformer

from scale_config import EVAL_FRAMES, FRAMES, WORD_SETS
from steering_probe import directions, hook_name


REVISION = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
LAYER = 9
HOLDOUT_TOL = 0.15
CALIBRATION_TOL = 0.01


def clean_to_patched_kl(clean, patched):
    """KL(clean || patched), in nats, with normalized log probabilities."""
    return (clean.exp() * (clean - patched)).sum(-1).clamp_min(0)


def match_magnitude(mean_kl, bound, target):
    """Find the first grid bracket and refine it; never extrapolate."""
    grid = np.linspace(0, bound, 9)
    values = [mean_kl(float(x)) for x in grid]
    if not np.isfinite(values).all() or not 0 < target <= values[-1]:
        raise ValueError('positive calibration KL target must be attainable')
    hi = next(i for i, v in enumerate(values) if v >= target)
    if hi == 0:
        raise ValueError('zero displacement already reaches calibration target')
    lo_x, hi_x = grid[hi - 1], grid[hi]
    best = min([(float(lo_x), values[hi - 1]), (float(hi_x), values[hi])],
               key=lambda p: abs(p[1] - target))
    for _ in range(10):
        x = float((lo_x + hi_x) / 2)
        value = mean_kl(x)
        if not np.isfinite(value):
            raise ValueError('nonfinite calibration KL during bisection')
        if abs(value - target) < abs(best[1] - target):
            best = (x, value)
        if abs(best[1] - target) <= target * CALIBRATION_TOL:
            break
        if value >= target:
            hi_x = x
        else:
            lo_x = x
    if abs(best[1] - target) > target * CALIBRATION_TOL:
        raise ValueError('could not match calibration KL within tolerance')
    return best


def relative_gap(a, b):
    return abs(a - b) / ((a + b) / 2)


def prompt_batches(model, prompts, batch_size):
    """Right padding is causally downstream of every scored token."""
    for start in range(0, len(prompts), batch_size):
        rows = [model.to_tokens(p, move_to_device=False)[0]
                for p in prompts[start:start + batch_size]]
        positions = torch.tensor([len(row) - 1 for row in rows], device=model.cfg.device)
        tokens = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0)
        yield tokens.to(model.cfg.device), positions


def log_probs(model, tokens, positions, delta=None):
    rows = torch.arange(len(tokens), device=tokens.device)
    if delta is None:
        logits = model(tokens)
    else:
        def patch(resid, hook):
            resid[rows, positions] += delta
            return resid
        logits = model.run_with_hooks(tokens, fwd_hooks=[(hook_name(LAYER), patch)])
    return logits[rows, positions].cpu().double().log_softmax(-1)


class Readouts:
    def __init__(self, model, prompts, batch_size):
        self.model = model
        self.batches = [(tokens, positions, log_probs(model, tokens, positions))
                        for tokens, positions in prompt_batches(model, prompts, batch_size)]

    def evaluate(self, vector, shift, ids=None, ranks=None):
        delta = (vector * shift).to(self.model.cfg.device, self.model.cfg.dtype)
        ranks = torch.as_tensor(ranks) if ranks is not None else None
        scores = []
        for tokens, positions, clean in self.batches:
            patched = log_probs(self.model, tokens, positions, delta)
            for logp, kl in zip(patched, clean_to_patched_kl(clean, patched)):
                row = {'kl': float(kl)}
                if ids is not None:
                    word_p = logp[ids].exp()
                    mass = word_p.sum()
                    row.update(mass=float(mass), tier=float((word_p * ranks).sum() / mass),
                               highest_tier_probability=float(word_p[ranks == ranks.max()].sum()))
                scores.append(row)
        return scores


def fit(model, words, ranks):
    ids = torch.tensor([model.to_single_token(' ' + w) for w in words])
    rows = []
    for frame in FRAMES:
        tokens = model.to_tokens(frame).repeat(len(ids), 1)
        tokens = torch.cat([tokens, ids.to(tokens.device)[:, None]], dim=1)
        _, cache = model.run_with_cache(tokens, names_filter=[hook_name(LAYER)])
        rows.append(cache[hook_name(LAYER)][:, -1].float().cpu())
    rows = torch.stack(rows)
    vectors = directions(rows, ranks)
    means = rows.mean(0)
    extremes = means[ranks == ranks.max()].mean(0) - means[ranks == ranks.min()].mean(0)
    return vectors, min(float(extremes @ v) for v in vectors.values()), ids


def mean_kl(rows):
    return float(np.mean([r['kl'] for r in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--torch-threads', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.batch_size, args.torch_threads) < 1:
        parser.error('batch size and thread count must be positive')
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(0)
    root = Path(__file__).resolve().parents[1]
    prompts = json.loads((root / 'data/neutral_kl_prompts.json').read_text())
    splits = [prompts['calibration'], prompts['holdout'], FRAMES, EVAL_FRAMES]
    if any(not group for group in splits) or len(set(sum(map(list, splits), []))) != sum(map(len, splits)):
        raise ValueError('expected nonempty, disjoint prompt splits')
    tiers = WORD_SETS['intensifier']
    words = sum(map(list, tiers), [])
    ranks = np.array([i for i, tier in enumerate(tiers) for _ in tier])

    with torch.inference_mode():
        model = HookedTransformer.from_pretrained_no_processing('gpt2-small', revision=REVISION, device='cpu')
        model.eval()
        vectors, bound, ids = fit(model, words, ranks)
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError('expected finite positive displacement bound')
        cal, holdout, task = [Readouts(model, frames, args.batch_size)
                              for frames in (prompts['calibration'], prompts['holdout'], EVAL_FRAMES)]
        result = {'model': 'gpt2-small', 'revision': REVISION, 'layer': LAYER,
                  'commit': subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], text=True).strip(),
                  'versions': {p: version(p) for p in ('torch', 'transformer-lens', 'numpy', 'scikit-learn')},
                  'bound': bound, 'batch_size': args.batch_size, 'torch_threads': args.torch_threads,
                  'calibration_relative_tolerance': CALIBRATION_TOL, 'holdout_relative_gap_tolerance': HOLDOUT_TOL,
                  'task_prompts': EVAL_FRAMES,
                  'task_baseline': task.evaluate(vectors['probe'], 0, ids, ranks), 'signs': {}}
        for sign in (-1, 1):
            anchor = {name: mean_kl(cal.evaluate(v, sign * bound)) for name, v in vectors.items()}
            target = min(anchor.values())
            if target <= 0:
                raise ValueError('calibration anchor has no positive KL')
            match = {}
            for name, v in vectors.items():
                if anchor[name] == target:
                    magnitude, achieved = bound, target
                else:
                    magnitude, achieved = match_magnitude(
                        lambda x: mean_kl(cal.evaluate(v, sign * x)), bound, target)
                shift = sign * magnitude
                match[name] = {'shift': shift, 'calibration_kl': achieved,
                               'holdout': holdout.evaluate(v, shift),
                               'task': task.evaluate(v, shift, ids, ranks)}
            gap = relative_gap(*(mean_kl(r['holdout']) for r in match.values()))
            result['signs'][str(sign)] = {'anchor_kl': anchor, 'target': target, 'match': match,
                                         'holdout_relative_gap': gap, 'holdout_close': gap <= HOLDOUT_TOL}
            print(f'Sign {sign:+d}: target {target:.6f}, holdout relative gap {gap:.1%}', flush=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
