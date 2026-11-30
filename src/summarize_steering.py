"""Rebuild a compact, auditable report from a steering run's saved measurements."""
import argparse
import json
from pathlib import Path
import numpy as np


def summarize(run):
    meta = json.loads((run / 'metadata.json').read_text())
    rows = json.loads((run / 'summary.json').read_text())
    output = {'run': run.name, 'status': meta['status'], 'model': meta['model'],
              'word_set': meta['word_set'], 'contexts': len(meta['eval_frames']), 'comparisons': []}
    lo, hi = (0, len(meta['lambdas']) - 1) if meta.get('equal_displacement') else (20, 40)
    if meta.get('equal_displacement'):
        output['equal_displacement'] = {}
        for f in sorted(run.glob('layer*_paired.npz')):
            with np.load(f) as a:
                output['equal_displacement'][f.stem.removesuffix('_paired')] = {
                    'shifts': a['shifts'].tolist(),
                    **{key: a[key].mean(axis=0).tolist() for key in a.files if key != 'shifts'}
                }
    for learned in (r for r in rows if r['draw'] == -1):
        controls = [r for r in rows if r['layer'] == learned['layer'] and
                    r['direction'] == learned['direction'] and r['draw'] >= 0]
        if len(controls) != meta['random_draws']:
            continue
        a = np.load(run / f"layer{learned['layer']}_{learned['direction']}_-1.npz")
        deltas = a['e_tier'][:, hi] - a['e_tier'][:, lo]
        null = np.array([r['mean_delta'] for r in controls])
        # Descriptive random-direction rank; contexts are paired and not independent draws.
        null_per_context = np.stack([
            np.load(run / f"layer{learned['layer']}_{learned['direction']}_{r['draw']}.npz")['e_tier']
            for r in controls])
        null_context_delta = null_per_context[:, :, hi] - null_per_context[:, :, lo]
        conditional = a['tier_probability'] / a['mass'][..., None]
        peaks = np.argmax(conditional[:, lo:hi + 1], axis=1)
        intermediate = peaks[:, 1:-1]
        output['comparisons'].append({**learned,
            'random_draws': len(controls), 'random_delta_5_95': np.quantile(null, [.05, .95]).tolist(),
            'random_absolute_delta_95': float(np.quantile(np.abs(null), .95)),
            'random_deltas_at_least_learned': int((null >= learned['mean_delta']).sum()),
            'random_absolute_deltas_at_least_learned': int((np.abs(null) >= abs(learned['mean_delta'])).sum()),
            'contexts_above_random_95': int((deltas > np.quantile(null_context_delta, .95, axis=0)).sum()),
            'intermediate_tiers_with_interior_peak': int(((intermediate > 0) & (intermediate < hi - lo)).sum()),
            'intermediate_tier_context_pairs': int(intermediate.size)})
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    report = summarize(args.run)
    (args.run / 'comparison.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
