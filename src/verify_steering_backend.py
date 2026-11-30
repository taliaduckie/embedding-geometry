"""Compare saved accelerator measurements with CPU at lambda -1, 0 and +1."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transformer_lens import HookedTransformer
from steering_probe import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--layer', type=int, default=3)
    parser.add_argument('--direction', choices=['probe', 'mean-diff'], default='probe')
    args = parser.parse_args()
    meta = json.loads((args.run / 'metadata.json').read_text())
    saved = np.load(args.run / f'layer{args.layer}_{args.direction}_-1.npz')
    indices = [int(np.argmin(np.abs(saved['lambdas'] - x))) for x in [-1, 0, 1]]
    torch.set_num_threads(4)
    with torch.inference_mode():
        kwargs = {'revision': meta['revision']} if meta.get('revision') is not None else {}
        model = HookedTransformer.from_pretrained_no_processing(meta['model'], device='cpu', **kwargs)
        model.eval()
        result = evaluate(model, meta['eval_frames'], args.layer, torch.tensor(saved['vector']),
                          saved['shifts'][indices], meta['words'], np.array(meta['ranks']), 8)
    errors = {key: float(np.max(np.abs(value - saved[key][:, indices])))
              for key, value in result.items()}
    report = dict(layer=args.layer, direction=args.direction, contexts=len(meta['eval_frames']),
                  lambdas=saved['lambdas'][indices].tolist(), shifts=saved['shifts'][indices].tolist(),
                  max_absolute_errors=errors)
    report['passed'] = all(error < 1e-3 for error in errors.values())
    (args.run / f'cpu_agreement_layer{args.layer}_{args.direction}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit('CPU agreement exceeded tolerance 1e-3')


if __name__ == '__main__':
    main()
