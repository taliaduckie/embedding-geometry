"""Steering-only evaluation with equal-norm random controls. No work on import."""
import argparse
import json
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from transformer_lens import HookedTransformer
from scale_config import WORD_SETS, FRAMES, EVAL_FRAMES


def hook_name(layer):
    return f"blocks.{layer - 1}.hook_resid_post"


def random_direction(dim, seed):
    v = torch.randn(dim, generator=torch.Generator().manual_seed(seed))
    return v / v.norm()


def directions(acts, ranks):
    dim = acts.shape[-1]
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 20)))
    pipe.fit(acts.reshape(-1, dim).numpy(), np.tile(ranks, acts.shape[0]))
    w = torch.tensor(pipe[-1].coef_ / pipe[0].scale_, dtype=torch.float32)
    means = acts.mean(0)
    diff = means[ranks == ranks.max()].mean(0) - means[ranks == ranks.min()].mean(0)
    return {"probe": w / w.norm(), "mean-diff": diff / diff.norm()}


def patch_logp(model, tokens, layer, vector, shifts, batch_size):
    outputs = []
    for start in range(0, len(shifts), batch_size):
        batch = shifts[start:start + batch_size]
        delta = (torch.as_tensor(batch, dtype=torch.float32)[:, None] * vector).to(
            device=model.cfg.device, dtype=model.cfg.dtype)
        def add(resid, hook):
            resid[:, -1] += delta
            return resid
        logits = model.run_with_hooks(tokens.repeat(len(batch), 1),
                                      fwd_hooks=[(hook_name(layer), add)])
        outputs.append(logits[:, -1].float().cpu().double().log_softmax(-1))
    return torch.cat(outputs)


def evaluate(model, frames, layer, vector, shifts, words, ranks, batch_size):
    ids = torch.tensor([model.to_single_token(' ' + w) for w in words])
    records = []
    for frame in frames:
        tokens = model.to_tokens(frame)
        clean = model(tokens)[0, -1].float().cpu().double().log_softmax(-1)
        logp = patch_logp(model, tokens, layer, vector, shifts, batch_size)
        zero = np.flatnonzero(shifts == 0)
        assert len(zero) == 1
        assert (logp[zero[0]] - clean).abs().max() < 1e-3
        p = logp.exp()
        word_p = p[:, ids]
        mass = word_p.sum(-1)
        records.append(dict(e_tier=((word_p * torch.tensor(ranks)).sum(-1) / mass).numpy(),
                            word_probability=word_p.numpy(),
                            tier_probability=np.stack([word_p[:, ranks == t].sum(-1).numpy() for t in np.unique(ranks)], axis=-1),
                            mass=mass.numpy(), entropy=(-(p * logp).sum(-1)).numpy(),
                            kl=(clean.exp() * (clean - logp)).sum(-1).numpy()))
    return {key: np.stack([r[key] for r in records]) for key in records[0]}


def plot_results(run_dir, layer, name, lambdas, runs, tiers):
    learned, random = runs[0], runs[1:]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key in zip(axes[:2], ['e_tier', 'mass']):
        curves = np.stack([r[key].mean(0) for r in random])
        lo, hi = np.quantile(curves, [.05, .95], axis=0)
        ax.fill_between(lambdas, lo, hi, color='gray', alpha=.3, label='random 5–95% (directions)')
        ax.plot(lambdas, learned[key].mean(0), label=name)
        ax.set_title(key)
        ax.legend(fontsize=7)
    conditional = learned['tier_probability'] / learned['mass'][..., None]
    for t, tier in enumerate(tiers):
        axes[2].plot(lambdas, conditional[..., t].mean(0), label=f'tier {t}: {tier[0]}')
    axes[2].set_title('Tier probability conditional on scale words')
    axes[2].legend(fontsize=6)
    for ax in axes:
        ax.set_xlabel('lambda (training span units)')
        ax.axvline(-1, color='gray', linestyle=':')
        ax.axvline(1, color='gray', linestyle=':')
    fig.suptitle(f'Layer {layer}: {name}; {len(EVAL_FRAMES)} held-out contexts')
    fig.tight_layout()
    fig.savefig(run_dir / f'layer{layer}_{name}.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='gpt2-small')
    parser.add_argument('--word-set', choices=['intensifier', 'intensifier_7tier'], default='intensifier')
    parser.add_argument('--random-draws', type=int, default=30)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--layers', type=int, nargs='+')
    parser.add_argument('--output', type=Path, default=Path('results/steering'))
    args = parser.parse_args()
    if args.random_draws < 1 or args.batch_size < 1:
        parser.error('random draws and batch size must be positive')
    run_dir = args.output / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + '-' + args.word_set)
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = {**vars(args), 'output': str(args.output), 'train_frames': FRAMES,
                'eval_frames': EVAL_FRAMES, 'tiers': WORD_SETS[args.word_set],
                'versions': {p: version(p) for p in ['torch', 'transformer-lens', 'numpy', 'scipy', 'scikit-learn', 'matplotlib']},
                'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'git_status': subprocess.check_output(['git', 'status', '--short'], text=True),
                'status': 'running'}
    (run_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print('Run folder:', run_dir, flush=True)
    source_dir = run_dir / "source"
    source_dir.mkdir()
    for filename in ["steering_probe.py", "scale_config.py"]:
        (source_dir / filename).write_text(Path(__file__).with_name(filename).read_text())
    summaries = []
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    with torch.inference_mode():
        model = HookedTransformer.from_pretrained_no_processing(args.model, device=device)
        model.eval()
        metadata.update(device=device, model_config=model.cfg.to_dict())
        (run_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, default=str))
        tiers = WORD_SETS[args.word_set]
        words = [w for tier in tiers for w in tier]
        assert all(model.to_tokens(' ' + w, prepend_bos=False).shape[1] == 1 for w in words)
        ranks = np.array([i for i, tier in enumerate(tiers) for w in tier])
        layers = args.layers or sorted({model.cfg.n_layers // 4, model.cfg.n_layers // 2,
                                        3 * model.cfg.n_layers // 4, model.cfg.n_layers})
        assert all(1 <= layer <= model.cfg.n_layers for layer in layers)
        lambdas = np.linspace(-3, 3, 61)
        metadata.update(layers=layers, lambdas=lambdas.tolist(), words=words, ranks=ranks.tolist())
        (run_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, default=str))
        for layer in layers:
            collected = []
            for frame in FRAMES:
                tokens = model.to_tokens(frame).repeat(len(words), 1)
                ids = torch.tensor([model.to_single_token(' ' + w) for w in words], device=device)
                tokens = torch.cat([tokens, ids[:, None]], dim=1)
                _, cache = model.run_with_cache(tokens, names_filter=[hook_name(layer)])
                collected.append(cache[hook_name(layer)][:, -1].float().cpu())
            acts = torch.stack(collected)
            means = acts.mean(0)
            for name, vector in directions(acts, ranks).items():
                span = float((means[ranks == ranks.max()].mean(0) -
                              means[ranks == ranks.min()].mean(0)) @ vector)
                assert span > 0
                # Random controls receive precisely the learned direction's shifts.
                shifts = lambdas * span
                runs = []
                for draw in range(-1, args.random_draws):
                    v = vector if draw == -1 else random_direction(model.cfg.d_model, args.seed + 1000 + layer * 10000 + draw)
                    result = evaluate(model, EVAL_FRAMES, layer, v, shifts, words, ranks, args.batch_size)
                    np.savez_compressed(run_dir / f'layer{layer}_{name}_{draw}.npz',
                                        **result, vector=v.numpy(), shifts=shifts, lambdas=lambdas)
                    runs.append(result)
                    e = result['e_tier']
                    delta = e[:, 40] - e[:, 20]
                    # Signed increasing monotonicity, evaluated within the +/-1 span.
                    diffs = np.diff(e[:, 20:41], axis=1)
                    tolerance = .02 * np.ptp(e[:, 20:41], axis=1)[:, None]
                    row = dict(layer=layer, direction=name, draw=draw, span=span,
                               mean_delta=float(delta.mean()), positive_contexts=int((delta > 0).sum()),
                               increasing_contexts=int((diffs >= -tolerance).all(axis=1).sum()),
                               mass_minus1=float(result['mass'][:, 20].mean()),
                               mass_zero=float(result['mass'][:, 30].mean()),
                               mass_plus1=float(result['mass'][:, 40].mean()))
                    summaries.append(row)
                    (run_dir / 'summary.json').write_text(json.dumps(summaries, indent=2))
                    print(layer, name, draw, 'delta', row['mean_delta'], flush=True)
                plot_results(run_dir, layer, name, lambdas, runs, tiers)
    metadata['status'] = 'complete'
    (run_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, default=str))


if __name__ == '__main__':
    main()
