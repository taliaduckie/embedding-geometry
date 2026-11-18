"""Steering-only evaluation with equal-norm random controls. No work on import."""
import argparse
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
                            mass=mass.numpy(), entropy=(-(p * logp).sum(-1)).numpy(),
                            kl=(clean.exp() * (clean - logp)).sum(-1).numpy()))
    return {key: np.stack([r[key] for r in records]) for key in records[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='gpt2-small')
    parser.add_argument('--word-set', choices=['intensifier', 'intensifier_7tier'], default='intensifier')
    parser.add_argument('--random-draws', type=int, default=30)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--layers', type=int, nargs='+')
    args = parser.parse_args()
    if args.random_draws < 1 or args.batch_size < 1:
        parser.error('random draws and batch size must be positive')
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    with torch.inference_mode():
        model = HookedTransformer.from_pretrained_no_processing(args.model, device=device)
        model.eval()
        tiers = WORD_SETS[args.word_set]
        words = [w for tier in tiers for w in tier]
        assert all(model.to_tokens(' ' + w, prepend_bos=False).shape[1] == 1 for w in words)
        ranks = np.array([i for i, tier in enumerate(tiers) for w in tier])
        layers = args.layers or sorted({model.cfg.n_layers // 4, model.cfg.n_layers // 2,
                                        3 * model.cfg.n_layers // 4, model.cfg.n_layers})
        assert all(1 <= layer <= model.cfg.n_layers for layer in layers)
        lambdas = np.linspace(-3, 3, 61)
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
                for draw in range(-1, args.random_draws):
                    v = vector if draw == -1 else random_direction(model.cfg.d_model, args.seed + 1000 + layer * 10000 + draw)
                    result = evaluate(model, EVAL_FRAMES, layer, v, shifts, words, ranks, args.batch_size)
                    print(layer, name, draw, 'delta', float((result['e_tier'][:, 40] - result['e_tier'][:, 20]).mean()), flush=True)


if __name__ == '__main__':
    main()
