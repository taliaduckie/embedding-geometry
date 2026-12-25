"""Evaluate original steering directions at frozen neutral KL budgets."""
import argparse
import hashlib
import json
import math
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from transformer_lens import HookedTransformer

from neutral_kl_control import (REVISION, LAYER, HOLDOUT_TOL, Readouts,
                                fit, match_magnitude, mean_kl, relative_gap)
from scale_config import EVAL_FRAMES, FRAMES, WORD_SETS

FRACTIONS = (0.25, 0.50, 0.75)
SEED = 20261225
RESAMPLES = 10000


def average(rows, key):
    return float(np.mean([row[key] for row in rows]))


def paired_span(candidate, ridge):
    return (np.asarray(candidate[1]) - np.asarray(candidate[-1])
            - np.asarray(ridge[1]) + np.asarray(ridge[-1]))


def mean_ci(values):
    values = np.asarray(values)
    inds = np.random.default_rng(SEED).integers(len(values), size=(RESAMPLES, len(values)))
    return np.quantile(values[inds].mean(1), [0.025, 0.975]).tolist()


def block_gap_ci(left, right, block_size):
    left = np.asarray(left).reshape(-1, block_size).mean(1)
    right = np.asarray(right).reshape(-1, block_size).mean(1)
    inds = np.random.default_rng(SEED).integers(len(left), size=(RESAMPLES, len(left)))
    a, b = left[inds].mean(1), right[inds].mean(1)
    return np.quantile(abs(a-b)/((a+b)/2), [0.025, 0.975]).tolist()


class TierReadouts(Readouts):
    def evaluate(self, vector, shift, ids=None, ranks=None):
        if ids is None:
            return super().evaluate(vector, shift)
        from neutral_kl_control import log_probs, clean_to_patched_kl
        delta = (vector * shift).to(self.model.cfg.device, self.model.cfg.dtype)
        ranks = torch.as_tensor(ranks)
        membership = torch.nn.functional.one_hot(ranks).double()
        output = []
        for tokens, positions, clean in self.batches:
            patched = log_probs(self.model, tokens, positions, delta)
            tiers = patched[:, ids].exp() @ membership
            mass = tiers.sum(1)
            cond = (tiers * torch.arange(tiers.size(1))).sum(1) / mass
            for kl, m, score, probs in zip(clean_to_patched_kl(clean, patched), mass, cond, tiers):
                output.append(dict(kl=float(kl), mass=float(m), tier=float(score),
                                   unconditional_tier=probs.tolist()))
        return output


def verify_manifest(data):
    cal, ver = data["calibration"], data["verification"]
    for split in (cal, ver):
        if len(split) != 8 or any(len(book["prompts"]) != 8 for book in split):
            raise ValueError("need eight books each containing eight prompts per split")
    if len({book["gutenberg_id"] for book in cal + ver}) != 16:
        raise ValueError("calibration and verification must not reuse books")
    if [b["author_block"] for b in cal] != [b["author_block"] for b in ver]:
        raise ValueError("calibration and verification must share matched author blocks")
    groups = [[p for b in split for p in b["prompts"]] for split in (cal, ver)]
    all_prompts = *groups, data["fresh_task"], EVAL_FRAMES, FRAMES
    flat = [p for group in all_prompts for p in group]
    if len(set(flat)) != len(flat) or len(data["fresh_task"]) != 20:
        raise ValueError("need 20 fresh task prompts and globally unique prompts")
    return groups


def summarize(result):
    directions = ("probe", "mean-diff")
    for budget in result["budgets"].values():
        signs = budget["signs"]
        if any("error" in row for row in signs.values()):
            budget["pass"] = False
            continue
        for split in ("fresh_task", "original_task"):
            difference = paired_span(*[
                {sign: [r["tier"] for r in signs[str(sign)]["directions"][name][split]]
                 for sign in (-1, 1)}
                for name in reversed(directions)])
            budget[split] = dict(paired_span_gain=float(difference.mean()),
                                 paired_span_ci=mean_ci(difference))
        plus = signs["1"]["directions"]["mean-diff"]["fresh_task"]
        baseline = result["baseline"]["fresh_task"]
        budget["positive_mass_gain"] = average(plus, "mass") - average(baseline, "mass")
        budget["positive_top_tier_gain"] = float(
            np.mean([r["unconditional_tier"][-1] - b["unconditional_tier"][-1]
                     for r, b in zip(plus, baseline)]))
        budget["pass"] = (all(s["verification_gap"] <= HOLDOUT_TOL for s in signs.values())
                          and budget["fresh_task"]["paired_span_ci"][0] > 0
                          and budget["positive_mass_gain"] >= 0
                          and budget["positive_top_tier_gain"] > 0)
    result["primary_pass"] = result["budgets"]["0.5"]["pass"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if min(args.batch_size, args.threads) < 1:
        p.error("batch size and thread count must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    root = Path(__file__).resolve().parents[1]
    raw = (root/"data/disruption_tradeoff_prompts.json").read_bytes()
    manifest = json.loads(raw)
    cal_prompts, ver_prompts = verify_manifest(manifest)
    base = WORD_SETS["intensifier"]
    words = sum(map(list, base), [])
    ranks = np.array([rank for rank, tier in enumerate(base) for _ in tier])
    result = dict(model="gpt2-small", revision=REVISION, layer=LAYER,
                  commit=subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip(),
                  source_dirty=bool(subprocess.check_output(["git","-C",root,"status","--porcelain"],text=True).strip()),
                  prompt_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                  versions={pkg: version(pkg) for pkg in ("torch","transformer-lens","numpy","scikit-learn")},
                  platform=platform.platform(), bootstrap_seed=SEED, bootstrap_resamples=RESAMPLES,
                  budget_definition="fraction of common calibration KL range per sign",
                  threads=args.threads, batch_size=args.batch_size, holdout_gap_limit=HOLDOUT_TOL,
                  words=words, ranks=ranks.tolist(), budgets={str(f): {"signs":{}} for f in FRACTIONS})
    with torch.inference_mode():
        model = HookedTransformer.from_pretrained_no_processing("gpt2-small", revision=REVISION, device="cpu")
        model.eval()
        vectors, bound, ids = fit(model, words, ranks)
        if not math.isfinite(bound) or bound <= 0:
            raise ValueError("invalid shared bound")
        print(f"Fitted layer {LAYER}; shared bound {bound:.5f}", flush=True)
        result["bound"] = bound
        result["direction_cosine"] = float(vectors["probe"] @ vectors["mean-diff"])
        cal, ver = [Readouts(model, frames, args.batch_size) for frames in (cal_prompts, ver_prompts)]
        task = {name: TierReadouts(model, frames, args.batch_size) for name, frames in
                (("fresh_task", manifest["fresh_task"]), ("original_task", EVAL_FRAMES))}
        result["baseline"] = {name: obj.evaluate(vectors["probe"], 0, ids, ranks) for name,obj in task.items()}
        for sign in (-1, 1):
            lookups = {name: {} for name in vectors}
            def kl_at(name, x):
                if x not in lookups[name]:
                    lookups[name][x] = mean_kl(cal.evaluate(vectors[name], sign*x))
                return lookups[name][x]
            anchor = {name: kl_at(name,bound) for name in vectors}
            for fraction in FRACTIONS:
                target = min(anchor.values())*fraction
                data = {"target_kl": target, "anchor_kl": anchor, "directions": {}}
                result["budgets"][str(fraction)]["signs"][str(sign)] = data
                try:
                    shifts = {name: match_magnitude(lambda x: kl_at(name,x), bound, target)
                              for name in vectors}
                except ValueError as err:
                    data["error"] = str(err)
                    print(f"Sign {sign:+d}; fraction {fraction}: {err}", flush=True)
                    continue
                for name, (magnitude, achieved) in shifts.items():
                    vector = vectors[name]
                    shift = sign*magnitude
                    data["directions"][name] = dict(shift=shift, calibration_kl=achieved,
                                                     verification=ver.evaluate(vector,shift),
                                                     **{label: obj.evaluate(vector,shift,ids,ranks)
                                                        for label,obj in task.items()})
                lhs, rhs = [[row["kl"] for row in data["directions"][name]["verification"]]
                            for name in ("probe","mean-diff")]
                data["verification_gap"] = relative_gap(np.mean(lhs),np.mean(rhs))
                data["verification_gap_book_bootstrap_ci"] = block_gap_ci(lhs,rhs,8)
                print(f"Sign {sign:+d}; fraction {fraction}: held-out KL gap {data['verification_gap']:.1%}",flush=True)
    summarize(result)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(f"Primary pass: {result['primary_pass']}",flush=True)


if __name__ == "__main__":
    main()
