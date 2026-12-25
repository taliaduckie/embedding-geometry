"""Plot the frozen run's observed verification KL against adjective readouts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = json.loads(args.input.read_text())
    baseline = result["baseline"]["fresh_task"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharex="col", sharey="row",
                             layout="constrained")
    for j, sign in enumerate((-1, 1)):
        for name, color in (("probe", "#35569e"), ("mean-diff", "#b64e2d")):
            points = []
            for fraction, budget in result["budgets"].items():
                arm = budget["signs"][str(sign)].get("directions", {}).get(name)
                if arm is None:
                    continue
                x = np.mean([r["kl"] for r in arm["verification"]])
                delta = np.mean([r["tier"]-b["tier"] for r,b in zip(arm["fresh_task"],baseline)])
                mass = 100*np.mean([r["mass"] for r in arm["fresh_task"]])
                points.append((x, delta, mass, fraction == "0.5"))
            if not points:
                continue
            xs, deltas, masses, primary = zip(*points)
            for ax, ys in zip(axes[:, j], (deltas, masses)):
                ax.plot(xs, ys, marker="o", label=name, color=color, lw=1.8)
                for x, y, bold in zip(xs, ys, primary):
                    if bold:
                        ax.scatter(x,y,s=105,facecolors="none",edgecolors=color,lw=1.4)
                ax.grid(alpha=.18)
        axes[0,j].set_title("Negative steering" if sign < 0 else "Positive steering")
        axes[0,j].axhline(0, color="#777777", lw=1, linestyle=":")
        axes[1,j].axhline(100*np.mean([b["mass"] for b in baseline]), color="#777777",
                          lw=1, linestyle=":")
        axes[1,j].set_xlabel("Mean verification KL (nats)")
    axes[0,0].set_ylabel("Conditional tier change vs. baseline")
    axes[1,0].set_ylabel("Total adjective-scale probability (%)")
    axes[0,0].legend(frameon=False)
    fig.suptitle("Intensity steering vs. next-token disruption\nGPT-2 small, layer 9 · rings mark the frozen midpoint budget")
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
