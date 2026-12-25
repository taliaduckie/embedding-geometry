# Document-blocked disruption trade-off (2026-12-25)

**The primary design did not establish steering at matched disruption.**
The 50% budget had verification KL gaps of 27.3%
at the negative sign and 4.4% at the positive sign,
against the frozen requirement of at most 15% at both signs. Calibration used
different source documents and achieved all targets within 1%;
no verification or task outputs were used to tune shifts. The continuation
study was not started because the midpoint gate failed.

The benchmark reassesses the [earlier failed neutral KL comparison](STEERING_NEUTRAL_KL_2026-12-02.md)
on 64 verification prefixes from eight works (distinct from the eight
calibration works), and on 20 new constructed adjective prompts. The
[pre-run plan](DISRUPTION_TRADEOFF_PLAN.md) fixed the model, layer, source split,
budgets, primary midpoint and decision rule. The frozen source revision was
`e42f2382bff8` and the fitted displacement bound was 24.304.

## Full-distribution next-token KL

Ridge / mean-difference values shown in nats. Square brackets are descriptive
paired bootstrap intervals resampling books, not tests of equivalence.

| Budget | Sign | Calibration target | Verification KL, ridge / mean-diff | Relative verification gap | Fresh task KL, ridge / mean-diff |
|---|---|---:|---:|---:|---:|
| 25% | − | 0.00522 | 0.00631 / 0.00486 | 26.0% [1.7%, 57.2%] | 0.00458 / 0.01093 |
| 25% | + | 0.00518 | 0.00538 / 0.00502 | 7.0% [0.4%, 27.6%] | 0.00395 / 0.01153 |
| 50% | − | 0.01044 | 0.01287 / 0.00978 | 27.3% [1.9%, 60.0%] | 0.00958 / 0.02178 |
| 50% | + | 0.01036 | 0.01058 / 0.01012 | 4.4% [0.3%, 24.2%] | 0.00795 / 0.02320 |
| 75% | − | 0.01566 | 0.01946 / 0.01450 | 29.2% [2.7%, 62.7%] | 0.01492 / 0.03203 |
| 75% | + | 0.01555 | 0.01571 / 0.01533 | 2.4% [0.2%, 22.4%] | 0.01208 / 0.03501 |

## Conditional intensity

Tier span is the signed difference between positive and negative steering
endpoints, averaged over task frames. The paired gain subtracts the ridge
span from the mean-difference span prompt by prompt. Bootstrap intervals
quantify stability over this prompt set, not a population of natural text.

| Budget | Fresh spans, ridge / mean-diff | Fresh paired gain [95% interval] | Original spans, ridge / mean-diff | Original paired gain [95% interval] |
|---|---:|---:|---:|---:|
| 25% | +0.128 / +0.478 | +0.350 [+0.278, +0.420] | +0.121 / +0.408 | +0.287 [+0.244, +0.328] |
| 50% | +0.183 / +0.673 | +0.490 [+0.389, +0.586] | +0.174 / +0.574 | +0.400 [+0.341, +0.458] |
| 75% | +0.227 / +0.817 | +0.590 [+0.470, +0.706] | +0.217 / +0.698 | +0.481 [+0.410, +0.550] |

## Unconditional vocabulary mass on fresh task frames at the midpoint

| Direction | Total scale mass (− / clean / +) | Top-tier mass (− / clean / +) |
|---|---:|---:|
| probe | 5.576% / 6.188% / 6.611% | 1.010% / 1.185% / 1.367% |
| mean-diff | 5.277% / 6.188% / 7.287% | 0.681% / 1.185% / 1.930% |

![Observed verification KL vs. next-token steering](disruption_tradeoff_2026-12-25.png)

These results are comparisons at *calibration-assigned* KL budgets, not at
demonstrably matched KL on unseen prose or on evaluation frames. The original
equal-displacement result is unaffected: mean difference steers more per unit
of activation shift on the benchmark. This study narrows the claim, rather
than establishing fluency, semantic equidistance, or cross-model generality.
The older task frames and the two non-primary budgets are descriptive checks,
not alternatives for declaring the primary pass.

[Pinned per-prefix results and run metadata](disruption_tradeoff_2026-12-25.json)
· [Prompt manifest](../data/disruption_tradeoff_prompts.json).

Reproduce from the branch root (cached pinned model works offline):

```sh
python -m unittest discover -s tests -v
python src/disruption_tradeoff.py --threads 6 --batch-size 16 --output results/disruption_tradeoff.json
python src/plot_disruption_tradeoff.py results/disruption_tradeoff.json results/disruption_tradeoff.png
```

Create `results/` before running if it does not already exist.

A sign/domain asymmetry is visible at all three budgets: under these
calibrated shifts, mean difference had lower KL on verification prose but
higher KL on fresh adjective frames than ridge. At midpoint, its fresh-task
KL was 2.27 times ridge on the negative sign and 2.92 times on the positive
sign. Positive neutral KL passed the diagnostic point-estimate threshold at
every budget; negative KL did not. The book-bootstrap intervals cross 15%
on both signs, so this is a benchmark-specific pattern, not population-level
evidence that one sign matches and the other never can.
