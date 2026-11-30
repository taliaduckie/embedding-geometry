# Held-out steering results — 2026-11-17

GPT-2 small retains an intensity-steering effect after matching intervention norms
and evaluating on new contexts. These results support control over the selected
next-token adjective distribution; they do not establish fluent continuation
control, a smooth semantic manifold, or transfer to other models.

## Protocol

- Directions and spans: the 12 original training contexts only.
- Evaluation: 20 frozen new contexts, 61 coefficients from -3 to +3.
- Controls: 30 seeded random unit directions, each receiving the learned
  comparator's exact signed displacement sizes; no selection of the best random sign.
- Main comparisons: layers 3, 6, 9 and 12; probe and endpoint mean difference.
- Sensitivity: seven-tier labels at layer 6, selected from the prior experiment's
  highlighted layer. This is not an independent confirmation dataset.
- All tabulated changes are from lambda -1 to +1, averaged over contexts.
- Increasing contexts allow downward steps up to 2% of that context's response range.
- Random ranges describe variation across directions, not confidence intervals.

## Six-tier primary run

| Layer | Direction | Mean tier change | Random mean change, 5–95% | Increasing contexts | Contexts above random 95% | Scale mass at -1 / 0 / +1 |
|---|---|---:|---|---:|---:|---|
| 3 | probe | 0.243 | -0.100 to 0.129 | 20/20 | 13/20 | 0.038 / 0.048 / 0.049 |
| 3 | mean-diff | 0.652 | -0.289 to 0.442 | 19/20 | 12/20 | 0.034 / 0.048 / 0.074 |
| 6 | probe | 0.392 | -0.248 to 0.214 | 20/20 | 16/20 | 0.042 / 0.048 / 0.040 |
| 6 | mean-diff | 1.472 | -0.520 to 0.516 | 20/20 | 20/20 | 0.033 / 0.048 / 0.046 |
| 9 | probe | 0.367 | -0.214 to 0.275 | 20/20 | 10/20 | 0.038 / 0.048 / 0.056 |
| 9 | mean-diff | 1.781 | -0.531 to 0.663 | 20/20 | 20/20 | 0.029 / 0.048 / 0.077 |
| 12 | probe | 0.276 | -0.179 to 0.260 | 20/20 | 11/20 | 0.054 / 0.048 / 0.042 |
| 12 | mean-diff | 1.146 | -0.444 to 0.659 | 20/20 | 20/20 | 0.028 / 0.048 / 0.084 |

## Seven-tier sensitivity at layer 6

| Direction | Mean tier change | Random mean change, 5–95% | Increasing contexts | Contexts above random 95% |
|---|---:|---|---:|---:|
| probe | 0.362 | -0.248 to 0.221 | 20/20 | 17/20 |
| mean-diff | 1.823 | -0.631 to 0.672 | 20/20 | 20/20 |

Raw changes across the two schemes use different ordinal units. The mean-difference
vector and intervention sizes are identical across schemes because their endpoint
groups are unchanged; its different expected-tier change is a readout change.

## Interpretation and limits

Seven of eight primary learned mean shifts exceed every matched random draw.
The exception is the layer-12 probe: one of 30 random directions shifts more.
The mean-difference direction is stronger than the probe at every tested layer,
although the two use their own training-derived spans and hence different norms.

The learned effects should be assessed against both the random mean-change range
and the per-context comparison. An average effect does not guarantee every context
beats its controls. Per-tier curves show redistribution among several groups,
but do not establish a clean succession of intermediate intensity states.
Scale mass, entropy and KL remain diagnostics rather than fluency measurements.
Final-layer steering also changes logits directly through the final normalization
and unembedding, so that layer alone cannot demonstrate downstream processing.

## What an equal-displacement follow-up would test

Expected tier is conditional on the next token being one of the selected
adjectives. The scale mass is the unconditional probability that such a token
is selected. At layer 9, for example, mean-diff increased conditional expected
tier by 1.781 from −1 to +1; scale mass increased from 0.029 to 0.077 (0.048
without steering). Those are different quantities. This result does not tell us
how often an unrestricted continuation would express the intended intensity.
To inspect how much probability moves to a tier in the full vocabulary, report
the saved per-context `tier_probability` directly, alongside `mass` and
`e_tier`. Do not multiply separately averaged mass and conditional tier
probabilities: that drops their covariance across contexts.

The random controls match each learned direction's displacement, not the
displacement of the other learned direction. At layer 9, λ = 1 corresponds
to about 24.3 residual-stream units for the probe and 61.4 for mean-diff.
The existing comparison therefore does not establish which direction is
more effective at the same norm.

For a future run, freeze the same evaluation frames, model, layer and word
set, and choose one shared signed grid in residual-stream units before
examining outcomes (for example, use the smaller of the two training-derived
spans as the common maximum absolute displacement). Apply those same signed
shifts to both unit directions and to the same seeded unit random directions.
Record per-context changes in conditional expected tier and in scale mass from
the unsteered baseline. Also compare unconditional tier probabilities and report
the paired difference between directions at each displacement. This controls
intervention size; a separate lexical or model holdout would still be needed
for broader generalization. These measurements are not in the November 17 checked-in aggregate; see the
[separate matched-displacement report](STEERING_EQUAL_DISPLACEMENT_2026-11-30.md).

To run the layer-9 comparison, use:

```sh
python src/steering_probe.py --equal-displacement --layers 9 --batch-size 9 \
  --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
python src/summarize_steering.py results/steering/<run-directory>
```

The follow-up uses nine signed grid points, seed zero and 30 random controls
by default. The paired NPZ retains per-context baselined values and
mean-diff-minus-probe differences; the JSON summary averages each matched
difference over the same contexts. This is a descriptive one-layer,
one-model comparison, not a test of fluency or model transfer.

## Verification and artifacts

Four automated tests pass: equal displacement norms and deterministic random
draws, context separation, batching/readout consistency including clean reproduction,
and exclusion of incomplete comparisons. CPU agreement checks cover all 20
contexts at -1, 0 and +1 for layer-3 probe and layer-6 mean difference.
TransformerLens warns about MPS on this PyTorch version; these spot checks agree
within 0.000022 tiers and 0.000013 for entropy/KL. They do not verify every GPU result.

Numerical aggregates, exact versions and CPU errors are tracked in
[`steering_results_2026-11-17.json`](steering_results_2026-11-17.json). Full arrays,
plots, configuration and reconstructed snapshots of the executed runner are local
under the following ignored run directories (timestamps are UTC; run date is
November 17 in Los Angeles):

- `results/steering/20261118T011406.429315Z-intensifier`
- `results/steering/20261118T011950.920771Z-intensifier_7tier`
