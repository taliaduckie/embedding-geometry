# Layer-9 equal-displacement control

On pinned GPT-2 small, mean-diff produced a larger conditional
expected-tier change than the ridge probe at the same intervention norm.
At layer 9, from −24.304 to +24.304
residual-stream units, the changes were **0.799** for mean-diff
and **0.367** for the probe. The paired difference was
0.432 tiers and was positive in **20/20**
held-out contexts.

| Direction | Conditional tier change (− to +) | Scale mass at − / 0 / + | Absolute random effects ≥ learned |
|---|---:|---:|---:|
| probe | 0.367 | 3.798% / 4.807% / 5.553% | 0/30 |
| mean-diff | 0.799 | 3.904% / 4.807% / 5.968% | 0/30 |

Across the shared random vectors, the fifth and 95th percentiles of mean
signed endpoint change were -0.214 and 0.275. These are
descriptive direction comparisons, not a p-value for unseen contexts.
At the positive endpoint the highest tier had unconditional probability
0.913% for mean-diff,
0.535% for the probe,
and 0.432% unsteered.

The protocol used the original primary six-tier adjective set, original
training frames and 20 held-out evaluation frames, nine signed grid
points within the smaller fitted training span, and 30 identical seeded
random directions for the two learned comparisons. This run used CPU and
cached public weights and tokenizer. Array checks verify unit vectors,
identical random controls, aligned displacements, probability sums and
paired baseline subtraction. The learned measurements also reproduced in
a separate one-random-direction CPU invocation.

This establishes a larger measured response at equal displacement for
this layer, model, vocabulary and prompt set. It does not establish
continuation fluency, direction superiority at other layers or norms,
or generalization to other models and word sets.

[Aggregate, paired curves, and run provenance](steering_equal_displacement_2026-11-30.json) ·
[Run instructions](STEERING_RESULTS_2026-11-17.md#what-an-equal-displacement-follow-up-would-test)

A [separate neutral-KL control](STEERING_NEUTRAL_KL_2026-12-02.md)
matched output change on calibration prompts, but the match did not
transfer to the neutral holdout.
