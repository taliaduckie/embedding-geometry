# Alternate quality scale: planned layer-9 comparison

This plan was committed before examining outputs on the alternate scale. The
question is whether the ordering of two learned directions from the November
matched-displacement run repeats with a disjoint adjective set. This is a
new fit and evaluation on a second scale, **not** transfer of a direction
fitted to the original adjectives.

Fixed tier coding:

0. adequate, acceptable, satisfactory
1. notable, impressive, remarkable
2. exceptional, extraordinary, phenomenal

These are analysis labels, not normed judgments or equally spaced magnitudes.
The choices are here and in `src/scale_config.py`. If any word is not a single
GPT-2 token after the leading space, stop and record the failure rather than
replace it after seeing the outputs.

Keep GPT-2 small at the same revision and layer 9, and keep the original 12
training frames and 20 held-out frames, nine signed grid points bounded by
the smaller training-only span, and 30 paired random directions with seed
zero. Refit the two directions only on the training frames. The exact
displacements can differ between vocabularies because the spans are fitted
separately. The two directions always share the displacement grid *within*
this run.

Primary readout: the paired mean-diff-minus-probe difference in conditional
expected-tier change from the negative to positive endpoint. Report both
component changes and the number of held-out frames with a positive paired
difference regardless of the sign of the mean. Also save scale mass,
unconditional tier probabilities and the descriptive random-direction
comparisons. Do not compare raw tier effects across the three- and six-tier
scales as if they had the same units. No claims about downstream text, broader
models, or perceived intensity follow from these measurements.

```sh
python src/steering_probe.py --word-set quality_alternate --equal-displacement \
  --layers 9 --batch-size 9 --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
python src/summarize_steering.py results/steering/<run-directory>
```
