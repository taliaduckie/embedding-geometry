# Frozen test: does the equal-displacement advantage survive comparable KL?
 
Pin GPT-2 small at the previous revision, layer 9, six original tiers and the
original ridge and extreme-tier mean-difference directions, refitted only on
the original 12 fitting frames. Compare normalized directions within the
minimum fitted displacement span. No paid run or model selection.

The neutral-language calibration and verification prefixes come from separate
public-domain Project Gutenberg books, paired by eight authors to limit source
shift without reusing a document: 8 deterministic, disjoint, 24-word windows at
the 10th through 80th percentiles per book, 64 per split. Freeze the text and
source hashes in the checked-in manifest. This is a prose benchmark, not a
representative sample of language, and the model's pretraining may contain it.
Twenty newly constructed adjective-slot frames are primary; the old twenty
held-out frames are a secondary continuity check. Do not select on output.

For each sign, use 25%, 50%, and 75% of the smaller of the two mean
calibration KLs at the common displacement bound. Tune each direction's
shift to each target using calibration-only bracket search (1% tolerance);
never retune using verification or task outputs. If a target cannot be
calibrated, mark it missing with reason. Every budget and sign is reported.
Verify full-vocabulary next-token KL(clean || steered), in nats, with 15%
maximum relative difference between the two verification means at both
signs. This is a benchmark diagnostic, not statistical equivalence or
fluency, and the task KL is reported separately. Also report book-block
bootstrap intervals around verification relative gaps, descriptive only.

Primary decision on the preselected 50% budget: both signs pass the
verification threshold; on fresh task frames the mean-difference conditional
tier endpoint span exceeds ridge with a paired percentile bootstrap 95%
interval strictly above zero (fixed seed 20261225, 10000 resamples); and
mean-difference positive-steer total scale mass does not fall below baseline,
while absolute probability of the top tier rises. Report conditional tiers,
total scale probability, and unconditional probability for all tiers,
plus task KL and baseline. Report lower/upper budgets even if the primary
misses; never pass on an alternative budget. The 20 constructed frames are
not a population sample. A pass motivates a separately preplanned continuation
test; a miss does not negate the equal-displacement finding.
