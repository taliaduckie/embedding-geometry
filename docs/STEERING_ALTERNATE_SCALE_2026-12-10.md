# Layer-9 follow-up on a disjoint adjective scale

In this run, the original ordering **repeated**: the mean-difference
minus probe contrast was +0.460
conditional tiers, with a positive paired difference in
20/20 held-out frames.
The negative and positive endpoints were −24.770 and
+24.770 residual-stream units.

| Direction | Conditional expected-tier change (− to +) | Scale mass at − / 0 / + | Random absolute effects at least as large |
|---|---:|---:|---:|
| probe | +0.262 | 1.004% / 0.946% / 0.875% | 0/30 |
| mean-diff | +0.722 | 0.800% / 0.946% / 1.415% | 0/30 |

The experiment used the three-tier vocabulary and analysis chosen in
[the plan](STEERING_ALTERNATE_SCALE_PLAN.md), committed locally
as `a30ac6d` before running (same source tree as GitHub commit `a6f9d73`). Both directions were refitted using the original
12 training frames, then evaluated on the original 20 held-out frames using
GPT-2 small at the pinned revision, layer 9 and 30 shared random directions.
Array checks verified unit norms, identical random controls, the shared
grid, tier probabilities summing to scale mass, and the paired endpoint
aggregate. The CPU run completed without a network access requirement.

The estimand concerns one selected next-token vocabulary. Scale mass is the
unconditional probability of generating one of those words; the expected tier
is conditional on doing so. Random-direction counts are descriptive, not
p-values. This is a lexical robustness check with separate refits, not a test
of direction transfer, unseen models, continuation quality or semantic
equidistance. Because the vocabulary and units changed, do not compare
the raw tier effect sizes to the [six-tier run](STEERING_EQUAL_DISPLACEMENT_2026-11-30.md).

[Aggregate, all 20 paired endpoint differences and run provenance](steering_alternate_scale_2026-12-10.json).
