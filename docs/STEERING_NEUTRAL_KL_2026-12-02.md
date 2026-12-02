# Neutral next-token KL control (exploratory)

**The calibration match did not transfer to the neutral holdout.** At
GPT-2 small layer 9, the two directions matched within 1% on 24 neutral
calibration prompts at each sign. Their mean KL differed by 44% (negative)
and 38% (positive) on 24 untouched neutral prompts, exceeding the 15%
holdout criterion at both signs. This run therefore does not establish
a steering comparison at matched disruption on unseen text.

## Protocol

The two unit vectors use the original ridge and extreme-tier mean-difference
fits, frozen training and task frames, six adjective tiers, and model revision
from the [equal-displacement run](STEERING_EQUAL_DISPLACEMENT_2026-11-30.md).
The two [neutral prompt splits](../data/neutral_kl_prompts.json) are
purpose-written, everyday sentence prefixes, not samples of a reference
corpus. They contain no task instructions and were committed before inference.
Both splits contain 24 distinct prefixes. The holdout data were not used
to choose shifts.

We intervene at the last prompt token and measure full-vocabulary
KL(clean || steered), in nats, for the next-token distribution only.
For each sign independently, the KL target is the smaller of the two
calibration means at the shared 24.304-unit displacement bound. The
direction that gives this target retains that bound; the other direction
is calibrated with a nine-point grid and bracket refinement. A close
calibration match differs from the target by at most 1%; a close holdout
match has an absolute mean difference divided by the average of the two
means of at most 15%. This holdout criterion is a diagnostic, not a
statistical equivalence test.

## Readouts

| Sign | Direction | Signed shift | Calibration KL | Holdout KL | Task KL | Task tier change vs zero | Task scale mass |
|---|---|---:|---:|---:|---:|---:|---:|
| − | Ridge | −19.557 | 0.019347 | 0.035965 | 0.019763 | −0.152 | 3.989% |
| − | Mean difference | −24.304 | 0.019469 | 0.023014 | 0.033771 | −0.407 | 3.904% |
| + | Ridge | +19.557 | 0.021801 | 0.032970 | 0.017549 | +0.147 | 5.459% |
| + | Mean difference | +24.304 | 0.021986 | 0.022360 | 0.035255 | +0.392 | 5.968% |

The negative-to-positive conditional tier span was 0.799 for mean
difference and 0.299 for ridge on the 20 original task frames. Mean
difference also moved the full task next-token distribution more, rather
than just changing the conditional tier readout. Neither sign transfers
the KL match. Holdout means were sensitive to some prefixes: removing
the single prefix with the largest paired ridge-minus-mean-difference
KL at each sign reduces the mean difference from 0.01295 to 0.00406
(negative) and from 0.01061 to 0.00607 (positive). This is a diagnostic;
the full holdout is the primary readout. The data support a
calibration-set-specific comparison, not an equal-holdout-KL or fluency
claim. To revisit, freeze a larger neutral corpus with separate
calibration and verification splits rather than retuning on this holdout.

## Reproduce

Install the repository's dependencies, then run from the root:

```sh
python -m unittest discover -s tests -v
python src/neutral_kl_control.py --output results/neutral_kl.json
```

The [per-prefix artifact](steering_neutral_kl_2026-12-02.json) includes
both signs, fitted shifts, diagnostic thresholds and readouts, the original
task baseline, versions, and the runner provenance. The run used CPU and
cached model weights.
