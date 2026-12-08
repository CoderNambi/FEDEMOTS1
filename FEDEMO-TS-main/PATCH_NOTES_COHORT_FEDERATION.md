# FEDEMO-TS cohort-federation correction

This patch addresses the reviewer-facing implementation issue discovered in the tau=0.20 drift run: SPSI-triggered rounds could contain only one node, which does not constitute meaningful cross-node federation.

## Changes

1. SPSI still determines **when** a federation event is triggered.
2. A triggering unstable node recruits a small connected cohort (default minimum 3, maximum 5).
3. Donor peers are ranked by overlap of selectively shareable state-action keys, empirical access support, and stability.
4. Stability/access-weighted aggregation is performed across the cohort.
5. In selective mode, donor peers contribute knowledge but are not overwritten. Only SPSI-triggering nodes receive the personalized aggregated correction.
6. Previously unseen selected state-action entries can be initialized from the aggregated policy at the receiver, enabling actual cross-node policy transport.
7. Static FedAvg remains unchanged as a symmetric full-policy baseline.
8. Reviewer runner now accepts --spsi-threshold, --min-cohort-size, and --max-cohort-size.

## Final experiment

Use one final five-seed run only:

python run_reviewer_experiments.py \
  --tasks 3000 \
  --nodes 20 \
  --seeds 42,43,44,45,46 \
  --spsi-threshold 0.08 \
  --min-cohort-size 3 \
  --max-cohort-size 5 \
  --out reviewer_results_cohort_tau008

Threshold 0.08 is a trigger-calibration choice rather than a performance-optimized choice. In the earlier five-seed traces, SPSI values in the stable phase had an upper-tail value around this range, while drift phases showed sustained elevation. The final result must be reported as obtained; do not further tune the threshold based on scheduling performance.

## Acceptance-oriented interpretation rule

- If the final run shows consistent post-drift recovery improvement with bounded communication, report that specific effect.
- If the final run does not show a consistent primary scheduling advantage, retain federation as a communication-efficient coordination mechanism and explicitly report the negative/neutral drift result.
