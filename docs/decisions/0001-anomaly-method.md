# ADR 0001: Robust z-score (log space) for anomaly detection

**Status:** accepted · 2026-11-29

## Context
We need to flag days when an ad set's spend, CTR, CPA or ROAS moved abnormally. The brief asked us to compare at least two methods and pick one using evaluation numbers.

## Options compared
1. **Robust z-score.** For each ad set and metric, take the median of the previous 28 days, measure the spread with the median absolute deviation (MAD), and flag |z| > 4.5. It runs in log space, so a doubling and a halving count as the same size of move.
2. **Isolation Forest.** An unsupervised tree ensemble over the daily vector (spend, CTR, CPA, ROAS), standardised within each ad set, with contamination 0.03.

## Tuning (seeds 100–104, kept apart from testing)
- The first z-score version (raw values, 14-day window, |z|>4) had precision 0.35, because CPA noise on low-volume days is right-skewed.
- Log space alone did not fix it. A 28-day window with at least 10 days of history gave a much more stable MAD: precision 0.70, recall 0.86 at |z|>4.5.
- For Isolation Forest, contamination 0.02–0.06 never got precision above 0.34. 0.03 gave the best F1.

## Result on test seeds 0–9
| Method | Precision | Recall | F1 |
|---|---|---|---|
| Robust z-score | 0.754 | 0.900 | **0.818** |
| Isolation Forest | 0.340 | 0.793 | 0.474 |

## Decision
Use the robust z-score. It wins clearly. It is explainable to a marketer ("CPA was 3× its normal level"). It only uses past data, so it can run daily without looking ahead.

## Consequences
- It needs about 10 days of history per ad set before it can flag anything.
- Low-volume ad sets cause most false alarms. A future improvement: a count-aware test (Poisson / binomial) for conversion-based metrics.
- No weekly seasonality model (STL). The synthetic data has only a weak weekday effect. Real accounts may need one.
