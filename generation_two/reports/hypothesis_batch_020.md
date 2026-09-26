# Hypothesis Batch 020

- hypothesis_id: usa_d1_cluster_break_v1
- runnable simulations: 3
- concurrency: 1
- cooldown: 5 seconds
- auto_submit_allowed: false

## Why these three

`VkazeJgM` is `rank(-diff_current_vs_hist_pe_ratio) + 0.10 * rank(-ts_mean(returns, 5))` with INDUSTRY neutralization. The alpha page passes LOW_SHARPE 1.62, LOW_FITNESS 1.38, turnover, weight, LOW_SUB_UNIVERSE_SHARPE 0.74 versus 0.70, and IS_LADDER_SHARPE 2.12 versus 2.02. CLUSTER_TEST is WARNING at 1.05 versus 1.58. That 0.10 reversal weight is closed. Not submitted.

FAST_FACTORS was rejected by the platform. Accruals rank is Sharpe 0.26. Both are closed.

The remaining hard miss is the cluster test. The next rows change the signal instead of adding another reversal weight.

## Probes

- `pe_rerate`: `rank(-ts_zscore(diff_current_vs_hist_pe_ratio, 60))`
  - neutralization: INDUSTRY
  - hypothesis: A 60-day re-rating is a change, not the own-history level.
- `goodwill_impairment`: `rank(-oth466_a_bi)`
  - neutralization: INDUSTRY
  - hypothesis: A larger goodwill or intangibles impairment is lower quality.
- `pe_goodwill_blend`: `rank(-diff_current_vs_hist_pe_ratio) + 0.10 * rank(-oth466_a_bi)`
  - neutralization: INDUSTRY
  - hypothesis: The P/E level carries the passing checks. A 0.10 impairment rank is the diversifier.

## Settings

- USA, TOP3000, delay 1, decay 0, truncation 0.08, pasteurization On

## Gates

- The re-rating and the blend must clear Sharpe above 1.58 and Fitness above 1. Missing either one closes that row.
- The impairment rank uses the absolute gate and return/drawdown >= 1.1.
- One 60-day window and one 0.10 weight. No second window, decay, or submission follows.
- Submit Alpha stays off.
