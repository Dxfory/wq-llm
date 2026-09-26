# Hypothesis Batch 019

- hypothesis_id: usa_d1_gap_close_v1
- runnable simulations: 3
- concurrency: 1
- cooldown: 5 seconds
- auto_submit_allowed: false

## Why these three

The 0.10 reversal-plus-P/E blend `ZYbzz7K0` keeps LOW_SHARPE PASS at 1.96 and moves CLUSTER_TEST from 1.43 to 1.51. LOW_FITNESS stays WARNING at 0.69. The page shows IS_LADDER_SHARPE WARNING at 1.45. The 0.10 weight is closed.

`rank(-ts_rank(returns, 5))` passes LOW_SHARPE at 1.83 and LOW_2Y_SHARPE at 2.06, then fails HIGH_TURNOVER at 1.39 and LOW_FITNESS at 0.31. CLUSTER_TEST is WARNING at 0.45. That operator swap is closed.

`rank(total_yield_with_buybacks)` is Sharpe 0.40. Closed.

Own-history P/E still has the Fitness and two-year passes. The five-day reversal has not been run under FAST_FACTORS. Accruals as a share of earnings is a quality field that has not been ranked.

## Probes

- `pe_carrier_blend`: `rank(-diff_current_vs_hist_pe_ratio) + 0.10 * rank(-ts_mean(returns, 5))`
  - neutralization: INDUSTRY
  - hypothesis: Own-history P/E carries Fitness. A 0.10 five-day reversal is the one overlay aimed at Sharpe 1.49.
- `fast_factors_reversal`: `rank(-ts_mean(returns, 5))`
  - neutralization: FAST_FACTORS
  - hypothesis: FAST_FACTORS is the neutralization not yet run on the five-day reversal.
- `accruals_level`: `rank(-accruals_percentage_earnings)`
  - neutralization: INDUSTRY
  - hypothesis: Earnings with a high accruals share are lower quality. The rank is the level, with no lookback.

## Settings

- USA, TOP3000, delay 1, decay 0, truncation 0.08, pasteurization On

## Gates

- The P/E blend must keep Fitness above 1 and clear Sharpe 1.58. Missing either one closes the weight.
- FAST_FACTORS must keep Sharpe strictly above 1.58 and raise Fitness by at least 0.05 from 0.67.
- The accruals row uses the absolute gate and return/drawdown >= 1.1.
- No second neutralization, decay, or submission follows.
- Submit Alpha stays off.
