# Hypothesis Batch 021

- hypothesis_id: usa_d1_cluster_neutral_v1
- runnable simulations: 2
- concurrency: 1
- cooldown: 5 seconds
- auto_submit_allowed: false

## Why these two

`d5bzPYJJ` is the 60-day P/E re-rating. LOW_SHARPE PASS 1.76 and LOW_FITNESS PASS 1.08. LOW_2Y_SHARPE is WARNING at 1.10, and 2022 Sharpe is 0.72. CLUSTER_TEST is WARNING at 1.13. That window is closed.

Goodwill impairment is Sharpe -0.17 with turnover 0.0097. The 0.10 impairment blend falls to Sharpe 1.37. Both are closed.

`VkazeJgM` still passes every hard check except CLUSTER_TEST at 1.05 versus 1.58. Statistical neutralization is the one setting that previously moved a related cluster score. It runs once on that same expression.

## Probes

- `pe_blend_statistical`: `rank(-diff_current_vs_hist_pe_ratio) + 0.10 * rank(-ts_mean(returns, 5))`
  - neutralization: STATISTICAL
  - hypothesis: Keep the passing blend and change only neutralization, aimed at cluster 1.05.
- `asset_turnover_level`: `rank(mdl31_ass_tvr_last_qtr)`
  - neutralization: INDUSTRY
  - hypothesis: Last-quarter revenue over assets is an efficiency level with few existing alphas.

## Settings

- USA, TOP3000, delay 1, decay 0, truncation 0.08, pasteurization On

## Gates

- The statistical blend must keep Sharpe above 1.58 and Fitness above 1. Missing either one closes the neutralization.
- The efficiency rank uses the absolute gate and return/drawdown >= 1.1.
- No decay, second weight, or submission follows.
- Submit Alpha stays off.
