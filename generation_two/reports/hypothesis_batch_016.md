# Hypothesis Batch 016

- hypothesis_id: usa_d1_pass_gap_v1
- runnable simulations: 3
- concurrency: 1
- cooldown: 5 seconds
- auto_submit_allowed: false

## Why these three

The own-history P/E `zq8GrKMV` passes LOW_FITNESS at 1.19 and LOW_2Y_SHARPE at 2.03. LOW_SHARPE is FAIL at 1.49, LOW_SUB_UNIVERSE_SHARPE is FAIL at 0.60, and CLUSTER_TEST is WARNING at 0.92. Its risk-neutralized Sharpe is 1.81.

The statistical five-day reversal `Vkaz6EJb` passes LOW_SHARPE at 1.92. LOW_FITNESS is WARNING at 0.67, LOW_2Y_SHARPE is WARNING at 1.46, and CLUSTER_TEST is WARNING at 1.43. Decay 4 raised Fitness and cut the two-year Sharpe, so that line is closed.

Gross margin is a separate slow quality field. Its alpha count is 3.

## Probes

- `pe_statistical_neutralization`: `rank(-diff_current_vs_hist_pe_ratio)`
  - neutralization: STATISTICAL
  - hypothesis: Cluster 0.92 and Sharpe 1.49 are the factor-exposure gap. Statistical neutralization is the one settings change.
- `reversal_hump`: `hump(rank(-ts_mean(returns, 5)), 0.01)`
  - neutralization: STATISTICAL
  - hypothesis: The default hump cuts the 65% turnover. Large recent reversal moves still pass through.
- `gross_margin_level`: `rank(gross_profit_margin_ratio)`
  - neutralization: INDUSTRY
  - hypothesis: High gross margin is a slow quality signal with almost no existing alphas.

## Settings

- USA, TOP3000, delay 1, decay 0, truncation 0.08, pasteurization On
- Neutralization is STATISTICAL on the first two rows and INDUSTRY on the third

## Gates

- The P/E row must keep Fitness above 1. Losing that pass closes the neutralization.
- The hump row must keep Sharpe strictly above 1.58 and raise Fitness by at least 0.05 from 0.67.
- The gross-margin row uses the absolute gate and return/drawdown >= 1.1.
- No second hump value, decay, or submission follows.
- Submit Alpha stays off.
