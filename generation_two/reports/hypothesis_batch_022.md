# Hypothesis Batch 022

- hypothesis_id: usa_d1_subindustry_blend_v1
- runnable simulations: 1
- concurrency: 1
- cooldown: 5 seconds
- auto_submit_allowed: false

## Why this one

`P02zmzlW` is the same P/E-plus-reversal blend under STATISTICAL neutralization. LOW_SHARPE PASS 1.87, LOW_FITNESS PASS 1.18, and IS_LADDER_SHARPE PASS 2.31. LOW_SUB_UNIVERSE_SHARPE FAIL 0.60 versus 0.81. CLUSTER_TEST WARNING 0.76 versus 1.58. Both are worse than the industry parent. That neutralization is closed.

Asset turnover is Sharpe 0.89 and return/drawdown 0.41. Closed.

`VkazeJgM` under INDUSTRY still passes every hard check except CLUSTER_TEST at 1.05. SUBINDUSTRY is the last confirmed neutralization on that expression.

## Probe

- `pe_blend_subindustry`: `rank(-diff_current_vs_hist_pe_ratio) + 0.10 * rank(-ts_mean(returns, 5))`
  - neutralization: SUBINDUSTRY
  - hypothesis: Finer grouping may lift cluster without the subuniverse damage from statistical neutralization.

## Settings

- USA, TOP3000, delay 1, decay 0, truncation 0.08, pasteurization On

## Gates

- Sharpe must stay above 1.58 and Fitness above 1. Missing either one closes the neutralization.
- This is the last neutralization of the blend. No MARKET, SECTOR, decay, or second weight follows.
- Submit Alpha stays off.
