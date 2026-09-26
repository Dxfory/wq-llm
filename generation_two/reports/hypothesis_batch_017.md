# Hypothesis Batch 017

- hypothesis_id: usa_d1_price_gap_v1
- runnable simulations: 3
- concurrency: 1
- cooldown: 5 seconds
- auto_submit_allowed: false

## Why these three

`pwRGaep3` passes LOW_SHARPE 1.74, LOW_FITNESS 1.07, and LOW_2Y_SHARPE 1.89. LOW_SUB_UNIVERSE_SHARPE is FAIL at 0.49 versus 0.75, and CLUSTER_TEST is WARNING at 0.61. Both are worse than the industry parent, so that neutralization is closed.

The two-input hump was rejected. The platform requires exactly one input.

The statistical five-day reversal still has the closest cluster score, 1.43 versus 1.58, with LOW_SHARPE already PASS.

## Probes

- `reversal_hump_unary`: `hump(rank(-ts_mean(returns, 5)))`
  - neutralization: STATISTICAL
  - hypothesis: The one-input hump cuts turnover while large recent reversal moves still pass through.
- `ma50_reversal`: `rank(-pct_diff_50day_moving_average_short_term)`
  - neutralization: STATISTICAL
  - hypothesis: A stock above its own 50-day average reverses, with less turnover than a five-day mean return.
- `near_52w_high`: `rank(pct_change_from_52week_high_short_term)`
  - neutralization: INDUSTRY
  - hypothesis: Stocks closer to their own 52-week high continue.

## Settings

- USA, TOP3000, delay 1, decay 0, truncation 0.08, pasteurization On

## Gates

- The hump must keep Sharpe strictly above 1.58 and raise Fitness by at least 0.05 from 0.67.
- The two price-gap rows use the absolute gate and return/drawdown >= 1.1.
- No second hump value, decay, or submission follows.
- Submit Alpha stays off.
