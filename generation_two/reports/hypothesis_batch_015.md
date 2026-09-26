# Hypothesis Batch 015

- hypothesis_id: usa_d1_value_wave_v1
- runnable simulations: 2
- concurrency: 1
- cooldown: 5 seconds
- auto_submit_allowed: false

## Why these two

Decay 4 on the statistical five-day reversal kept LOW_SHARPE PASS but dropped LOW_2Y_SHARPE from 1.46 to 1.17. That decay line is closed. The remaining consultant gap on `Vkaz6EJb` is structural: Fitness 0.67 needs much higher return per unit of turnover than that price reversal has.

These two rows are different value mechanisms. Neither is the earnings-yield field, a percentile sibling, or a cash-flow ratio pair.

## Probes

- `fcf_ev_yield_change`: `ts_zscore(oth685_81v, 60)`
  - field: free-cash-flow yield to enterprise value, alphaCount 4, coverage 0.6923
  - hypothesis: A stock's own 60-day deviation in free-cash-flow yield to enterprise value predicts return.
- `pe_versus_own_history`: `rank(-diff_current_vs_hist_pe_ratio)`
  - field: current P/E minus the stock's own historical median P/E, alphaCount 47, coverage 0.9961
  - hypothesis: A stock priced below its own historical P/E is cheap. The raw difference is positive when the stock is expensive, so the sign is negative.

## Settings

- USA, TOP3000, delay 1, INDUSTRY, decay 0, truncation 0.08, pasteurization On

## Gates

- Sharpe >= 0.70, Fitness >= 0.25, returns >= 0.03, turnover strictly between 1% and 70%, return/drawdown >= 1.1
- Sharpe <= -1.0 with balanced legal turnover stops for confirmation and does not flip the sign
- No second cash-flow ratio, percentile sibling, decay, or submission follows
- Submit Alpha stays off
