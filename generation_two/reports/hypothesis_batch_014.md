# Hypothesis Batch 014

- hypothesis_id: usa_d1_statistical_reversal_decay_v1
- runnable simulations: 1
- concurrency: 1
- auto_submit_allowed: false
- parent alpha: Vkaz6EJb

## Why this one row

`rank(-ts_mean(returns, 5))` with STATISTICAL neutralization is the first book whose alpha page shows LOW_SHARPE PASS. The value is 1.92 against a limit of 1.58. LOW_FITNESS is still WARNING at 0.67 against 1.0. LOW_2Y_SHARPE is WARNING at 1.46. CLUSTER_TEST is WARNING at 1.43. Turnover is 64.96%, just under the 70% ceiling.

The 20-day reversal and the 0.10 yield blend do not beat this parent on the checked Sharpe. They are closed.

## Probe

- `statistical_reversal_decay_4`: `rank(-ts_mean(returns, 5))`
  - neutralization: STATISTICAL
  - decay: 4
  - hypothesis: Decay 4 lowers the 65% turnover enough to raise Fitness without giving back the Sharpe pass.

## Settings

- USA, TOP3000, delay 1, STATISTICAL, decay 4, truncation 0.08, pasteurization On

## Gates

- Sharpe must stay strictly above 1.58. A result at or below 1.58 closes the decay line.
- Fitness must rise by at least 0.05 from 0.67 or the decay line closes.
- Decay 8, 2, 5, 6, and 10 are not queued.
- Consultant screen remains record-only: Sharpe > 1.58, Fitness > 1, turnover strictly between 1% and 70%.
- Submit Alpha stays off.
