# Hypothesis Batch 013

- hypothesis_id: usa_d1_reversal_gap_v1
- runnable simulations: 3
- concurrency: 1
- cooldown: 5 seconds
- auto_submit_allowed: false
- parent reversal alpha: GrbzGzm3

## Why these three

`rank(-ts_mean(returns, 5))` is the closest book to the consultant screen. The alpha page shows LOW_2Y_SHARPE PASS at 1.86, LOW_SHARPE WARNING at 1.32 versus 1.58, LOW_FITNESS WARNING at 0.61 versus 1.0, and CLUSTER_TEST WARNING at 1.03 versus 1.58. Turnover, weight, sub-universe, and pyramid PASS. The risk-neutralized Sharpe is 3.86. That number is not the checked Sharpe.

The 60-day earnings-yield rank wrapper improved the parent but still shows LOW_2Y_SHARPE WARNING at 0.64. Its strong years are 2016–2017 and 2019–2021. The reversal's strong years are 2022 and 2023.

The 20-day earnings-yield z-score is closed. Its two-year Sharpe is FAIL at -0.07.

## Probes

- `reversal_statistical_neutralization`: `rank(-ts_mean(returns, 5))`
  - neutralization: STATISTICAL
  - hypothesis: The five-day reversal checks at Sharpe 1.32 while its risk-neutralized Sharpe is 3.86. Statistical neutralization is the one settings change aimed at that gap.
- `twenty_day_reversal`: `rank(-ts_mean(returns, 20))`
  - neutralization: INDUSTRY
  - hypothesis: A 20-day reversal keeps the recent-year sign and lowers the turnover that holds Fitness at 0.61.
- `reversal_yield_blend`: `rank(-ts_mean(returns, 5)) + 0.10 * rank(ts_zscore(earnings_yield_smartest_fy1, 60))`
  - neutralization: INDUSTRY
  - hypothesis: The reversal is strong in 2022-2023 and the 60-day earnings-yield z-score is strong in 2016-2017 and 2019-2021. A 0.10 yield rank is the one conservative overlay.

## Shared settings

- USA, TOP3000, delay 1, decay 0, truncation 0.08, pasteurization On
- Neutralization changes only on the first row

## Gates

- Statistical neutralization is harmful if Sharpe falls more than 0.05 from 1.32. That closes the neutralization line.
- An improvement needs Sharpe up by at least 0.10 and Fitness no worse than 0.61.
- The horizon and the blend use the absolute gate plus return/drawdown >= 1.1.
- Consultant screen remains record-only: Sharpe > 1.58, Fitness > 1, turnover strictly between 1% and 70%.
- No second weight, decay, or submission follows.
- Submit Alpha stays off.
