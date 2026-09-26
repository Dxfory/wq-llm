# Hypothesis Batch 010

- hypothesis_id: usa_d1_quality_wave_v1
- runnable simulations: 3
- concurrency: 1
- auto_submit_allowed: false
- independence: a miss on one row does not cancel the others

## Probes

- `short_interest_level`: `rank(country_percentile_rank_shares_sold_metric)`
  - dataset: shortinterest2; coverage 0.9415; alphaCount 12
  - hypothesis: Stocks shorted more heavily than other US names have worse subsequent returns.
- `earnings_announcement_drift`: `rank(pct_move_announcement_1)`
  - dataset: earnings4; coverage 0.9692; alphaCount 11
  - hypothesis: The most recent earnings-announcement return continues.
- `implied_volatility_skew`: `rank(implied_volatility_skew_opint)`
  - dataset: option4; coverage 1.0; alphaCount 8
  - hypothesis: Richer downside implied volatility than at-the-money calls predicts subsequent returns.

## Shared settings

- USA, TOP3000, delay 1, INDUSTRY, decay 0, truncation 0.08, pasteurization On

## Gates

- Sharpe >= 0.70
- Fitness >= 0.25
- returns >= 0.03
- turnover strictly between 1% and 70%
- both sides positive and the smaller side at least half the larger side
- return/drawdown >= 1.1
- Sharpe <= -1.0 with balanced legal turnover stops for confirmation and does not flip the sign
- any other miss closes only that row
- Submit Alpha stays off
- no decay, neutralization, truncation, or second-operator follow-up
