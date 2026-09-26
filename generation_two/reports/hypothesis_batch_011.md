# Hypothesis Batch 011

- hypothesis_id: usa_d1_family_wave_v1
- runnable simulations: 9
- concurrency: 1
- auto_submit_allowed: false
- one expression per economic family
- a miss does not cancel the other rows

## Probes

- `value_change`: `ts_zscore(earnings_yield_smartest_fy1, 60)`
  - dataset: other685
  - hypothesis: A stock's own 60-day deviation in FY1 earnings yield, not the yield level, predicts return.
- `quality_change`: `ts_zscore(anl44_roa_best_eeps_cur_yr, 60)`
  - dataset: analyst44
  - hypothesis: A stock's own 60-day deviation in the current-year ROA estimate predicts return.
- `short_interest_change`: `ts_delta(country_percentile_rank_shares_sold_metric, 20)`
  - dataset: shortinterest2
  - hypothesis: A 20-day increase in relative short interest predicts worse subsequent returns.
- `skew_change`: `ts_delta(implied_volatility_skew_opint, 20)`
  - dataset: option4
  - hypothesis: A 20-day change in put-versus-call implied-volatility skew predicts return.
- `sentiment_change`: `ts_zscore(scl12_sentiment, 20)`
  - dataset: socialmedia12
  - hypothesis: Unusual sentiment versus the stock's own 20-day history predicts return.
- `institutional_buying_change`: `ts_zscore(count_institutional_buyers_security, 60)`
  - dataset: institutions6
  - hypothesis: Unusual institutional buying versus the stock's own 60-day history predicts return.
- `short_horizon_return`: `rank(ts_mean(returns, 5))`
  - dataset: pv1
  - hypothesis: The last five days of return continue or reverse. A large negative Sharpe is the reversal case.
- `medium_horizon_return`: `rank(ts_mean(returns, 60))`
  - dataset: pv1
  - hypothesis: The last 60 days of return continue.
- `volatility_level`: `rank(ts_std_dev(returns, 60))`
  - dataset: pv1
  - hypothesis: Higher 60-day return volatility predicts worse subsequent returns.

## Shared settings

- USA, TOP3000, delay 1, INDUSTRY, decay 0, truncation 0.08, pasteurization On

## Gates

- Sharpe >= 0.70
- Fitness >= 0.25
- returns >= 0.03
- turnover strictly between 1% and 70%
- return/drawdown >= 1.1 after the absolute gate
- both sides positive and the smaller side at least half the larger side
- Sharpe <= -1.0 with balanced legal turnover stops for confirmation and does not flip the sign
- Submit Alpha stays off
