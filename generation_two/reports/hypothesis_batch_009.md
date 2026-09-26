# Hypothesis Batch 009

- hypothesis_id: analyst_q1_predicted_surprise_rank_v1
- runnable simulations: 1
- auto_submit_allowed: false
- single variable: operator shell on the already tested predicted-surprise field

## Probe

- expression: `rank(anl10_cpsfq1_pred_surps_v2_2364)`
- parent: `ts_zscore(anl10_cpsfq1_pred_surps_v2_2364, 20)` alpha `0mXgn9mv` Sharpe 0.38 Fitness 0.06
- region: USA
- universe: TOP3000
- delay: 1
- neutralization: INDUSTRY
- decay: 0
- truncation: 0.08
- pasteurization: On

## Gates

- Sharpe >= 0.70
- Fitness >= 0.25
- returns >= 0.03
- turnover strictly between 1% and 70%
- both sides positive and the smaller side at least half the larger side
- return/drawdown >= 1.1
- Sharpe <= -1.0 with balanced legal turnover stops for confirmation and does not flip the sign
- any other miss closes this cross-sectional surprise level
- a pass stops for review
- Submit Alpha stays off
- no decay, neutralization, truncation, or second-operator follow-up is queued
