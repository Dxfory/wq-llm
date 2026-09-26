# Hypothesis Batch 002

- hypothesis_id: analyst_q1_cps_decay_v1
- runnable simulations: 1
- auto_submit_allowed: false

## Probe

- expression: `ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 20)`
- decay: 4
- neutralization: INDUSTRY

## Gates

- helpful: fitness delta >= 0.05, Sharpe delta >= -0.05, turnover drop >= 0.05, Sharpe > 0, returns > 0
- harmful: Sharpe delta < -0.05 stops the decay line
- otherwise decay 4 is underpowered and decay 8 may run once under the same helpful gate
- decay 2, 5, 6, and 10 are not part of this protocol

## Later protocols, not queued

- SUBINDUSTRY only if the decay line stops. Pass: Sharpe delta >= 0.10 and fitness delta >= 0.
- `ts_delta(anl10_cpsfq1_smart_ests_v1_2357, 20)` absolute gate: Sharpe >= 0.70, Fitness >= 0.25, returns >= 0.03, turnover strictly between 1% and 70%, long/short ratio >= 0.5.
- `ts_zscore(anl10_cpsfq1_pred_surps_v2_2364, 20)` uses that same absolute gate.
- Consultant screen remains record-only: Sharpe > 1.58, Fitness > 1, turnover strictly between 1% and 70%.
