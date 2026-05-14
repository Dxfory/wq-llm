# WQ Manual Settings Variant Run Sheet

## Summary

- Total tasks: 14
- Ready to simulate: 12
- Skipped / blocked: 2

## Global Rules

- Use WorldQuant Brain **Simulate** only.
- Do **not** click Submit Alpha during this experiment.
- Keep Region = USA, Delay = 1, Universe = TOP3000 unless the original alpha requires otherwise.
- Fill only variant result fields after simulation.
- If WQ reports invalid data field, mark the row as failed and leave metrics blank.
- Percent values should be written as decimals: 4.8% -> 0.048.

## Skipped / Blocked Tasks

### settings_variant_manual_queue_0009 / Vk2rEXAA

- Status: `SKIP_INVALID_FIELD`
- Reason: known invalid field in current WQ environment: fnd44_cashflow_accruals
- Expression: `rank(ts_mean(fnd44_cashflow_accruals, 10))`

### settings_variant_manual_queue_0010 / Vk2rEXAA

- Status: `SKIP_INVALID_FIELD`
- Reason: known invalid field in current WQ environment: fnd44_cashflow_accruals
- Expression: `rank(ts_mean(fnd44_cashflow_accruals, 10))`

## Ready Tasks

### Task 1: settings_variant_manual_queue_0005 / GrnAwppQ

Paste this expression into WQ Simulate:

```text
ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 20)
```

Settings:

- Decay: `5`
- Neutralization: `MARKET`
- Pasteurization: `Off`
- Truncation: `0.05`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.

### Task 2: settings_variant_manual_queue_0006 / GrnAwppQ

Paste this expression into WQ Simulate:

```text
ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 20)
```

Settings:

- Decay: `8`
- Neutralization: `MARKET`
- Pasteurization: `Off`
- Truncation: `0.03`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.

### Task 3: settings_variant_manual_queue_0011 / WjNQmjPd

Paste this expression into WQ Simulate:

```text
ts_delta(anl10_cpsfq1_smart_ests_v0_2372, 5)
```

Settings:

- Decay: `5`
- Neutralization: `SECTOR`
- Pasteurization: `Off`
- Truncation: `0.01`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.

### Task 4: settings_variant_manual_queue_0012 / WjNQmjPd

Paste this expression into WQ Simulate:

```text
ts_delta(anl10_cpsfq1_smart_ests_v0_2372, 5)
```

Settings:

- Decay: `10`
- Neutralization: `SECTOR`
- Pasteurization: `Off`
- Truncation: `0.01`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.

### Task 5: settings_variant_manual_queue_0013 / xAeAjYkg

Paste this expression into WQ Simulate:

```text
ts_zscore(anl10_cpsfq1_smart_ests_v0_2372, 10)
```

Settings:

- Decay: `5`
- Neutralization: `MARKET`
- Pasteurization: `Off`
- Truncation: `0.05`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.

### Task 6: settings_variant_manual_queue_0014 / xAeAjYkg

Paste this expression into WQ Simulate:

```text
ts_zscore(anl10_cpsfq1_smart_ests_v0_2372, 10)
```

Settings:

- Decay: `4`
- Neutralization: `MARKET`
- Pasteurization: `Off`
- Truncation: `0.03`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.

### Task 7: settings_variant_manual_queue_0007 / P0namAqL

Paste this expression into WQ Simulate:

```text
ts_zscore(anl14_actvalue_cfps_fy0, 20)
```

Settings:

- Decay: `8`
- Neutralization: `SECTOR`
- Pasteurization: `Off`
- Truncation: `0.01`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.

### Task 8: settings_variant_manual_queue_0008 / P0namAqL

Paste this expression into WQ Simulate:

```text
ts_zscore(anl14_actvalue_cfps_fy0, 20)
```

Settings:

- Decay: `10`
- Neutralization: `SECTOR`
- Pasteurization: `Off`
- Truncation: `0.03`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.

### Task 9: settings_variant_manual_queue_0003 / 78xkVgv2

Paste this expression into WQ Simulate:

```text
abs(ts_delta(ts_rank(anl10_cpsfq1_pred_surps_v2_2364, 5), 5))
```

Settings:

- Decay: `10`
- Neutralization: `STATISTICAL`
- Pasteurization: `Off`
- Truncation: `0.05`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.

### Task 10: settings_variant_manual_queue_0004 / 78xkVgv2

Paste this expression into WQ Simulate:

```text
abs(ts_delta(ts_rank(anl10_cpsfq1_pred_surps_v2_2364, 5), 5))
```

Settings:

- Decay: `8`
- Neutralization: `MARKET`
- Pasteurization: `Off`
- Truncation: `0.03`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.

### Task 11: settings_variant_manual_queue_0001 / 3qEQrO3N

Paste this expression into WQ Simulate:

```text
ts_rank(anti_pollution_policy_industry_percentile, 10)
```

Settings:

- Decay: `10`
- Neutralization: `SECTOR`
- Pasteurization: `Off`
- Truncation: `0.01`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.

### Task 12: settings_variant_manual_queue_0002 / 3qEQrO3N

Paste this expression into WQ Simulate:

```text
ts_rank(anti_pollution_policy_industry_percentile, 10)
```

Settings:

- Decay: `10`
- Neutralization: `STATISTICAL`
- Pasteurization: `Off`
- Truncation: `0.01`

Baseline:

- Sharpe: ``
- Fitness: ``
- Returns: ``
- Turnover: ``

After simulation, fill:

- variant_sharpe
- variant_fitness
- variant_returns
- variant_turnover
- variant_drawdown
- variant_margin
- variant_long_count
- variant_short_count
- variant_status = completed
- manual_notes

Submit rule:

> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.
