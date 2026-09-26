# Hypothesis Batch 001

- hypothesis_id: analyst_q1_cps_lookback_v2
- protocol_version: 2
- runnable simulations in this file: 1
- auto_submit_allowed: false

## Thesis

A longer window on one Q1 cash-per-share smart estimate lowers turnover and raises fitness relative to the replicated 20-day ts_zscore, with Sharpe staying near the baseline.

## Single variable

- variable: lookback
- replication: `ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 20)`
- primary, held: `ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 66)`
- secondary, held: `ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 126)`
- field, operator, rank wrapper, and settings stay fixed

## Locked settings

- language: Fast Expression
- instrument_type: Equity
- region: USA
- universe: TOP3000
- delay: 1
- neutralization: INDUSTRY
- decay: 0
- pasteurization: On
- truncation: 0.08

## Settings the current runner also sends

- nanHandling: OFF
- unitHandling: VERIFY
- maxTrade: OFF
- testPeriod: P5Y0M0D
- visualization: False

## Step 1 replication gate

- reference alpha: GrnAwppQ
- sharpe 0.58 ± 0.1
- fitness 0.13 ± 0.05
- returns 0.0207 ± 0.01
- turnover 0.4118 ± 0.08
- all four bands are inclusive and frozen against the 2026-05-12 record
- a miss stops the hypothesis and the bands stay unchanged

## Step 2 primary gate, lookback 66 versus the new baseline

- fitness delta >= 0.05
- sharpe delta >= -0.05
- turnover drop >= 0.05
- sharpe > 0 and returns > 0
- a miss stops the hypothesis and does not release lookback 126

## Step 3 stability gate, lookback 126 versus the new baseline

- fitness delta >= 0.0
- sharpe delta >= -0.05
- turnover drop >= 0.0
- sharpe > 0 and returns > 0

## Consultant screen, record only

- sharpe > 1.58
- fitness > 1.0
- 0.01 < turnover < 0.7
- self-correlation < 0.7 still requires the platform check
- ladder, weight, sub-universe, and production correlation stay outside this batch
- Submit Alpha: disabled

## Runnable row

- hypothesis_batch_001_0001 (replication): `ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 20)`

## Held

- hypothesis_batch_001_0002 (held_until_replication_passes): `ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 66)`
- hypothesis_batch_001_0003 (held_until_primary_lookback_improves): `ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 126)`

## Stop rules

- Simulate only the replication row until its four metrics sit inside the frozen tolerances.
- A replication miss stops the hypothesis. Do not retune the tolerances after seeing the result.
- Simulate lookback 66 only after replication_passed, and lookback 126 only after primary_improved.
- Stop on an invalid field, a rate limit, or 3 simulation errors.
- Consultant Sharpe, fitness, turnover, ladder, weight, sub-universe, and correlation checks do not authorize Submit Alpha.
