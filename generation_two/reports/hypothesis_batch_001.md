# Hypothesis Batch 001

- hypothesis_id: analyst_quarterly_medium_horizon_v1
- catalog_count: 12
- wave1_count: 10
- held_count: 2
- auto_submit_allowed: false

## Thesis

Quarterly analyst estimate level and surprise persist over a medium horizon after subindustry neutralization. Longer lookbacks are used because short windows on these fields produced turnover too high for fitness.

## Locked settings

- language: Fast Expression
- instrument_type: Equity
- region: USA
- universe: TOP3000
- delay: 1
- neutralization: SUBINDUSTRY
- decay: 6
- pasteurization: On
- truncation: 0.08

## Wave 1

- hypothesis_batch_001_0001 (smoke): `rank(ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 66))`
- hypothesis_batch_001_0002 (probe): `rank(ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 126))`
- hypothesis_batch_001_0003 (probe): `rank(ts_zscore(anl10_cpsfq1_smart_ests_v0_2372, 66))`
- hypothesis_batch_001_0004 (probe): `rank(ts_zscore(anl10_cpsfq1_smart_ests_v0_2372, 126))`
- hypothesis_batch_001_0005 (probe): `rank(ts_zscore(anl10_cpsfq1_pred_surps_v2_2364, 66))`
- hypothesis_batch_001_0006 (probe): `rank(ts_zscore(anl10_cpsfq1_pred_surps_v2_2364, 126))`
- hypothesis_batch_001_0007 (probe): `rank(ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 66))`
- hypothesis_batch_001_0008 (probe): `rank(ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 126))`
- hypothesis_batch_001_0009 (probe): `rank(ts_rank(anl10_cpsfq1_smart_ests_v0_2372, 66))`
- hypothesis_batch_001_0010 (probe): `rank(ts_rank(anl10_cpsfq1_smart_ests_v0_2372, 126))`

## Held until wave 1 passes

- hypothesis_batch_001_0011: `rank(ts_rank(anl10_cpsfq1_pred_surps_v2_2364, 66))`
- hypothesis_batch_001_0012: `rank(ts_rank(anl10_cpsfq1_pred_surps_v2_2364, 126))`

## Stop rules

- Stop wave 1 if the smoke row reports an invalid or inaccessible field.
- Stop wave 1 after 3 simulation errors or a rate limit.
- Do not release held rows unless every wave-1 row finished and at least one passed the promotion bar.
- A rate limit or any simulation failure keeps wave 2 held, even if another row passed.
- Do not submit any row from this batch.
