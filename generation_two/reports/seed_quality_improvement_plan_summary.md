# Seed Quality Improvement Plan

## Executive Summary

- planner_status: planned_only
- raw_mutate_light_candidates: 6
- selected_mutate_light_seed_count: 5
- generated_plan_count: 20
- This is planning-only evidence; do not submit directly.
- Do not recommend Step 12 from this plan alone.
- next_step: validate plan safety before any simulation.

## Plans Per Seed

- 1Yob19gz: 4
- A1go6jEd: 4
- Grn1P8J3: 4
- ZYjY8Zn3: 4
- blNZ7WEZ: 4

## Invalid Fields Excluded

- fnd44_cashflow_accruals

## Forbidden Operators Excluded

- bucket
- group_*
- power
- quantile
- reduce_*
- self_corr
- signed_power
- trade_when
- ts_backfill
- vec_*

### Observed Forbidden Operator Exclusions

- quantile: 1

## Top Proposed Variants

- seed_quality_plan_0001 A1go6jEd: remove_abs_wrapper -> and(anl10_cpsfy2_smart_ests_v2_2359, 10)
- seed_quality_plan_0002 A1go6jEd: rank_normalization_after_abs_removal -> rank(and(anl10_cpsfy2_smart_ests_v2_2359, 10))
- seed_quality_plan_0003 A1go6jEd: zscore_normalization_after_abs_removal -> zscore(and(anl10_cpsfy2_smart_ests_v2_2359, 10))
- seed_quality_plan_0004 A1go6jEd: short_smoothing_after_abs_removal -> ts_mean(and(anl10_cpsfy2_smart_ests_v2_2359, 10), 5)
- seed_quality_plan_0005 1Yob19gz: lookback_20_to_10 -> ts_min(mdl140_qes_sinc_neut, 10)
- seed_quality_plan_0006 1Yob19gz: lookback_20_to_30 -> ts_min(mdl140_qes_sinc_neut, 30)
- seed_quality_plan_0007 1Yob19gz: mean_smoothing_min_alternative -> ts_mean(mdl140_qes_sinc_neut, 10)
- seed_quality_plan_0008 1Yob19gz: rank_wrapper -> rank(ts_min(mdl140_qes_sinc_neut, 20))
- seed_quality_plan_0009 ZYjY8Zn3: lookback_10_to_20 -> ts_rank(mdl140_qes_sinc_comp, 20)
- seed_quality_plan_0010 ZYjY8Zn3: ts_zscore_rank_alternative -> ts_zscore(mdl140_qes_sinc_comp, 10)

## Excluded Candidates

- 58aPm9en: forbidden_operator:quantile

## Risk Warnings

- Do not recommend Step 12 from this plan alone.
- Do not submit these planned variants directly.
- Generation integration remains delayed by current policy.
- High-risk mutate-light seeds require extra review: A1go6jEd, Grn1P8J3, ZYjY8Zn3, blNZ7WEZ
- No API, submission, simulation, database, or runtime generation action was performed.
- Simulation is required after independent syntax and safety validation.
