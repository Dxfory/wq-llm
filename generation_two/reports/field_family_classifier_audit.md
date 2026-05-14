# Field Family Classifier Audit

## Counts

- total_records_scanned: 293
- records_with_old_unknown_family: 221
- records_reclassified_from_unknown_to_known: 212
- remaining_unknown: 9
- records_with_after_unknown_family: 43
- unique_candidate_fields: 127

## Input Status

- combo_candidates: ok, records=17
- elite_pool: ok, records=13
- family_memory: ok, records=13
- quality: ok, records=202
- research_report: ok, records=1

## Family Distribution Before

- actual/value/fundamental actual: 5
- analyst forecast: 3
- analyst normal forecast: 7
- analyst quarterly forecast: 25
- analyst yearly forecast: 7
- model/qes score: 18
- quality/profitability: 7
- unknown: 221

## Family Distribution After

- actual_value_fundamental: 21
- analyst_balance_sheet_forecast: 2
- analyst_normal_forecast: 34
- analyst_quarterly_forecast: 31
- analyst_yearly_forecast: 18
- annual_fundamental: 37
- earnings_surprise: 24
- esg_policy: 5
- financial_strength: 3
- innovation_score: 12
- model_qes_score: 58
- quality_profitability: 3
- risk_credit_score: 2
- unknown: 43

## Source Summaries

- combo_candidates: scanned=17, old_unknown=6, reclassified=6, remaining_unknown=0
- elite_pool: scanned=13, old_unknown=2, reclassified=2, remaining_unknown=0
- family_memory: scanned=13, old_unknown=2, reclassified=0, remaining_unknown=2
- quality: scanned=202, old_unknown=202, reclassified=200, remaining_unknown=2
- research_report: scanned=48, old_unknown=9, reclassified=4, remaining_unknown=5

## Reclassified Examples

- combo_candidates:4 unknown -> model_qes_score fields=mdl219_1_actrtn36m, mdl219_1_chgollev
- combo_candidates:6 unknown -> esg_policy fields=anti_pollution_policy_industry_percentile
- combo_candidates:12 unknown -> model_qes_score fields=mdl140_qes_sinc_sensitivity
- combo_candidates:13 unknown -> model_qes_score fields=mdl140_qes_sinc_comp
- combo_candidates:16 unknown -> annual_fundamental fields=fnd44_factor_benford, fnd44_probability_restatement
- combo_candidates:17 unknown -> model_qes_score fields=mdl140_qes_sinc_comp
- elite_pool:7 unknown -> model_qes_score fields=mdl219_1_actrtn36m, mdl219_1_chgollev
- elite_pool:8 unknown -> esg_policy fields=anti_pollution_policy_industry_percentile
- quality:1 unknown -> earnings_surprise fields=anl10_cpsfq2_pred_surps_v1_2352
- quality:2 unknown -> analyst_yearly_forecast fields=anl10_cpsfy2_smart_ests_v2_2359

## Remaining Unknown Examples

- family_memory:7 fields=none
- family_memory:8 fields=none
- quality:68 fields=community_corr_weighted_score
- quality:100 fields=broken_expression
- research_report:27 fields=none
- research_report:28 fields=none
- research_report:36 fields=none
- research_report:37 fields=none
- research_report:48 fields=none

## Recommended Actions

- Refresh upstream sidecar labels in a separate explicit task before using them for policy decisions.
- Review remaining_unknown_examples and add only evidence-backed classifier patterns if needed.
- Improve upstream sidecar records to keep expression, template, or fields when possible.
- Keep this audit sidecar-only; do not connect it to generation behavior.
