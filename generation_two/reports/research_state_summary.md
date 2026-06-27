# Research State Summary

## Overall status

- Blocked

## Input file status

- ab_hybrids: ok, records=76
- ab_pairs: ok, records=19
- combo_candidates: ok, records=17
- correlation_proxy: ok, records=1
- elite_pool: ok, records=13
- family_memory: ok, records=13
- feedback: ok, records=615
- field_family_audit: ok, records=1
- field_family_label_refresh: ok, records=4
- headless_results: ok, records=10
- new_candidate_pool: ok, records=4
- pattern: ok, records=1
- quality: ok, records=202
- quantml_adapter: ok, records=1
- sa_report: ok, records=1
- seed_diversity: ok, records=13
- semantic_validation: ok, records=20
- settings_evidence: ok, records=1
- settings_plan: ok, records=148

## Input file counts

- total_inputs: 19
- read_inputs: 19
- missing_inputs: 0
- empty_inputs: 0
- malformed_inputs: 0
- malformed_lines: 0
- skipped_lines: 0

## Key sidecar metrics

- elite_seed_count: 13
- family_count: 13
- ab_pair_count: 19
- ab_hybrid_candidate_count: 76
- feedback_count: 615
- ra_quality_count: 202
- settings_plan_count: 148
- combo_candidate_count: 17
- field_family_old_unknown_count: 221
- field_family_reclassified_count: 212
- field_family_remaining_unknown_count: 9
- sa_readiness_status: ready

## Field Family Audit

- audit_status: ok
- old_unknown_count: 221
- reclassified_count: 212
- remaining_unknown_count: 9
- unknown_family_risk_improved: yes
- step11_should_rerun: yes
- warning: remaining unknown families should be reviewed, but are not a hard blocker by themselves.

## Settings Variant Evidence

- evidence_status: ok
- verdict: mostly_unsuccessful
- experiment_status: weak
- improved_ratio: 0.083333
- completed_rows: 12
- improved_count: 1

### Settings Variant Keep Patterns

- decay=5; neutralization=SECTOR; pasteurization=Off; truncation=0.01: weak_single_variant

### Settings Variant Invalid Fields

- fnd44_cashflow_accruals
- recommended_next_action: correlation_proxy_or_seed_quality_improvement

## Correlation Proxy

- proxy_status: ok
- total_seeds_analyzed: 13
- duplicate_count: 0
- near_duplicate_count: 1
- diversity_verdict: diverse_enough_for_analysis
- recommended_next_action: seed_quality_improvement
- step12_recommendation: not_recommended; zero keep_core_seed recommendations.
- note: structural duplication is not the primary blocker.

### Correlation Proxy Invalid Fields

- fnd44_cashflow_accruals

## Seed Diversity Recommendations

- recommendation_status: ok
- total_recommendations: 13
- keep_core_seed_count: 0
- mutate_light_count: 6
- observe_only_count: 0
- avoid_settings_scale_count: 6
- reject_invalid_field_count: 1
- reject_weak_count: 0
- recommended_next_action: Seed Quality Improvement Planner

### Seed Diversity Action Distribution

- avoid_settings_scale: 6
- mutate_light: 6
- reject_invalid_field: 1

### Mutate Light Candidates

- A1go6jEd: mutate_light, quality_score=0.91233, sharpe=0.83
- ZYjY8Zn3: mutate_light, quality_score=0.55503, sharpe=0.55
- 58aPm9en: mutate_light, quality_score=0.53592, sharpe=0.52
- 1Yob19gz: mutate_light, quality_score=0.4681, sharpe=0.45
- Grn1P8J3: mutate_light, quality_score=0.44744, sharpe=0.45
- blNZ7WEZ: mutate_light, quality_score=0.42338, sharpe=0.43

### Avoid Settings Scale Candidates

- 78xkVgv2: avoid_settings_scale, quality_score=0.61918, sharpe=0.61
- xAeAjYkg: avoid_settings_scale, quality_score=0.61091, sharpe=0.6
- GrnAwppQ: avoid_settings_scale, quality_score=0.59326, sharpe=0.58
- 3qEQrO3N: avoid_settings_scale, quality_score=0.52051, sharpe=0.51
- P0namAqL: avoid_settings_scale, quality_score=0.42906, sharpe=0.44
- WjNQmjPd: avoid_settings_scale, quality_score=0.40434, sharpe=0.4

### Seed Diversity Invalid Fields

- fnd44_cashflow_accruals

## Phase 1 Sidecar Evidence

- evidence_status: ok
- ready_for_generation_integration: no
- semantic_total: 20
- semantic_pass: 4
- semantic_review: 12
- semantic_blocked: 4
- new_candidate_count: 4
- new_candidate_auto_flags: 0
- field_refresh_changed: 0
- field_refresh_unknown_fields: 0
- headless_total: 10
- headless_successful: 0
- headless_rejected: 6
- headless_timeout: 4
- headless_unknown: 6

### Phase 1 Blocking Reasons

- headless import contains no successful normalized results
- new candidate pool is below the first controlled-integration minimum of 10
- semantic validation has more review candidates than pass candidates
- semantic validator blocked 4 candidate(s)

## QuantML Template Adapter

- adapter_status: ok
- prototype_count: 6
- external_field_count: 4367
- adapted_candidate_count: 60
- high_priority_candidate_count: 50
- sidecar_only: yes
- recommended_next_action: Manually or controlled-run a small 20-50 candidate batch, then feed results back into quality, policy, and field promotion memory.

### QuantML Slot Candidate Distribution

- ANALYST_EPS_FIELD: 20
- ASSETS_FIELD: 20
- EQUITY_FIELD: 20
- FCF_FIELD: 20
- PRICE_CLOSE_FIELD: 1
- PRICE_OPEN_FIELD: 1
- PROFIT_FIELD: 20
- SALES_FIELD: 20

### QuantML Top Candidates

- quantml_high_win_A_adapted_0001: template=quantml_high_win_A, priority_score=84.0, expression=rank(ts_rank(operating_income / equity, 126))
- quantml_high_win_A_adapted_0002: template=quantml_high_win_A, priority_score=84.0, expression=rank(ts_rank(earnings_per_share_estimate_count / book_value_per_share_min_guidance_qtr, 126))
- quantml_high_win_A_adapted_0003: template=quantml_high_win_A, priority_score=84.0, expression=rank(ts_rank(earnings_certainty_rank_derivative / book_value_per_share_2, 126))
- quantml_high_win_A_adapted_0004: template=quantml_high_win_A, priority_score=84.0, expression=rank(ts_rank(cashflow_efficiency_rank_derivative / book_value_per_share_reported_value, 126))
- quantml_high_win_A_adapted_0005: template=quantml_high_win_A, priority_score=84.0, expression=rank(ts_rank(earnings_per_share_average / max_shareholders_equity_guidance, 126))
- quantml_high_win_A_adapted_0006: template=quantml_high_win_A, priority_score=84.0, expression=rank(ts_rank(earnings_per_share_median_value / tangible_book_value_per_share_max_guidance, 126))
- quantml_high_win_A_adapted_0007: template=quantml_high_win_A, priority_score=84.0, expression=rank(ts_rank(earnings_per_share_maximum / max_tangible_book_value_per_share_guidance, 126))
- quantml_high_win_A_adapted_0008: template=quantml_high_win_A, priority_score=84.0, expression=rank(ts_rank(cashflow_per_share_max_guidance_quarterly / min_tangible_book_value_per_share_guidance_2, 126))
- quantml_high_win_A_adapted_0009: template=quantml_high_win_A, priority_score=84.0, expression=rank(ts_rank(earnings_per_share_minimum / shareholders_equity_max_guidance, 126))
- quantml_high_win_A_adapted_0010: template=quantml_high_win_A, priority_score=84.0, expression=rank(ts_rank(cashflow_per_share_min_guidance_quarterly / min_shareholders_equity_guidance, 126))

## What is working

- Elite seed pool has 13 sidecar seed records.
- SA readiness is ready for analysis-only preparation.
- A-B hybrid records remain planned-only with no resolved expressions.

## What is weak

- Reject count is 30 across scored RA records.
- Severe feedback labels appear 56 time(s).
- Generation integration should remain delayed.
- Settings variant evidence is weak and should not be scaled.

## Top recommended operators / patterns

- None identified.

## Operators / patterns to reduce

- None identified.

## Field families to increase / reduce

- Increase analyst quarterly forecast: elite/combo representation with acceptable evidence
- Increase model/qes score: elite/combo representation with acceptable evidence
- Increase actual/value/fundamental actual: elite/combo representation with acceptable evidence
- Increase analyst normal forecast: elite/combo representation with acceptable evidence
- Increase analyst yearly forecast: elite/combo representation with acceptable evidence
- Increase quality/profitability: elite/combo representation with acceptable evidence
- Increase analyst forecast: elite/combo representation with acceptable evidence
- Reduce unknown: unknown field family should not be promoted

## Failure label distribution

- high_turnover: 118
- low_fitness: 129
- low_sharpe: 129
- low_subuniverse: 74
- low_turnover: 16
- malformed_expression: 25
- runtime_timeout: 26
- submit_failed: 1
- unknown: 15
- unknown_operator: 4
- weight_concentration: 78

## Quality action distribution

- mutate_heavy: 2
- mutate_light: 35
- observe: 135
- reject: 30

## Settings plan priority distribution

- high: 40
- low: 12
- medium: 96

## SA readiness status

- ready
- Blocking: severe failure labels are too frequent

## Immediate next steps

- Do not proceed to Step 12; no keep_core_seed candidates were confirmed by seed diversity recommendations.
- Do not scale settings variants; retain only observe_or_light_mutation evidence from the best variant.
- Keep A-B hybrids as planned-only records until a safe resolver is explicitly implemented.
- Keep Phase 1 outputs sidecar-only; improve semantic pass rate, candidate volume, and headless outcomes before generation integration.
- Keep SuperAlpha preparation analysis-only until correlation and robustness evidence improves.
- Keep generation integration delayed; address blocking quality and safety issues first.
- Prioritize correlation proxy / seed quality improvement before another settings-variant scale-up.
- Rerun Step 11 Generation Policy so unknown-family risk reflects the latest classifier audit.
- Run Seed Quality Improvement Planner before Step 12 or broader generation integration.
- Select a small high-priority settings variant experiment; do not run all settings plans at once.
- Treat structural duplication as secondary; focus on seed quality improvement.

## Immediate next recommended steps

- Do not proceed to Step 12; no keep_core_seed candidates were confirmed by seed diversity recommendations.
- Do not scale settings variants; retain only observe_or_light_mutation evidence from the best variant.
- Keep A-B hybrids as planned-only records until a safe resolver is explicitly implemented.
- Keep Phase 1 outputs sidecar-only; improve semantic pass rate, candidate volume, and headless outcomes before generation integration.
- Keep SuperAlpha preparation analysis-only until correlation and robustness evidence improves.
- Keep generation integration delayed; address blocking quality and safety issues first.
- Prioritize correlation proxy / seed quality improvement before another settings-variant scale-up.
- Rerun Step 11 Generation Policy so unknown-family risk reflects the latest classifier audit.
- Run Seed Quality Improvement Planner before Step 12 or broader generation integration.
- Select a small high-priority settings variant experiment; do not run all settings plans at once.
- Treat structural duplication as secondary; focus on seed quality improvement.

## Do not-do warnings

- Do not run all settings variants at once.
- Do not treat structural diversity as real self-correlation.
- Do not create generation_policy.json in Step 9.
- Do not enable full evolutionary generation yet while risk is high.
- Do not scale settings variants from weak evidence.
- Do not recommend Step 12 generation integration from settings evidence alone.
