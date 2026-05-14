# Settings Variant Run Plan Summary

## Counts

- selected_variant_count: 20
- skipped_count: 128
- eligible_candidate_count: 128
- max_variants: 20
- max_per_alpha: 2

## Priority Distribution

- high: 20

## Top Selection Reasons

- high_turnover: 6
- low_fitness: 20
- low_sharpe: 20
- low_subuniverse: 2
- weight_concentration: 10

## Skipped Reasons

- not_selected_due_to_batch_limits: 108
- priority_not_high_or_medium: 12
- quality_score_extremely_low: 8

## Risk Warnings

- A-B hybrids are planning-only; do not submit them directly
- Do not create generation_policy.json in Step 9
- Do not enable full evolutionary generation yet
- Do not run all settings variants at once
- Do not submit A-B hybrid plans directly
- Field family audit has remaining unknowns; keep as a mild warning and rerun Step 11 policy.
- Generation policy is blocked; keep this as a planning-only settings experiment.
- No WorldQuant API, submission, simulation, database, or generation runtime action is performed.
- Reduce unknown field family until classifier coverage improves
- Research state has blocking issues; do not scale beyond a small manual settings experiment.
- Settings plans exist; run only a small selected experiment, not the full plan
- Severe failure labels are frequent; fix safety issues before scaling
- Structural diversity is not real self-correlation

## Planning Only

- This file is a manual experiment plan only; it does not call the WorldQuant API, submit alphas, or simulate variants.
- Each selected record has safety_status=planned_only and do_not_submit_directly=true.

## Next Manual Validation Steps

- Review each selected expression and proposed_settings before any manual run.
- Confirm no selected record has severe feedback or malformed expression warnings.
- Run only the selected small batch; do not run the full settings_evolution_plan.jsonl.
- Compare each settings variant against its original alpha before promotion.
