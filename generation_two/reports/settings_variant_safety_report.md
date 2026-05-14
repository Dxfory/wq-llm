# Settings Variant Safety Report

## Counts

- total_records_read: 20
- safe_to_test_later_count: 14
- manual_review_count: 4
- blocked_count: 2

## Blocked Reasons Distribution

- forbidden_operator:quantile: 2

## Manual Review Reasons

- model_qes_heavy_expression: 4

## Risk Warnings

- Generation policy is blocked; validated safe records are still for later manual testing only.
- Research state has blocking issues; do not automate a settings run.
- Validator writes only safe_to_test_later records and performs no API/submission/simulation action.

## Reminder

- Do not submit automatically. This validator does not call the WorldQuant API, submit, simulate, or modify runtime generation behavior.

## Recommended Next Step

- Manually review safe_to_test_later records, then run only a tiny controlled test batch outside this validator after explicit approval.
