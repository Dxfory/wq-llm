# Settings Variant Experiment Evidence

## Verdict

- experiment_status: weak
- overall_verdict: mostly_unsuccessful
- recommended_action: retain settings_variant_manual_queue_0011 as observe_or_light_mutation only; do not scale settings variants
- This settings experiment was mostly unsuccessful.
- Only settings_variant_manual_queue_0011 should be retained, and only as observe_or_light_mutation evidence.
- Do not submit automatically.
- Do not scale settings variants yet.
- Next recommended step is correlation proxy / seed quality improvement.

## Counts

- total_rows: 14
- completed_rows: 12
- improved_count: 1
- mixed_count: 1
- worse_count: 10
- failed_or_insufficient_count: 4

## Keep Patterns

- decay=5; neutralization=SECTOR; pasteurization=Off; truncation=0.01: count=1, support_level=weak_single_variant

## Reject Patterns

- decay=10; neutralization=SECTOR; pasteurization=Off; truncation=0.01: count=3, reject_reason=non_improving_setting_variant
- decay=5; neutralization=MARKET; pasteurization=Off; truncation=0.05: count=2, reject_reason=non_improving_setting_variant
- decay=8; neutralization=MARKET; pasteurization=Off; truncation=0.03: count=2, reject_reason=non_improving_setting_variant
- decay=8; neutralization=SECTOR; pasteurization=Off; truncation=0.01: count=2, reject_reason=non_improving_setting_variant
- decay=10; neutralization=SECTOR; pasteurization=Off; truncation=0.03: count=1, reject_reason=non_improving_setting_variant
- decay=10; neutralization=STATISTICAL; pasteurization=Off; truncation=0.01: count=1, reject_reason=non_improving_setting_variant
- decay=10; neutralization=STATISTICAL; pasteurization=Off; truncation=0.05: count=1, reject_reason=non_improving_setting_variant
- decay=4; neutralization=MARKET; pasteurization=Off; truncation=0.03: count=1, reject_reason=non_improving_setting_variant

## Best Variants

- settings_variant_manual_queue_0011: alpha_id=WjNQmjPd, sharpe=0.51, fitness=0.15, action=observe_or_light_mutation

## Invalid Fields

- fnd44_cashflow_accruals: count=2, queues=settings_variant_manual_queue_0009, settings_variant_manual_queue_0010
