# Settings Variant Manual Simulation Queue

## Counts

- queue_count: 14
- skipped_count: 0
- total_records_read: 14
- max_items: 14

## Alpha IDs

- 3qEQrO3N
- 78xkVgv2
- GrnAwppQ
- P0namAqL
- Vk2rEXAA
- WjNQmjPd
- xAeAjYkg

## Proposed Settings Distribution

- neutralization=MARKET; decay=4; truncation=0.03: 1
- neutralization=MARKET; decay=5; truncation=0.05: 2
- neutralization=MARKET; decay=8; truncation=0.03: 2
- neutralization=SECTOR; decay=10; truncation=0.01: 3
- neutralization=SECTOR; decay=10; truncation=0.03: 1
- neutralization=SECTOR; decay=5; truncation=0.01: 1
- neutralization=SECTOR; decay=8; truncation=0.01: 2
- neutralization=STATISTICAL; decay=10; truncation=0.01: 1
- neutralization=STATISTICAL; decay=10; truncation=0.05: 1

## Skipped Reasons

- None.

## Risk Warnings

- Generation policy is blocked; this queue remains manual-only.
- No WorldQuant API, submission, simulation, database, or generation runtime action is performed.
- Research state has blocking issues; do not automate simulation from this queue.

## Manual Checklist Before Simulation

- Review each queued expression and proposed_settings manually.
- Confirm this queue was generated from safety_validation_status=safe_to_test_later records.
- Confirm auto_submit_allowed=false and auto_simulate_allowed=false for every item.
- Run only a tiny manual batch after explicit approval; compare each variant with its original alpha.

## Do Not Auto-Submit

- Do not auto-submit or auto-simulate this queue. This file is a manual review queue only.
