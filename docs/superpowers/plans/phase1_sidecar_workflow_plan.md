# Phase 1 Sidecar Workflow Plan

- generated_at: 2026-06-25T13:20:54Z
- workflow_status: ready_for_task_by_task_execution
- execution_mode: planned_only
- No commands are executed by this planner.

## Stages
### semantic_validator
- guard_status: pass
- goal: Add a semantic alpha validator that rejects malformed numeric/boolean usage and unsafe planned candidates before simulation.
- sidecar_only: True
- auto_execute: False
- auto_submit_allowed: False
- auto_simulate_allowed: False
- planned_paths:
  - generation_two/core/semantic_alpha_validator.py
  - generation_two/tools/validate_semantic_alpha_candidates.py
  - generation_two/tests/test_semantic_alpha_validator.py
  - generation_two/memory/semantic_alpha_validation_results.jsonl
  - generation_two/reports/semantic_alpha_validation_summary.md
- planned_validation_commands:
  - python -m pytest generation_two/tests/test_semantic_alpha_validator.py -q
  - python -m compileall generation_two/core generation_two/tools generation_two/tests

### new_candidate_pool
- guard_status: pass
- goal: Build a small planned-only candidate pool from validated evidence, without submitting or simulating automatically.
- sidecar_only: True
- auto_execute: False
- auto_submit_allowed: False
- auto_simulate_allowed: False
- planned_paths:
  - generation_two/tools/build_new_candidate_pool.py
  - generation_two/tests/test_build_new_candidate_pool.py
  - generation_two/memory/new_candidate_pool.jsonl
  - generation_two/reports/new_candidate_pool_summary.md
- planned_validation_commands:
  - python -m pytest generation_two/tests/test_build_new_candidate_pool.py -q
  - python -m compileall generation_two/tools generation_two/tests

### field_family_label_refresh
- guard_status: pass
- goal: Refresh sidecar field-family labels using the unified classifier output, while leaving generation behavior unchanged.
- sidecar_only: True
- auto_execute: False
- auto_submit_allowed: False
- auto_simulate_allowed: False
- planned_paths:
  - generation_two/tools/refresh_field_family_labels.py
  - generation_two/tests/test_refresh_field_family_labels.py
  - generation_two/memory/field_family_label_refresh.jsonl
  - generation_two/reports/field_family_label_refresh_summary.md
- planned_validation_commands:
  - python -m pytest generation_two/tests/test_refresh_field_family_labels.py -q
  - python -m compileall generation_two/tools generation_two/tests

### headless_result_import
- guard_status: pass
- goal: Normalize controlled/headless result JSONL into sidecar memory, skipping dry-run and malformed rows.
- sidecar_only: True
- auto_execute: False
- auto_submit_allowed: False
- auto_simulate_allowed: False
- planned_paths:
  - generation_two/tools/import_headless_simulation_results.py
  - generation_two/tests/test_import_headless_simulation_results.py
  - generation_two/memory/headless_simulation_results_normalized.jsonl
  - generation_two/reports/headless_simulation_import_summary.md
- planned_validation_commands:
  - python -m pytest generation_two/tests/test_import_headless_simulation_results.py -q
  - python -m compileall generation_two/tools generation_two/tests

### research_state_policy_rerun
- guard_status: pass
- goal: Rebuild unified research-state and generation-policy sidecars after the preceding planned-only artifacts exist.
- sidecar_only: True
- auto_execute: False
- auto_submit_allowed: False
- auto_simulate_allowed: False
- planned_paths:
  - generation_two/tools/build_research_state_report.py
  - generation_two/tests/test_build_research_state_report.py
  - generation_two/tools/build_generation_policy.py
  - generation_two/tests/test_build_generation_policy.py
  - generation_two/reports/research_state_report.json
  - generation_two/reports/research_state_summary.md
  - generation_two/memory/generation_policy.json
- planned_validation_commands:
  - python -m pytest generation_two/tests/test_build_research_state_report.py generation_two/tests/test_build_generation_policy.py -q
  - python -m compileall generation_two/tools generation_two/tests
