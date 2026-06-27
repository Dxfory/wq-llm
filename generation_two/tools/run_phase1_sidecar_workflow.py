"""Build a guarded Phase 1 sidecar workflow plan.

The planner implements automation A+C:
- A: staged sidecar workflow for the agreed Phase 1 landing plan.
- C: execution guard evaluation for every stage.

It only writes plan artifacts. It does not execute tests, simulations,
submissions, API calls, or database writes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from phase1_sidecar_guard import (
    evaluate_stage_manifest,
    generated_at,
)


def _stage_manifests() -> list[dict[str, Any]]:
    return [
        {
            "stage": "semantic_validator",
            "goal": "Add a semantic alpha validator that rejects malformed numeric/boolean usage and unsafe planned candidates before simulation.",
            "sidecar_only": True,
            "allow_api_calls": False,
            "allow_db_writes": False,
            "touches_runtime_generation": False,
            "auto_execute": False,
            "auto_submit_allowed": False,
            "auto_simulate_allowed": False,
            "planned_paths": [
                "generation_two/core/semantic_alpha_validator.py",
                "generation_two/tools/validate_semantic_alpha_candidates.py",
                "generation_two/tests/test_semantic_alpha_validator.py",
                "generation_two/memory/semantic_alpha_validation_results.jsonl",
                "generation_two/reports/semantic_alpha_validation_summary.md",
            ],
            "commands": [
                "python -m pytest generation_two/tests/test_semantic_alpha_validator.py -q",
                "python -m compileall generation_two/core generation_two/tools generation_two/tests",
            ],
            "expected_artifacts": [
                "generation_two/memory/semantic_alpha_validation_results.jsonl",
                "generation_two/reports/semantic_alpha_validation_summary.md",
            ],
        },
        {
            "stage": "new_candidate_pool",
            "goal": "Build a small planned-only candidate pool from validated evidence, without submitting or simulating automatically.",
            "sidecar_only": True,
            "allow_api_calls": False,
            "allow_db_writes": False,
            "touches_runtime_generation": False,
            "auto_execute": False,
            "auto_submit_allowed": False,
            "auto_simulate_allowed": False,
            "planned_paths": [
                "generation_two/tools/build_new_candidate_pool.py",
                "generation_two/tests/test_build_new_candidate_pool.py",
                "generation_two/memory/new_candidate_pool.jsonl",
                "generation_two/reports/new_candidate_pool_summary.md",
            ],
            "commands": [
                "python -m pytest generation_two/tests/test_build_new_candidate_pool.py -q",
                "python -m compileall generation_two/tools generation_two/tests",
            ],
            "expected_artifacts": [
                "generation_two/memory/new_candidate_pool.jsonl",
                "generation_two/reports/new_candidate_pool_summary.md",
            ],
        },
        {
            "stage": "field_family_label_refresh",
            "goal": "Refresh sidecar field-family labels using the unified classifier output, while leaving generation behavior unchanged.",
            "sidecar_only": True,
            "allow_api_calls": False,
            "allow_db_writes": False,
            "touches_runtime_generation": False,
            "auto_execute": False,
            "auto_submit_allowed": False,
            "auto_simulate_allowed": False,
            "planned_paths": [
                "generation_two/tools/refresh_field_family_labels.py",
                "generation_two/tests/test_refresh_field_family_labels.py",
                "generation_two/memory/field_family_label_refresh.jsonl",
                "generation_two/reports/field_family_label_refresh_summary.md",
            ],
            "commands": [
                "python -m pytest generation_two/tests/test_refresh_field_family_labels.py -q",
                "python -m compileall generation_two/tools generation_two/tests",
            ],
            "expected_artifacts": [
                "generation_two/memory/field_family_label_refresh.jsonl",
                "generation_two/reports/field_family_label_refresh_summary.md",
            ],
        },
        {
            "stage": "headless_result_import",
            "goal": "Normalize controlled/headless result JSONL into sidecar memory, skipping dry-run and malformed rows.",
            "sidecar_only": True,
            "allow_api_calls": False,
            "allow_db_writes": False,
            "touches_runtime_generation": False,
            "auto_execute": False,
            "auto_submit_allowed": False,
            "auto_simulate_allowed": False,
            "planned_paths": [
                "generation_two/tools/import_headless_simulation_results.py",
                "generation_two/tests/test_import_headless_simulation_results.py",
                "generation_two/memory/headless_simulation_results_normalized.jsonl",
                "generation_two/reports/headless_simulation_import_summary.md",
            ],
            "commands": [
                "python -m pytest generation_two/tests/test_import_headless_simulation_results.py -q",
                "python -m compileall generation_two/tools generation_two/tests",
            ],
            "expected_artifacts": [
                "generation_two/memory/headless_simulation_results_normalized.jsonl",
                "generation_two/reports/headless_simulation_import_summary.md",
            ],
        },
        {
            "stage": "research_state_policy_rerun",
            "goal": "Rebuild unified research-state and generation-policy sidecars after the preceding planned-only artifacts exist.",
            "sidecar_only": True,
            "allow_api_calls": False,
            "allow_db_writes": False,
            "touches_runtime_generation": False,
            "auto_execute": False,
            "auto_submit_allowed": False,
            "auto_simulate_allowed": False,
            "planned_paths": [
                "generation_two/tools/build_research_state_report.py",
                "generation_two/tests/test_build_research_state_report.py",
                "generation_two/tools/build_generation_policy.py",
                "generation_two/tests/test_build_generation_policy.py",
                "generation_two/reports/research_state_report.json",
                "generation_two/reports/research_state_summary.md",
                "generation_two/memory/generation_policy.json",
            ],
            "commands": [
                "python -m pytest generation_two/tests/test_build_research_state_report.py generation_two/tests/test_build_generation_policy.py -q",
                "python -m compileall generation_two/tools generation_two/tests",
            ],
            "expected_artifacts": [
                "generation_two/reports/research_state_report.json",
                "generation_two/reports/research_state_summary.md",
                "generation_two/memory/generation_policy.json",
            ],
        },
    ]


def build_workflow_plan(stage_filter: str | None = None, seed: int | None = None) -> dict[str, Any]:
    stages = _stage_manifests()
    if stage_filter:
        stages = [stage for stage in stages if stage["stage"] == stage_filter]

    planned_stages: list[dict[str, Any]] = []
    for stage in stages:
        guard = evaluate_stage_manifest(stage, seed=seed)
        stage_plan = dict(stage)
        stage_plan["guard"] = guard
        planned_stages.append(stage_plan)

    blocked_stage_names = [
        stage["stage"] for stage in planned_stages if stage["guard"]["status"] != "pass"
    ]
    return {
        "generated_at": generated_at(seed),
        "workflow_status": "blocked" if blocked_stage_names else "ready_for_task_by_task_execution",
        "execution_mode": "planned_only",
        "automation_components": ["A: staged sidecar workflow", "C: execution guard"],
        "does_not_execute_commands": True,
        "blocked_stages": blocked_stage_names,
        "stages": planned_stages,
        "next_rule": "Implement exactly one stage at a time and re-run the guard before editing.",
    }


def render_markdown(plan: dict[str, Any]) -> str:
    lines = [
        "# Phase 1 Sidecar Workflow Plan",
        "",
        f"- generated_at: {plan['generated_at']}",
        f"- workflow_status: {plan['workflow_status']}",
        f"- execution_mode: {plan['execution_mode']}",
        "- No commands are executed by this planner.",
        "",
        "## Stages",
    ]

    for stage in plan["stages"]:
        guard = stage["guard"]
        lines.extend(
            [
                f"### {stage['stage']}",
                f"- guard_status: {guard['status']}",
                f"- goal: {stage['goal']}",
                f"- sidecar_only: {stage['sidecar_only']}",
                f"- auto_execute: {stage['auto_execute']}",
                f"- auto_submit_allowed: {stage['auto_submit_allowed']}",
                f"- auto_simulate_allowed: {stage['auto_simulate_allowed']}",
                "- planned_paths:",
            ]
        )
        lines.extend(f"  - {path}" for path in stage["planned_paths"])
        lines.append("- planned_validation_commands:")
        lines.extend(f"  - {command}" for command in stage["commands"])
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a guarded Phase 1 sidecar workflow plan.")
    parser.add_argument("--stage", help="Optional stage name to plan.")
    parser.add_argument(
        "--out",
        default="generation_two/memory/phase1_sidecar_workflow_plan.json",
        help="JSON plan output path.",
    )
    parser.add_argument(
        "--summary-out",
        default="docs/superpowers/plans/phase1_sidecar_workflow_plan.md",
        help="Markdown plan output path.",
    )
    parser.add_argument("--seed", type=int, help="Deterministic timestamp seed.")
    args = parser.parse_args(argv)

    plan = build_workflow_plan(stage_filter=args.stage, seed=args.seed)
    _atomic_write_text(Path(args.out), json.dumps(plan, indent=2, sort_keys=True) + "\n")
    _atomic_write_text(Path(args.summary_out), render_markdown(plan))
    print(f"workflow_status={plan['workflow_status']} stages={len(plan['stages'])}")
    return 0 if plan["workflow_status"] != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
