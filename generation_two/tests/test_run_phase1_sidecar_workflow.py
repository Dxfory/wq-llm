import json
import subprocess
import sys
from pathlib import Path

from generation_two.tools.run_phase1_sidecar_workflow import build_workflow_plan


def test_default_workflow_contains_phase1_a_plus_c_stages():
    plan = build_workflow_plan(seed=11)

    assert plan["workflow_status"] == "ready_for_task_by_task_execution"
    assert plan["generated_at"] == "1970-01-01T00:00:11Z"
    assert [stage["stage"] for stage in plan["stages"]] == [
        "semantic_validator",
        "new_candidate_pool",
        "field_family_label_refresh",
        "headless_result_import",
        "research_state_policy_rerun",
    ]
    assert plan["execution_mode"] == "planned_only"
    assert plan["automation_components"] == ["A: staged sidecar workflow", "C: execution guard"]


def test_every_workflow_stage_is_sidecar_only_and_guard_passed():
    plan = build_workflow_plan(seed=3)

    for stage in plan["stages"]:
        assert stage["sidecar_only"] is True
        assert stage["allow_api_calls"] is False
        assert stage["allow_db_writes"] is False
        assert stage["touches_runtime_generation"] is False
        assert stage["guard"]["status"] == "pass"
        assert stage["auto_execute"] is False
        assert stage["auto_submit_allowed"] is False
        assert stage["auto_simulate_allowed"] is False


def test_stage_filter_returns_single_stage_without_changing_safety_contract():
    plan = build_workflow_plan(stage_filter="new_candidate_pool", seed=5)

    assert plan["workflow_status"] == "ready_for_task_by_task_execution"
    assert len(plan["stages"]) == 1
    stage = plan["stages"][0]
    assert stage["stage"] == "new_candidate_pool"
    assert stage["sidecar_only"] is True
    assert stage["guard"]["status"] == "pass"


def test_workflow_cli_writes_plan_files(tmp_path):
    json_out = tmp_path / "phase1_plan.json"
    md_out = tmp_path / "phase1_plan.md"

    completed = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/run_phase1_sidecar_workflow.py",
            "--out",
            str(json_out),
            "--summary-out",
            str(md_out),
            "--seed",
            "13",
        ],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        capture_output=True,
        check=True,
    )

    assert "workflow_status=ready_for_task_by_task_execution" in completed.stdout
    plan = json.loads(json_out.read_text(encoding="utf-8"))
    summary = md_out.read_text(encoding="utf-8")
    assert plan["generated_at"] == "1970-01-01T00:00:13Z"
    assert plan["workflow_status"] == "ready_for_task_by_task_execution"
    assert "# Phase 1 Sidecar Workflow Plan" in summary
    assert "semantic_validator" in summary
    assert "No commands are executed by this planner." in summary
