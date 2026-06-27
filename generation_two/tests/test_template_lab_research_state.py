import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

from run_template_lab_full_system_dry_run import run_template_lab_full_system_dry_run  # noqa: E402
from template_lab_research_state import (  # noqa: E402
    REQUIRED_RISK_IDS,
    build_template_lab_research_state,
    render_research_state_todo,
    write_template_lab_research_state_outputs,
)


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return path


def _write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _paths(tmp_path: Path) -> dict[str, Path]:
    memory = tmp_path / "memory"
    return {
        "runtime_mode": memory / "runtime.json",
        "readiness_state": memory / "readiness.json",
        "dry_run_state": memory / "dry_run.json",
        "pending_reconciliation": memory / "pending_reconciliation.json",
        "pending_decisions": memory / "pending_decisions.json",
        "next_batch_registry": memory / "registry.json",
        "provenance_audit": memory / "provenance.jsonl",
        "collision_quarantine": memory / "quarantine.json",
        "trusted_index": memory / "trusted.json",
        "dashboard_json": memory / "dashboard.json",
        "global_results": memory / "global.csv",
        "template_leaderboard": memory / "template.csv",
        "field_leaderboard": memory / "field.csv",
        "transform_leaderboard": memory / "transform.csv",
        "llm_context": memory / "llm_context.json",
        "llm_recommendations": memory / "llm_recommendations.json",
        "evolution_state": memory / "evolution.json",
        "dedup_state": memory / "dedup.json",
        "next_batch_state": memory / "next_batch_state.json",
        "factor_family_index": memory / "factor_family.json",
        "similarity_audit": memory / "similarity.jsonl",
        "pending_decision_audit": memory / "pending_decision_audit.jsonl",
    }


def _fixture(tmp_path: Path) -> dict[str, Path]:
    paths = _paths(tmp_path)
    _write_json(paths["runtime_mode"], {"schema_version": "p11_v1", "mode": "development_no_simulation", "allow_worldquant_api": False, "allow_simulation_submit": False, "allow_simulation_poll": False, "allow_submit_alpha": False, "requires_explicit_live_unlock": True})
    _write_json(paths["readiness_state"], {"ready_for_local_system_development": True, "ready_for_future_live_simulation": False, "blocking_rows": [], "deferred_pending_rows": ["template_lab_next_batch_0010_000002"], "abandoned_pending_rows": ["template_lab_next_batch_0010_000003"], "runtime_safety": {"mode": "development_no_simulation", "submit_allowed": False, "poll_allowed": False, "worldquant_api_allowed": False, "submit_alpha_allowed": False}, "future_live_blocking_reasons": ["runtime_mode_not_live_simulation_unlocked"]})
    _write_json(paths["dry_run_state"], {"dry_run_completed": True, "live_api_called": False, "simulation_submit_poll_called": False, "submit_alpha_called": False})
    _write_json(paths["pending_reconciliation"], {"unresolved_queue_ids": ["template_lab_next_batch_0010_000002", "template_lab_next_batch_0010_000003"], "active_pending_after_reconciliation": ["template_lab_next_batch_0010_000002", "template_lab_next_batch_0010_000003"]})
    _write_json(paths["pending_decisions"], {"valid": True, "decisions_applied": 2, "deferred_pending_rows": ["template_lab_next_batch_0010_000002"], "abandoned_pending_rows": ["template_lab_next_batch_0010_000003"], "manual_review_later_rows": [], "still_blocking_queue_ids": []})
    _write_json(paths["next_batch_registry"], {"latest_batch_id": "next_batch_0014", "active_pending_queue_ids_after_reconciliation": ["template_lab_next_batch_0010_000002"], "recommended_poll_commands": ["poll"], "batches": [{"batch_id": "next_batch_0014", "selected_candidates": 3, "status": "created"}]})
    _write_jsonl(paths["provenance_audit"], [{"queue_id": "q1", "trusted_for_dashboard": True, "expression_hash": "e1"}, {"queue_id": "q2", "trusted_for_dashboard": False, "expression_hash": "e2"}])
    _write_json(paths["collision_quarantine"], {"contaminated_queue_ids": ["q2"], "trusted_recovered_queue_ids": ["q3"], "contaminated_expression_hashes": ["e2"]})
    _write_json(paths["trusted_index"], {"trusted_expression_hashes": ["e1"], "untrusted_expression_hashes": ["e2"]})
    _write_json(paths["dashboard_json"], {"executive_summary": {"total_unique_queue_ids_observed": 4, "simulation_successes": 1, "quality_reject_count": 1, "submit_review_count": 1, "unknown_review_count": 1, "best_sharpe": 0.8, "best_fitness": 0.4}, "risk_hygiene": {"rows_with_alpha_id_but_missing_metrics": 1}})
    _write_csv(paths["global_results"], [{"queue_id": "q1", "normalized_status": "simulation_succeeded", "sharpe": "0.8", "fitness": "0.4"}, {"queue_id": "q2", "normalized_status": "quality_reject", "sharpe": "-0.2", "fitness": "-0.1"}])
    _write_csv(paths["template_leaderboard"], [{"template_id": "tpl1", "score": "1"}])
    _write_csv(paths["field_leaderboard"], [{"field_family": "analyst_revision", "score": "1"}])
    _write_csv(paths["transform_leaderboard"], [{"transform": "ts_rank", "score": "1"}])
    _write_json(paths["llm_context"], {"source_dashboard_path": "dashboard", "global_results_rows": 2})
    _write_json(paths["llm_recommendations"], {"metadata": {"source": "manual_llm_response"}, "recommendations": {"template_actions": [1], "field_actions": [1, 2], "transform_actions": [1], "candidate_template_ideas": [1, 2, 3]}})
    _write_json(paths["evolution_state"], {"evolved_candidates": 8, "source": "manual_llm_response"})
    _write_json(paths["dedup_state"], {"input_candidates": 8, "kept_candidates": 5, "removed_candidates": 3})
    _write_json(paths["next_batch_state"], {"batch_id": "next_batch_0014", "selected_candidates": 3})
    _write_json(paths["factor_family_index"], {"family_count": 4, "top_family": "family_a"})
    _write_jsonl(paths["similarity_audit"], [{"candidate_id": "c1"}])
    _write_jsonl(paths["pending_decision_audit"], [{"queue_id": "template_lab_next_batch_0010_000002"}])
    return paths


def test_builds_research_state_with_all_major_sections(tmp_path):
    paths = _fixture(tmp_path)

    state = build_template_lab_research_state(paths=paths, generated_at="2026-05-27T00:00:00+00:00")

    assert state["schema_version"] == "p12_v1"
    for key in (
        "runtime_safety",
        "system_readiness",
        "pending_state",
        "provenance_state",
        "simulation_evidence_summary",
        "quality_gate_summary",
        "template_feedback_summary",
        "llm_context_summary",
        "llm_recommendation_summary",
        "evolution_summary",
        "dedup_summary",
        "next_batch_summary",
        "factor_family_summary",
        "risk_register",
        "open_issues",
        "safety_confirmations",
    ):
        assert key in state


def test_handles_missing_optional_inputs_without_crash(tmp_path):
    paths = _paths(tmp_path)
    _write_json(paths["runtime_mode"], {"mode": "development_no_simulation"})

    state = build_template_lab_research_state(paths=paths)

    assert "readiness_state" in state["missing_inputs"]
    assert state["runtime_safety"]["runtime_mode"] == "development_no_simulation"


def test_runtime_safety_reports_development_no_simulation(tmp_path):
    state = build_template_lab_research_state(paths=_fixture(tmp_path))

    safety = state["runtime_safety"]
    assert safety["runtime_mode"] == "development_no_simulation"
    assert safety["submit_allowed"] is False
    assert safety["worldquant_api_allowed"] is False


def test_pending_decisions_and_quarantine_are_reported(tmp_path):
    state = build_template_lab_research_state(paths=_fixture(tmp_path))

    assert state["pending_state"]["deferred_pending_rows"] == ["template_lab_next_batch_0010_000002"]
    assert state["pending_state"]["abandoned_pending_rows"] == ["template_lab_next_batch_0010_000003"]
    assert state["provenance_state"]["contaminated_queue_ids"] == ["q2"]
    assert state["provenance_state"]["trusted_recovered_queue_ids"] == ["q3"]


def test_llm_source_next_batch_risks_and_todo(tmp_path):
    state = build_template_lab_research_state(paths=_fixture(tmp_path))

    assert state["llm_recommendation_summary"]["current_recommendation_source"] == "manual_llm_response"
    assert state["next_batch_summary"]["selected_candidates"] == 3
    risk_ids = {row["risk_id"] for row in state["risk_register"]}
    assert set(REQUIRED_RISK_IDS).issubset(risk_ids)
    todo = render_research_state_todo(state)
    for item in ("P13 Unified Field Family Classifier", "P14 Memory-Aware Generation Policy", "P15 Local-only Orchestrator Dashboard", "P16 Live Simulation Unlock Checklist"):
        assert item in todo


def test_outputs_and_safety_confirmations(tmp_path):
    state = build_template_lab_research_state(paths=_fixture(tmp_path))
    outputs = write_template_lab_research_state_outputs(
        state,
        out_json=tmp_path / "state.json",
        out_summary_json=tmp_path / "summary.json",
        out_md=tmp_path / "report.md",
        out_todo=tmp_path / "todo.md",
    )

    assert Path(outputs["json"]).exists()
    assert Path(outputs["summary_json"]).exists()
    assert "Template Lab Unified Research State Report" in Path(outputs["markdown"]).read_text(encoding="utf-8")
    safety = state["safety_confirmations"]
    assert safety["worldquant_api_called"] is False
    assert safety["llm_called"] is False
    assert safety["simulation_submit_called"] is False
    assert safety["simulation_poll_called"] is False
    assert safety["submit_alpha_called"] is False


def test_full_system_dry_run_includes_p12_step(tmp_path):
    calls: list[str] = []

    def fake_runner(command, *, cwd):
        joined = " ".join(command)
        calls.append(joined)
        assert "execute-submit" not in joined
        assert "execute-poll" not in joined
        assert "execute-llm" not in joined
        return {"returncode": 0, "stdout": "", "stderr": ""}

    result = run_template_lab_full_system_dry_run(
        runtime_mode_path=tmp_path / "runtime.json",
        manual_response_file=tmp_path / "missing.json",
        registry_path=tmp_path / "registry.json",
        out_state=tmp_path / "dry_state.json",
        out_report=tmp_path / "dry_report.md",
        runner=fake_runner,
    )

    assert result["dry_run_completed"] is True
    assert any("build_template_lab_research_state_report.py" in call for call in calls)
    assert result["live_api_called"] is False
    assert result["submit_alpha_called"] is False
