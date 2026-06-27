import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_pending_reconciliation import (  # noqa: E402
    build_system_readiness,
    write_system_readiness_outputs,
)


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return path


def _ready_paths(tmp_path: Path, *, active_pending: list[str] | None = None) -> dict[str, Path]:
    active = active_pending or []
    runtime = _write_json(
        tmp_path / "runtime.json",
        {
            "schema_version": "p11_v1",
            "mode": "development_no_simulation",
            "allow_worldquant_api": False,
            "allow_simulation_submit": False,
            "allow_simulation_poll": False,
            "allow_submit_alpha": False,
            "requires_explicit_live_unlock": True,
        },
    )
    pending = _write_json(
        tmp_path / "pending.json",
        {
            "schema_version": "p11b_v1",
            "active_pending_after_reconciliation": active,
            "worldquant_api_called": False,
            "simulation_submit_called": False,
            "simulation_poll_called": False,
            "submit_alpha_called": False,
        },
    )
    provenance = _write_jsonl(tmp_path / "provenance.jsonl", [{"queue_id": "q", "provenance_status": "trusted"}])
    registry = _write_json(tmp_path / "registry.json", {"latest_batch_id": "next_batch_0001", "batches": [{"batch_id": "next_batch_0001"}]})
    dry_run = _write_json(
        tmp_path / "dry_run.json",
        {
            "dry_run_completed": True,
            "live_api_called": False,
            "simulation_submit_poll_called": False,
            "submit_alpha_called": False,
        },
    )
    dashboard = _write_json(tmp_path / "dashboard.json", {"executive_summary": {"best_sharpe": 1.0}})
    trusted = _write_json(tmp_path / "trusted.json", {"trusted_queue_ids": ["q"], "untrusted_queue_ids": []})
    quarantine = _write_json(tmp_path / "quarantine.json", {"contaminated_queue_ids": [], "trusted_recovered_queue_ids": []})
    decisions = _write_json(
        tmp_path / "decisions_applied.json",
        {
            "valid": True,
            "deferred_pending_rows": active,
            "abandoned_pending_rows": [],
            "manual_review_later_rows": [],
            "still_blocking_queue_ids": [],
            "decisions": [
                {
                    "queue_id": queue_id,
                    "decision": "defer_until_live_simulation_resumes",
                    "allow_readiness_to_continue": True,
                    "treat_as_terminal_for_local_readiness": True,
                    "do_not_use_as_success_evidence": True,
                    "do_not_use_for_duplicate_exclusion": True,
                }
                for queue_id in active
            ],
        },
    )
    manual = _write_json(tmp_path / "manual.json", {"recommendations": []})
    return {
        "runtime": runtime,
        "pending": pending,
        "provenance": provenance,
        "registry": registry,
        "dry_run": dry_run,
        "dashboard": dashboard,
        "trusted": trusted,
        "quarantine": quarantine,
        "decisions": decisions,
        "manual": manual,
    }


def _build(paths: dict[str, Path]):
    return build_system_readiness(
        runtime_mode_path=paths["runtime"],
        pending_reconciliation_state_path=paths["pending"],
        provenance_audit_path=paths["provenance"],
        registry_path=paths["registry"],
        full_dry_run_state_path=paths["dry_run"],
        dashboard_state_path=paths["dashboard"],
        trusted_result_index_path=paths["trusted"],
        collision_quarantine_path=paths["quarantine"],
        pending_decisions_applied_path=paths["decisions"],
        llm_manual_response_path=paths["manual"],
        llm_validated_response_path=paths["manual"].with_name("missing_validated.json"),
        llm_response_template_path=paths["manual"].with_name("missing_template.json"),
        generated_at="2026-05-27T00:00:00+00:00",
    )


def test_system_readiness_true_when_all_local_gates_pass(tmp_path):
    paths = _ready_paths(tmp_path)

    state = _build(paths)

    assert state["readiness_dimensions"]["no_simulation_mode_active"] is True
    assert state["readiness_dimensions"]["submit_blocked"] is True
    assert state["readiness_dimensions"]["poll_blocked"] is True
    assert state["readiness_dimensions"]["submit_alpha_blocked"] is True
    assert state["readiness_dimensions"]["no_active_pending_after_reconciliation"] is True
    assert state["ready_for_local_system_development"] is True
    assert state["ready_for_future_live_simulation"] is False
    assert state["worldquant_api_called"] is False


def test_system_readiness_blocks_when_pending_remains(tmp_path):
    paths = _ready_paths(tmp_path, active_pending=["template_lab_next_batch_0010_000002"])

    state = _build(paths)

    assert state["readiness_dimensions"]["no_active_pending_after_reconciliation"] is False
    assert state["readiness_dimensions"]["no_local_blocking_pending_after_decisions"] is True
    assert state["ready_for_local_system_development"] is True
    assert state["ready_for_future_live_simulation"] is False
    assert state["blocking_reasons"] == []
    assert "no_active_pending_after_reconciliation" in state["future_live_blocking_reasons"]


def test_system_readiness_outputs_report(tmp_path):
    paths = _ready_paths(tmp_path)
    state = _build(paths)

    outputs = write_system_readiness_outputs(
        state,
        state_path=tmp_path / "readiness.json",
        report_path=tmp_path / "readiness.md",
    )

    assert Path(outputs["state"]).exists()
    report = Path(outputs["report"]).read_text(encoding="utf-8")
    assert "Template Lab System Readiness Report" in report
    assert "ready for local system development: True" in report
    assert "ready for future live simulation: False" in report
