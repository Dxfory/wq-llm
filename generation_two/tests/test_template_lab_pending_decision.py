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
from template_lab_pending_decision import (  # noqa: E402
    apply_pending_decisions,
    create_pending_decision_template,
    write_pending_decision_outputs,
)
from template_lab_pending_reconciliation import build_system_readiness  # noqa: E402


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return path


def _pending_fixture(tmp_path: Path) -> dict[str, Path]:
    pending_state = _write_json(
        tmp_path / "pending_state.json",
        {
            "unresolved_queue_ids": ["template_lab_next_batch_0010_000002", "template_lab_next_batch_0010_000003"],
            "active_pending_after_reconciliation": ["template_lab_next_batch_0010_000002", "template_lab_next_batch_0010_000003"],
        },
    )
    pending_audit = _write_jsonl(
        tmp_path / "pending_audit.jsonl",
        [
            {"queue_id": "template_lab_next_batch_0010_000002", "classification": "genuinely_pending_local_only", "evidence_progress_url_present": True},
            {"queue_id": "template_lab_next_batch_0010_000003", "classification": "genuinely_pending_local_only", "evidence_progress_url_present": False},
        ],
    )
    runtime = _write_json(tmp_path / "runtime.json", {"schema_version": "p11_v1", "mode": "development_no_simulation"})
    return {"pending_state": pending_state, "pending_audit": pending_audit, "runtime": runtime}


def test_creates_decision_template_from_unresolved_pending_rows(tmp_path):
    paths = _pending_fixture(tmp_path)

    template = create_pending_decision_template(
        reconciliation_state_path=paths["pending_state"],
        reconciliation_audit_path=paths["pending_audit"],
        runtime_mode_path=paths["runtime"],
        created_at="2026-05-27T00:00:00+00:00",
    )

    assert template["schema_version"] == "p11c_v1"
    assert [row["queue_id"] for row in template["decisions"]] == [
        "template_lab_next_batch_0010_000002",
        "template_lab_next_batch_0010_000003",
    ]
    assert template["decisions"][0]["decision"] == "defer_until_live_simulation_resumes"
    assert template["decisions"][1]["decision"] == "abandon_local_pending"


def test_validates_allowed_decisions_and_preserves_flags(tmp_path):
    paths = _pending_fixture(tmp_path)
    decisions = _write_json(
        tmp_path / "decisions.json",
        {
            "schema_version": "p11c_v1",
            "decisions": [
                {
                    "queue_id": "template_lab_next_batch_0010_000002",
                    "decision": "manual_review_later",
                    "reason": "later",
                    "allow_readiness_to_continue": True,
                    "treat_as_terminal_for_local_readiness": True,
                    "do_not_use_as_success_evidence": True,
                    "do_not_use_for_duplicate_exclusion": True,
                },
                {
                    "queue_id": "template_lab_next_batch_0010_000003",
                    "decision": "abandon_local_pending",
                    "reason": "abandon",
                    "allow_readiness_to_continue": True,
                    "treat_as_terminal_for_local_readiness": True,
                    "do_not_use_as_success_evidence": True,
                    "do_not_use_for_duplicate_exclusion": True,
                },
            ],
        },
    )

    applied = apply_pending_decisions(decisions_path=decisions, reconciliation_state_path=paths["pending_state"])

    assert applied["valid"] is True
    assert applied["manual_review_later_rows"] == ["template_lab_next_batch_0010_000002"]
    assert applied["decisions"][0]["do_not_use_as_success_evidence"] is True
    assert applied["decisions"][0]["do_not_use_for_duplicate_exclusion"] is True


def test_rejects_unknown_decision_values(tmp_path):
    paths = _pending_fixture(tmp_path)
    decisions = _write_json(
        tmp_path / "decisions.json",
        {
            "schema_version": "p11c_v1",
            "decisions": [
                {"queue_id": "template_lab_next_batch_0010_000002", "decision": "poll_it_now"},
                {"queue_id": "template_lab_next_batch_0010_000003", "decision": "abandon_local_pending", "allow_readiness_to_continue": True, "treat_as_terminal_for_local_readiness": True},
            ],
        },
    )

    applied = apply_pending_decisions(decisions_path=decisions, reconciliation_state_path=paths["pending_state"])

    assert applied["valid"] is False
    assert any("unknown_decision" in error for error in applied["errors"])


def test_applied_decisions_do_not_modify_raw_results(tmp_path):
    paths = _pending_fixture(tmp_path)
    raw = tmp_path / "raw_result.jsonl"
    original = '{"queue_id":"template_lab_next_batch_0010_000002","simulation_status":"submitted_pending_monitor"}\n'
    raw.write_text(original, encoding="utf-8")
    template = create_pending_decision_template(
        reconciliation_state_path=paths["pending_state"],
        reconciliation_audit_path=paths["pending_audit"],
        runtime_mode_path=paths["runtime"],
    )
    decisions = _write_json(tmp_path / "decisions.json", template)
    applied = apply_pending_decisions(decisions_path=decisions, reconciliation_state_path=paths["pending_state"])

    write_pending_decision_outputs(applied, applied_path=tmp_path / "applied.json", audit_path=tmp_path / "audit.jsonl", report_path=tmp_path / "report.md")

    assert raw.read_text(encoding="utf-8") == original


def _readiness_paths(tmp_path: Path, applied: dict) -> dict[str, Path]:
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
        {"active_pending_after_reconciliation": ["template_lab_next_batch_0010_000002"], "unresolved_queue_ids": ["template_lab_next_batch_0010_000002"]},
    )
    provenance = _write_jsonl(tmp_path / "provenance.jsonl", [{"queue_id": "q"}])
    registry = _write_json(tmp_path / "registry.json", {"latest_batch_id": "next_batch_1", "batches": [{"batch_id": "next_batch_1"}]})
    dry = _write_json(tmp_path / "dry.json", {"dry_run_completed": True, "live_api_called": False, "simulation_submit_poll_called": False, "submit_alpha_called": False})
    dashboard = _write_json(tmp_path / "dashboard.json", {"executive_summary": {}})
    trusted = _write_json(tmp_path / "trusted.json", {"trusted_queue_ids": [], "untrusted_queue_ids": []})
    quarantine = _write_json(tmp_path / "quarantine.json", {"contaminated_queue_ids": []})
    decisions = _write_json(tmp_path / "applied.json", applied)
    manual = _write_json(tmp_path / "manual.json", {})
    return {
        "runtime": runtime,
        "pending": pending,
        "provenance": provenance,
        "registry": registry,
        "dry": dry,
        "dashboard": dashboard,
        "trusted": trusted,
        "quarantine": quarantine,
        "decisions": decisions,
        "manual": manual,
    }


def _readiness(paths: dict[str, Path]):
    return build_system_readiness(
        runtime_mode_path=paths["runtime"],
        pending_reconciliation_state_path=paths["pending"],
        provenance_audit_path=paths["provenance"],
        registry_path=paths["registry"],
        full_dry_run_state_path=paths["dry"],
        dashboard_state_path=paths["dashboard"],
        trusted_result_index_path=paths["trusted"],
        collision_quarantine_path=paths["quarantine"],
        pending_decisions_applied_path=paths["decisions"],
        llm_manual_response_path=paths["manual"],
        llm_validated_response_path=paths["manual"].with_name("missing.json"),
        llm_response_template_path=paths["manual"].with_name("missing2.json"),
    )


def test_deferred_pending_no_longer_blocks_local_readiness(tmp_path):
    applied = {
        "valid": True,
        "deferred_pending_rows": ["template_lab_next_batch_0010_000002"],
        "abandoned_pending_rows": [],
        "manual_review_later_rows": [],
        "still_blocking_queue_ids": [],
        "decisions": [
            {
                "queue_id": "template_lab_next_batch_0010_000002",
                "decision": "defer_until_live_simulation_resumes",
                "allow_readiness_to_continue": True,
                "treat_as_terminal_for_local_readiness": True,
                "do_not_use_as_success_evidence": True,
                "do_not_use_for_duplicate_exclusion": True,
            }
        ],
    }
    state = _readiness(_readiness_paths(tmp_path, applied))

    assert state["ready_for_local_system_development"] is True
    assert state["ready_for_future_live_simulation"] is False
    assert state["deferred_pending_rows"] == ["template_lab_next_batch_0010_000002"]


def test_keep_blocking_still_blocks_readiness(tmp_path):
    applied = {
        "valid": True,
        "deferred_pending_rows": [],
        "abandoned_pending_rows": [],
        "manual_review_later_rows": [],
        "still_blocking_queue_ids": ["template_lab_next_batch_0010_000002"],
        "decisions": [{"queue_id": "template_lab_next_batch_0010_000002", "decision": "keep_blocking"}],
    }
    state = _readiness(_readiness_paths(tmp_path, applied))

    assert state["ready_for_local_system_development"] is False
    assert state["blocking_rows"] == ["template_lab_next_batch_0010_000002"]


def test_full_system_dry_run_includes_pending_decision_steps(tmp_path):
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
        out_state=tmp_path / "state.json",
        out_report=tmp_path / "report.md",
        runner=fake_runner,
    )

    assert result["dry_run_completed"] is True
    assert any("create_template_lab_pending_decision_template.py" in call for call in calls)
    assert any("apply_template_lab_pending_decisions.py" in call for call in calls)
    assert result["live_api_called"] is False
    assert result["simulation_submit_poll_called"] is False
    assert result["submit_alpha_called"] is False
