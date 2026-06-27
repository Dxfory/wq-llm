import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_pending_reconciliation import (  # noqa: E402
    reconcile_pending_state,
    write_pending_reconciliation_outputs,
)


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return path


def _paths(tmp_path: Path) -> dict[str, Path]:
    memory = tmp_path / "memory"
    return {
        "simulation_state": memory / "template_lab_simulation_state.jsonl",
        "results_dir": memory / "template_lab_simulation_results",
        "registry": memory / "template_lab_next_batch_registry.json",
        "trusted": memory / "template_lab_trusted_result_index.json",
        "quarantine": memory / "template_lab_collision_quarantine.json",
        "provenance": memory / "template_lab_result_provenance_audit.jsonl",
        "next_state": memory / "template_lab_next_batch_state.json",
        "manifest": memory / "template_lab_next_batch_manifest.json",
    }


def _base_files(tmp_path: Path, queue_id: str) -> dict[str, Path]:
    paths = _paths(tmp_path)
    _write_json(
        paths["registry"],
        {
            "schema_version": "p9b_v1",
            "latest_batch_id": "next_batch_0001",
            "active_pending_queue_ids": [queue_id],
            "active_pending_queue_ids_after_reconciliation": [queue_id],
            "batches": [
                {
                    "batch_id": "next_batch_0001",
                    "selected_candidates": 1,
                    "pending_queue_ids": [queue_id],
                    "completed_queue_ids": [],
                    "failed_queue_ids": [],
                    "status": "pending",
                }
            ],
        },
    )
    _write_json(paths["trusted"], {"trusted_queue_ids": [queue_id], "untrusted_queue_ids": []})
    _write_json(paths["quarantine"], {"contaminated_queue_ids": [], "trusted_recovered_queue_ids": []})
    _write_json(paths["next_state"], {"active_pending_queue_ids": [queue_id]})
    _write_json(paths["manifest"], {"active_pending_queue_ids": [queue_id]})
    _write_jsonl(paths["simulation_state"], [])
    _write_jsonl(paths["provenance"], [])
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    return paths


def _run(paths: dict[str, Path], *, update_registry: bool = True):
    return reconcile_pending_state(
        simulation_state_path=paths["simulation_state"],
        simulation_results_dir=paths["results_dir"],
        registry_path=paths["registry"],
        trusted_result_index_path=paths["trusted"],
        collision_quarantine_path=paths["quarantine"],
        provenance_audit_path=paths["provenance"],
        next_batch_state_path=paths["next_state"],
        next_batch_manifest_path=paths["manifest"],
        update_registry=update_registry,
        generated_at="2026-05-27T00:00:00+00:00",
    )


def test_terminal_success_removes_active_pending_and_updates_registry(tmp_path):
    queue_id = "template_lab_next_batch_0001_000001"
    paths = _base_files(tmp_path, queue_id)
    _write_jsonl(
        paths["results_dir"] / "result.jsonl",
        [{"queue_id": queue_id, "simulation_status": "simulation_succeeded", "alpha_id": "abc", "sharpe": 1.2}],
    )

    result = _run(paths)

    row = result["audit_rows"][0]
    assert row["classification"] == "terminal_success"
    assert result["state"]["active_pending_after_reconciliation"] == []
    registry = json.loads(paths["registry"].read_text(encoding="utf-8"))
    assert registry["active_pending_queue_ids_after_reconciliation"] == []
    assert queue_id in registry["batches"][0]["completed_queue_ids"]


def test_collision_quarantine_ignores_pending_unless_trusted_recovered(tmp_path):
    queue_id = "template_lab_next_batch_0001_000002"
    paths = _base_files(tmp_path, queue_id)
    _write_json(paths["quarantine"], {"contaminated_queue_ids": [queue_id], "trusted_recovered_queue_ids": []})
    _write_jsonl(
        paths["results_dir"] / "submit.jsonl",
        [{"queue_id": queue_id, "simulation_status": "submitted_pending_monitor", "simulation_url": "https://example.invalid/sim/1"}],
    )

    result = _run(paths)

    row = result["audit_rows"][0]
    assert row["classification"] == "contaminated_pending_ignored"
    assert result["state"]["active_pending_after_reconciliation"] == []


def test_submit_checkpoint_without_terminal_evidence_remains_genuinely_pending(tmp_path):
    queue_id = "template_lab_next_batch_0010_000002"
    paths = _base_files(tmp_path, queue_id)
    _write_jsonl(
        paths["results_dir"] / "submit.jsonl",
        [
            {
                "queue_id": queue_id,
                "simulation_status": "submitted_pending_monitor",
                "state_classification": "pending_or_running_with_progress_url",
                "simulation_url": "https://example.invalid/sim/2",
                "should_resume_next": True,
            },
            {
                "queue_id": queue_id,
                "simulation_status": "poll_only_no_progress_url",
                "error_message": "poll_only_requires_existing_progress_url",
            },
        ],
    )

    result = _run(paths, update_registry=False)

    row = result["audit_rows"][0]
    assert row["classification"] == "genuinely_pending_local_only"
    assert result["state"]["active_pending_after_reconciliation"] == [queue_id]
    assert row["evidence_progress_url_present"] is True


def test_outputs_write_state_audit_and_report(tmp_path):
    queue_id = "template_lab_next_batch_0001_000003"
    paths = _base_files(tmp_path, queue_id)
    result = _run(paths, update_registry=False)

    outputs = write_pending_reconciliation_outputs(
        result,
        state_path=tmp_path / "state.json",
        audit_path=tmp_path / "audit.jsonl",
        report_path=tmp_path / "report.md",
    )

    assert Path(outputs["state"]).exists()
    assert Path(outputs["audit"]).exists()
    report = Path(outputs["report"]).read_text(encoding="utf-8")
    assert "Template Lab Pending Reconciliation Report" in report
    assert "WorldQuant API called: False" in report
