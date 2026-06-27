from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TESTS_DIR = ROOT / "generation_two" / "tests"
for module_path in (str(CORE_DIR), str(TESTS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

from template_lab_next_batch_registry import (
    build_recovery_queue,
    discover_used_batch_ids,
    next_unused_batch_id,
    reconcile_next_batch_queue_statuses,
    reconcile_registry,
    scan_active_pending,
    versioned_queue_id,
)
from template_lab_next_batch_selector import (
    build_template_lab_next_batch,
    write_template_lab_next_batch_outputs,
)
from test_template_lab_next_batch_selector import _candidate, _write_fixture


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + ("\n" if rows else ""), encoding="utf-8")


def _pending_row(queue_id: str = "template_lab_next_batch_000004", expression: str = "") -> dict:
    row = {
        "queue_id": queue_id,
        "progress_url": "https://api.worldquantbrain.com/simulations/pending123",
        "latest_status": "poll_once_pending",
        "state_classification": "pending_or_running_with_progress_url",
    }
    if expression:
        row["expression"] = expression
    return row


def _build(tmp_path: Path, candidates: list[dict], **overrides):
    paths = _write_fixture(tmp_path, candidates)
    kwargs = {
        **paths,
        "generated_at": "2026-01-01T00:00:00+00:00",
        "target_size": 20,
        "chunk_size": 2,
    }
    kwargs.update(overrides)
    return build_template_lab_next_batch(**kwargs)


def test_first_run_creates_next_batch_0001(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])

    assert result["state"]["batch_id"] == "next_batch_0001"


def test_second_run_creates_next_batch_0002(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    paths = _write_fixture(tmp_path, [_candidate("b", "rank(ts_rank(returns,60))", fields=["returns"])])
    write_template_lab_next_batch_outputs(
        result,
        out_queue=tmp_path / "memory" / "queue.jsonl",
        out_chunks_dir=tmp_path / "memory" / "chunks",
        out_state=paths["next_batch_state"],
        out_report=tmp_path / "reports" / "report.md",
        out_manifest=tmp_path / "memory" / "manifest.json",
        out_audit=tmp_path / "memory" / "audit.jsonl",
        registry_path=paths["registry_path"],
    )

    used = discover_used_batch_ids(
        registry_path=paths["registry_path"],
        state_path=paths["next_batch_state"],
        simulation_state_path=paths["simulation_state"],
        simulation_results_dir=paths["simulation_results_dir"],
        chunks_dir=tmp_path / "memory" / "chunks",
    )
    assert next_unused_batch_id(used) == "next_batch_0002"


def test_queue_ids_include_batch_id_and_do_not_collide():
    assert versioned_queue_id("next_batch_0002", 1) == "template_lab_next_batch_0002_000001"
    assert versioned_queue_id("next_batch_0002", 1) != "template_lab_next_batch_000001"


def test_active_pending_detection_prevents_overwrite(tmp_path):
    paths = _write_fixture(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    _write_jsonl(paths["simulation_state"], [_pending_row()])

    result = build_template_lab_next_batch(
        **paths,
        generated_at="2026-01-01T00:00:00+00:00",
    )

    assert result["state"]["active_pending_detected"] is True
    assert result["state"]["should_wait_for_pending"] is True
    assert result["queue_rows"] == []


def test_old_pending_and_later_simulated_success_is_not_active_pending(tmp_path):
    paths = _write_fixture(tmp_path, [])
    _write_jsonl(paths["simulation_state"], [_pending_row("template_lab_next_batch_000004")])
    _write_jsonl(
        paths["simulation_results_dir"] / "template_lab_poll_only_results_chunk_next_batch_recovery_0001_p5h.jsonl",
        [
            {
                "queue_id": "template_lab_next_batch_000004",
                "simulation_status": "simulation_succeeded",
                "state_classification": "completed_success",
                "alpha_id": "abc",
                "sharpe": 0.12,
                "fitness": 0.03,
            }
        ],
    )

    assert scan_active_pending(simulation_state_path=paths["simulation_state"], simulation_results_dir=paths["simulation_results_dir"]) == []
    statuses = reconcile_next_batch_queue_statuses(simulation_state_path=paths["simulation_state"], simulation_results_dir=paths["simulation_results_dir"])
    assert statuses["template_lab_next_batch_000004"]["reconciled_status"] == "completed"


def test_old_pending_and_later_existing_success_skipped_with_metrics_is_not_active_pending(tmp_path):
    paths = _write_fixture(tmp_path, [])
    _write_jsonl(paths["simulation_state"], [_pending_row("template_lab_next_batch_000004")])
    _write_jsonl(
        paths["simulation_results_dir"] / "template_lab_poll_only_results_chunk_next_batch_recovery_0001_p5h.jsonl",
        [
            {
                "queue_id": "template_lab_next_batch_000004",
                "bridge_status": "existing_success_skipped_with_metrics",
                "simulation_status": "skipped_existing_success_with_metrics",
                "alpha_id": "abc",
                "sharpe": -0.17,
                "fitness": -0.03,
            }
        ],
    )

    assert scan_active_pending(simulation_state_path=paths["simulation_state"], simulation_results_dir=paths["simulation_results_dir"]) == []


def test_recovery_normalized_results_close_active_pending(tmp_path):
    paths = _write_fixture(tmp_path, [])
    _write_jsonl(paths["simulation_state"], [_pending_row("template_lab_next_batch_000005")])
    _write_jsonl(
        paths["simulation_results_dir"] / "template_lab_normalized_results_chunk_next_batch_recovery_0001_p5h.jsonl",
        [
            {
                "queue_id": "template_lab_next_batch_000005",
                "bridge_status": "existing_success_skipped_with_metrics",
                "normalized_status": "existing_success_skipped",
                "raw_result_summary": {"state_classification": "completed_success"},
                "alpha_id": "def",
                "sharpe": -0.22,
                "fitness": -0.05,
            }
        ],
    )

    pending = scan_active_pending(simulation_state_path=paths["simulation_state"], simulation_results_dir=paths["simulation_results_dir"])
    assert pending == []


def test_registry_moves_recovered_queue_id_from_pending_to_completed(tmp_path):
    paths = _write_fixture(tmp_path, [])
    _write_jsonl(paths["simulation_state"], [_pending_row("template_lab_next_batch_000004")])
    _write_jsonl(
        paths["simulation_results_dir"] / "template_lab_poll_only_results_chunk_next_batch_recovery_0001_p5h.jsonl",
        [{"queue_id": "template_lab_next_batch_000004", "simulation_status": "simulation_succeeded", "alpha_id": "abc", "sharpe": 0.1, "fitness": 0.02}],
    )
    registry = {
        "schema_version": "p9b_v1",
        "batches": [{"batch_id": "next_batch_0002", "selected_candidates": 0, "pending_queue_ids": ["template_lab_next_batch_000004"], "completed_queue_ids": [], "failed_queue_ids": []}],
    }
    statuses = reconcile_next_batch_queue_statuses(simulation_state_path=paths["simulation_state"], simulation_results_dir=paths["simulation_results_dir"])

    reconciled = reconcile_registry(registry, reconciled_statuses=statuses, generated_at="2026-01-01T00:00:00+00:00")
    batch = reconciled["batches"][0]
    assert batch["pending_queue_ids"] == []
    assert batch["completed_queue_ids"] == ["template_lab_next_batch_000004"]
    assert reconciled["false_pending_resolved_queue_ids"] == ["template_lab_next_batch_000004"]


def test_build_is_not_blocked_after_all_pending_are_reconciled(tmp_path):
    paths = _write_fixture(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    _write_jsonl(paths["simulation_state"], [_pending_row("template_lab_next_batch_000004")])
    _write_jsonl(
        paths["simulation_results_dir"] / "template_lab_poll_only_results_chunk_next_batch_recovery_0001_p5h.jsonl",
        [{"queue_id": "template_lab_next_batch_000004", "simulation_status": "simulation_succeeded", "alpha_id": "abc"}],
    )

    result = build_template_lab_next_batch(**paths, generated_at="2026-01-01T00:00:00+00:00")

    assert result["state"]["active_pending_detected"] is False
    assert result["state"]["should_wait_for_pending"] is False
    assert result["state"]["selected_candidates"] == 1


def test_terminal_failure_closes_pending_and_marks_failed(tmp_path):
    paths = _write_fixture(tmp_path, [])
    _write_jsonl(paths["simulation_state"], [_pending_row("template_lab_next_batch_000004")])
    _write_jsonl(
        paths["simulation_results_dir"] / "template_lab_poll_only_results_chunk_next_batch_recovery_0001_p5h.jsonl",
        [{"queue_id": "template_lab_next_batch_000004", "simulation_status": "timeout", "error_message": "timeout"}],
    )
    statuses = reconcile_next_batch_queue_statuses(simulation_state_path=paths["simulation_state"], simulation_results_dir=paths["simulation_results_dir"])

    assert scan_active_pending(simulation_state_path=paths["simulation_state"], simulation_results_dir=paths["simulation_results_dir"]) == []
    assert statuses["template_lab_next_batch_000004"]["reconciled_status"] == "failed"


def test_active_pending_report_contains_should_wait(tmp_path):
    paths = _write_fixture(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    _write_jsonl(paths["simulation_state"], [_pending_row()])
    result = build_template_lab_next_batch(**paths, generated_at="2026-01-01T00:00:00+00:00")

    assert "Should wait for pending: true" in result["report"]


def test_force_new_batch_creates_versioned_batch_without_reusing_queue_ids(tmp_path):
    paths = _write_fixture(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    _write_jsonl(paths["simulation_state"], [_pending_row()])

    result = build_template_lab_next_batch(
        **paths,
        force_new_batch=True,
        generated_at="2026-01-01T00:00:00+00:00",
    )

    assert result["state"]["should_wait_for_pending"] is False
    assert result["queue_rows"][0]["queue_id"] == "template_lab_next_batch_0002_000001"


def test_legacy_aliases_not_updated_when_active_pending_exists(tmp_path):
    paths = _write_fixture(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    _write_jsonl(paths["simulation_state"], [_pending_row()])
    result = build_template_lab_next_batch(**paths, generated_at="2026-01-01T00:00:00+00:00")
    legacy_queue = tmp_path / "memory" / "legacy.jsonl"

    outputs = write_template_lab_next_batch_outputs(
        result,
        out_queue=legacy_queue,
        out_chunks_dir=tmp_path / "memory" / "chunks",
        out_state=tmp_path / "memory" / "state.json",
        out_report=tmp_path / "reports" / "report.md",
        out_manifest=tmp_path / "memory" / "manifest.json",
        out_audit=tmp_path / "memory" / "audit.jsonl",
        registry_path=paths["registry_path"],
    )

    assert not legacy_queue.exists()
    assert outputs["legacy_aliases_updated"] is False


def test_legacy_aliases_can_be_updated_when_safe(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    legacy_queue = tmp_path / "memory" / "legacy.jsonl"

    outputs = write_template_lab_next_batch_outputs(
        result,
        out_queue=legacy_queue,
        out_chunks_dir=tmp_path / "memory" / "chunks",
        out_state=tmp_path / "memory" / "state.json",
        out_report=tmp_path / "reports" / "report.md",
        out_manifest=tmp_path / "memory" / "manifest.json",
        out_audit=tmp_path / "memory" / "audit.jsonl",
        registry_path=tmp_path / "memory" / "registry.json",
        update_legacy_aliases=True,
    )

    assert legacy_queue.exists()
    assert outputs["legacy_aliases_updated"] is True


def test_pending_recovery_queue_includes_queue_id_and_progress_url(tmp_path):
    sim_state = tmp_path / "memory" / "template_lab_simulation_state.jsonl"
    _write_jsonl(sim_state, [_pending_row()])

    result = build_recovery_queue(
        simulation_state_path=sim_state,
        simulation_results_dir=tmp_path / "memory" / "results",
        out_queue=tmp_path / "memory" / "recovery.jsonl",
        out_report=tmp_path / "reports" / "recovery.md",
        generated_at="2026-01-01T00:00:00+00:00",
    )

    assert result["queue_rows"][0]["queue_id"] == "template_lab_next_batch_000004"
    assert result["queue_rows"][0]["progress_url"].endswith("pending123")


def test_recovery_queue_does_not_invent_missing_metadata(tmp_path):
    sim_state = tmp_path / "memory" / "template_lab_simulation_state.jsonl"
    _write_jsonl(sim_state, [_pending_row()])
    result = build_recovery_queue(
        simulation_state_path=sim_state,
        simulation_results_dir=tmp_path / "memory" / "results",
        out_queue=tmp_path / "memory" / "recovery.jsonl",
        out_report=tmp_path / "reports" / "recovery.md",
        generated_at="2026-01-01T00:00:00+00:00",
    )

    row = result["queue_rows"][0]
    assert row["expression"] == ""
    assert row["recovered_metadata_incomplete"] is True


def test_already_simulated_expression_exclusion_still_works(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(open,20))")])

    assert result["audit_rows"][0]["exclude_reason"] == "already_simulated_success"


def test_old_queue_id_collision_does_not_skip_new_expression(tmp_path):
    paths = _write_fixture(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    _write_jsonl(
        paths["simulation_results_dir"] / "template_lab_submit_only_results_chunk_next_batch_0001.jsonl",
        [{"queue_id": "template_lab_next_batch_000001", "expression": "rank(ts_zscore(open,20))", "simulation_status": "simulation_succeeded", "alpha_id": "abc"}],
    )

    result = build_template_lab_next_batch(**paths, generated_at="2026-01-01T00:00:00+00:00")

    assert result["state"]["eligible_candidates"] == 1
    assert result["queue_rows"][0]["queue_id"] == "template_lab_next_batch_0002_000001"


def test_report_uses_versioned_queue_path_for_batch_cycle_command(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])

    assert "template_lab_next_batch_chunks\\next_batch_0001" in result["state"]["next_recommended_command"]
    assert "--chunk-id next_batch_0001_0001" in result["state"]["next_recommended_command"]


def test_no_llm_api_worldquant_submit_poll_imports_or_calls_are_used():
    source = (ROOT / "generation_two" / "core" / "template_lab_next_batch_registry.py").read_text(encoding="utf-8").lower()
    banned = ["import requests", "from requests", "import worldquant", "submit_alpha(", "poll_simulation(", "openai"]

    assert not any(token in source for token in banned)


def test_balanced_chunk_behavior_remains_unchanged():
    source = (ROOT / "generation_two" / "core" / "template_lab_auto_loop.py").read_text(encoding="utf-8")

    assert "template_lab_balanced_chunks" in source
    assert "template_lab_next_batch_chunks" not in source
