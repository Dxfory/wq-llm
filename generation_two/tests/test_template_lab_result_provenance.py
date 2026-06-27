from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_result_provenance import audit_template_lab_result_provenance, write_provenance_outputs


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + ("\n" if rows else ""), encoding="utf-8")


def _audit(tmp_path: Path):
    return audit_template_lab_result_provenance(
        results_dir=tmp_path / "memory" / "template_lab_simulation_results",
        state_file=tmp_path / "memory" / "template_lab_simulation_state.jsonl",
        next_batch_queue_glob=str(tmp_path / "memory" / "template_lab_next_batch_queue*.jsonl"),
        next_batch_chunks_dir=tmp_path / "memory" / "template_lab_next_batch_chunks",
        balanced_queue=tmp_path / "memory" / "template_lab_balanced_queue.jsonl",
        balanced_chunks_glob=str(tmp_path / "memory" / "template_lab_balanced_chunks" / "*.jsonl"),
        deduped_candidates=tmp_path / "memory" / "template_lab_deduped_candidates.jsonl",
        next_batch_audit=tmp_path / "memory" / "template_lab_next_batch_audit.jsonl",
        next_batch_registry=tmp_path / "memory" / "template_lab_next_batch_registry.json",
        generated_at="2026-01-01T00:00:00+00:00",
    )


def test_same_queue_id_with_two_expressions_is_flagged_collision_contaminated(tmp_path):
    _write_jsonl(
        tmp_path / "memory" / "template_lab_next_batch_queue.jsonl",
        [
            {"queue_id": "template_lab_next_batch_000001", "expression": "rank(close)", "candidate_id": "old"},
            {"queue_id": "template_lab_next_batch_000001", "expression": "rank(open)", "candidate_id": "llm_new"},
        ],
    )
    _write_jsonl(
        tmp_path / "memory" / "template_lab_simulation_results" / "template_lab_poll_only_results_chunk_next_batch_0001.jsonl",
        [{"queue_id": "template_lab_next_batch_000001", "expression": "rank(open)", "simulation_status": "simulation_succeeded", "alpha_id": "abc"}],
    )

    result = _audit(tmp_path)

    assert "template_lab_next_batch_000001" in result["quarantine"]["contaminated_queue_ids"]
    assert any(row["provenance_status"] in {"collision_contaminated", "queue_id_reused"} for row in result["audit_rows"])


def test_existing_success_skipped_with_metrics_with_mismatched_expression_is_untrusted(tmp_path):
    _write_jsonl(
        tmp_path / "memory" / "template_lab_simulation_state.jsonl",
        [{"queue_id": "q1", "expression": "rank(close)", "simulation_url": "https://example.invalid/sim/1", "latest_status": "simulation_succeeded", "alpha_id": "abc"}],
    )
    _write_jsonl(
        tmp_path / "memory" / "template_lab_simulation_results" / "template_lab_normalized_results_chunk_next_batch_recovery_0001_p5h.jsonl",
        [{"queue_id": "q1", "expression": "rank(open)", "simulation_url": "https://example.invalid/sim/1", "bridge_status": "existing_success_skipped_with_metrics", "alpha_id": "abc", "sharpe": 0.1}],
    )

    result = _audit(tmp_path)

    mismatch = [row for row in result["audit_rows"] if row["bridge_status"] == "existing_success_skipped_with_metrics"][0]
    assert mismatch["trusted_for_dashboard"] is False
    assert mismatch["provenance_status"] in {"collision_contaminated", "expression_mismatch"}


def test_recovery_success_with_matching_progress_url_is_trusted_recovered(tmp_path):
    row = {
        "queue_id": "template_lab_next_batch_000004",
        "expression": "rank(close)",
        "simulation_url": "https://example.invalid/sim/4",
        "simulation_status": "simulation_succeeded",
        "alpha_id": "RRdaOJgb",
        "sharpe": -0.17,
        "fitness": -0.03,
    }
    _write_jsonl(tmp_path / "memory" / "template_lab_simulation_state.jsonl", [row])
    _write_jsonl(tmp_path / "memory" / "template_lab_simulation_results" / "template_lab_poll_only_results_chunk_next_batch_recovery_0001_p5h.jsonl", [row])

    result = _audit(tmp_path)

    assert "template_lab_next_batch_000004" in result["quarantine"]["trusted_recovered_queue_ids"]
    assert any(row["provenance_status"] == "trusted_recovered" for row in result["audit_rows"])


def test_write_outputs_does_not_delete_raw_result_files(tmp_path):
    raw = tmp_path / "memory" / "template_lab_simulation_results" / "template_lab_poll_only_results_chunk_next_batch_0001.jsonl"
    _write_jsonl(raw, [{"queue_id": "q1", "expression": "rank(close)", "simulation_status": "simulation_succeeded", "alpha_id": "abc"}])
    result = _audit(tmp_path)

    write_provenance_outputs(
        result,
        out_audit=tmp_path / "memory" / "audit.jsonl",
        out_quarantine=tmp_path / "memory" / "quarantine.json",
        out_trusted_index=tmp_path / "memory" / "trusted.json",
        out_report=tmp_path / "reports" / "report.md",
    )

    assert raw.exists()


def test_no_api_llm_worldquant_submit_poll_imports_or_calls_are_used():
    source = (ROOT / "generation_two" / "core" / "template_lab_result_provenance.py").read_text(encoding="utf-8").lower()
    banned = ["import requests", "from requests", "worldquant", "openai", "submit_alpha(", "poll_simulation("]

    assert not any(token in source for token in banned)
