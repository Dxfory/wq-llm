from __future__ import annotations

import csv
import json
from pathlib import Path

from generation_two.alpha_factory.memory import factor_pool, result_store
from generation_two.alpha_factory.scoring import shortlist_builder
from generation_two.alpha_factory.simulation.result_parser import parse_result_files


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")


def test_parse_result_files_classifies_timeouts_rejects_and_submit_candidates(tmp_path: Path) -> None:
    selected = tmp_path / "controlled_simulation_results_selected.jsonl"
    retry = tmp_path / "controlled_simulation_results_retry_once.jsonl"
    manual = tmp_path / "manual_results.csv"
    timeout_record = {
        "candidate_id": "cand_timeout",
        "expression": "rank(anl10_cpsnormal_increase_fy1)",
        "simulation_status": "simulation_failed",
        "error_message": "simulation_stale_timeout",
        "raw_result_summary": {"error_classification": "simulation_stale_timeout"},
        "sharpe": 0.0,
        "fitness": 0.0,
        "returns": 0.0,
        "turnover": 0.0,
        "drawdown": 0.0,
        "margin": 0.0,
    }
    _write_jsonl(
        selected,
        [
            timeout_record,
            {
                "candidate_id": "cand_reject",
                "expression": "ts_rank(mdl140_qes_sinc_comp, 20)",
                "simulation_status": "simulation_succeeded",
                "sharpe": -0.33,
                "fitness": -0.06,
                "returns": -0.0224,
                "turnover": 0.6549,
                "drawdown": 0.2919,
                "margin": -0.000068,
            },
            {
                "candidate_id": "cand_high_turnover",
                "expression": "ts_zscore(anl10_cpsnormal_increase_fy1, 50)",
                "simulation_status": "simulation_succeeded",
                "sharpe": 0.8,
                "fitness": 0.1,
                "returns": 0.02,
                "turnover": 0.8,
                "drawdown": 0.1,
                "margin": 0.0001,
            },
        ],
    )
    _write_jsonl(retry, [timeout_record])
    with manual.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "candidate_id",
                "expression",
                "simulation_status",
                "sharpe",
                "fitness",
                "returns",
                "turnover",
                "drawdown",
                "margin",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "candidate_id": "cand_submit",
                "expression": "rank(anl10_cpsnormal_increase_fy1)",
                "simulation_status": "completed",
                "sharpe": "1.8",
                "fitness": "1.1",
                "returns": "0.08",
                "turnover": "0.5",
                "drawdown": "0.1",
                "margin": "0.001",
            }
        )

    rows, status = parse_result_files([selected, retry, manual], "2026-01-01T00:00:00+00:00")
    by_candidate = {row["candidate_id"]: row for row in rows if row["candidate_id"] != "cand_timeout"}
    timeout_rows = [row for row in rows if row["candidate_id"] == "cand_timeout"]

    assert len(status) == 3
    assert [row["simulation_status"] for row in timeout_rows] == ["pending_timeout", "timeout_final"]
    assert [row["factor_classification"] for row in timeout_rows] == ["timeout_retry", "timeout_final"]
    assert all(row["sharpe"] is None and row["fitness"] is None for row in timeout_rows)
    assert timeout_rows[0]["source_file"] == str(selected)
    assert by_candidate["cand_reject"]["factor_classification"] == "reject"
    assert by_candidate["cand_reject"]["classification_reason"] == "reject_completed_worse"
    assert by_candidate["cand_high_turnover"]["factor_classification"] == "promising_high_turnover"
    assert by_candidate["cand_submit"]["factor_classification"] == "submit_candidate"
    assert by_candidate["cand_submit"]["auto_submit_allowed"] is False


def test_phase4_import_pool_and_shortlist_outputs_are_manual_review_only(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_dir = tmp_path / "data"
    reports_dir = tmp_path / "reports"
    data_dir.mkdir()
    reports_dir.mkdir()

    simulation_results = data_dir / "simulation_results.jsonl"
    validated_pool = data_dir / "validated_factor_pool.jsonl"
    rejected_memory = data_dir / "rejected_memory.jsonl"
    submit_shortlist = data_dir / "submit_shortlist.csv"

    monkeypatch.setattr(result_store, "SIMULATION_RESULTS_PATH", simulation_results)
    monkeypatch.setattr(result_store, "SIMULATION_RESULTS_SUMMARY_PATH", reports_dir / "simulation_results_summary.md")
    monkeypatch.setattr(factor_pool, "RAW_CANDIDATE_POOL_PATH", data_dir / "raw_candidate_pool.jsonl")
    monkeypatch.setattr(factor_pool, "SIMULATION_RESULTS_PATH", simulation_results)
    monkeypatch.setattr(factor_pool, "VALIDATED_FACTOR_POOL_PATH", validated_pool)
    monkeypatch.setattr(factor_pool, "REJECTED_MEMORY_PATH", rejected_memory)
    monkeypatch.setattr(factor_pool, "VALIDATED_SUMMARY_PATH", reports_dir / "validated_pool_summary.md")
    monkeypatch.setattr(shortlist_builder, "VALIDATED_FACTOR_POOL_PATH", validated_pool)
    monkeypatch.setattr(shortlist_builder, "SUBMIT_SHORTLIST_PATH", submit_shortlist)
    monkeypatch.setattr(shortlist_builder, "SHORTLIST_REPORT_PATH", reports_dir / "submit_shortlist.md")

    source = tmp_path / "controlled_simulation_results_selected.jsonl"
    _write_jsonl(
        source,
        [
            {
                "candidate_id": "cand_submit",
                "expression": "rank(anl10_cpsnormal_increase_fy1)",
                "simulation_status": "simulation_succeeded",
                "alpha_id": "alpha123",
                "sharpe": 1.8,
                "fitness": 1.1,
                "returns": 0.08,
                "turnover": 0.5,
                "drawdown": 0.1,
                "margin": 0.001,
            },
            {
                "candidate_id": "cand_reject",
                "expression": "ts_rank(mdl140_qes_sinc_comp, 20)",
                "simulation_status": "simulation_succeeded",
                "sharpe": -0.33,
                "fitness": -0.06,
                "returns": -0.0224,
                "turnover": 0.6549,
                "drawdown": 0.2919,
                "margin": -0.000068,
            },
        ],
    )

    import_summary = result_store.import_simulation_results(
        input_paths=[source],
        generated_at="2026-01-01T00:00:00+00:00",
    )
    pool_summary = factor_pool.build_validated_pool(generated_at="2026-01-01T00:00:00+00:00")
    shortlist_summary = shortlist_builder.build_submit_shortlist(generated_at="2026-01-01T00:00:00+00:00")

    stored_rows = [json.loads(line) for line in simulation_results.read_text(encoding="utf-8").splitlines()]
    assert import_summary["stored_result_records"] == 2
    assert {row["candidate_id"] for row in stored_rows} == {"cand_submit", "cand_reject"}
    assert {row["auto_submit_allowed"] for row in stored_rows} == {False}
    assert pool_summary["validated_factor_count"] == 1
    assert pool_summary["rejected_memory_count"] == 1
    assert shortlist_summary["submit_shortlist_count"] == 1

    pool_rows = [json.loads(line) for line in validated_pool.read_text(encoding="utf-8").splitlines()]
    reject_rows = [json.loads(line) for line in rejected_memory.read_text(encoding="utf-8").splitlines()]
    with submit_shortlist.open("r", encoding="utf-8", newline="") as handle:
        shortlist_rows = list(csv.DictReader(handle))

    assert pool_rows[0]["factor_classification"] == "submit_candidate"
    assert pool_rows[0]["auto_submit_allowed"] is False
    assert reject_rows[0]["category"] == "reject_completed_worse"
    assert shortlist_rows[0]["manual_review_only"] == "True"
    assert shortlist_rows[0]["auto_submit_allowed"] == "False"
    assert "Auto submit allowed: false" in (reports_dir / "simulation_results_summary.md").read_text(encoding="utf-8")
    assert "Manual review only: true" in (reports_dir / "submit_shortlist.md").read_text(encoding="utf-8")


def test_result_store_prefers_canonical_batch_results_over_legacy_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo_root = tmp_path
    legacy = repo_root / "generation_two" / "memory" / "batch_simulation_results_chunk_0001.jsonl"
    canonical = (
        repo_root
        / "generation_two"
        / "memory"
        / "batch_simulation_results"
        / "batch_simulation_results_chunk_0001.jsonl"
    )
    row = {
        "candidate_id": "cand_duplicate",
        "expression": "rank(anl10_cpsnormal_increase_fy1)",
        "simulation_status": "simulation_succeeded",
        "alpha_id": "alpha123",
        "sharpe": 1.8,
        "fitness": 1.1,
        "returns": 0.08,
        "turnover": 0.5,
        "drawdown": 0.1,
        "margin": 0.001,
    }
    _write_jsonl(legacy, [row])
    _write_jsonl(canonical, [row])

    selected = result_store.default_result_input_paths(repo_root)

    assert canonical in selected
    assert legacy not in selected

    data_dir = tmp_path / "factory" / "data"
    reports_dir = tmp_path / "factory" / "reports"
    monkeypatch.setattr(result_store, "SIMULATION_RESULTS_PATH", data_dir / "simulation_results.jsonl")
    monkeypatch.setattr(result_store, "SIMULATION_RESULTS_SUMMARY_PATH", reports_dir / "simulation_results_summary.md")

    summary = result_store.import_simulation_results(
        input_paths=selected,
        generated_at="2026-01-01T00:00:00+00:00",
    )

    assert summary["stored_result_records"] == 1
    assert summary["source_file_distribution"][str(canonical)] == 1
    assert str(legacy) not in summary["source_file_distribution"]
