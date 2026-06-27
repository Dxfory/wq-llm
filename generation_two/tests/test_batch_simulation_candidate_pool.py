import csv
import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.build_batch_simulation_candidate_pool import (
    TARGET_FIELD,
    build_candidate_pool,
    build_expression_specs,
    render_markdown_summary as render_candidate_summary,
    validate_expression,
    write_jsonl,
    write_text,
)
from generation_two.tools.build_batch_simulation_queue import build_batch_simulation_queue
from generation_two.tools.filter_batch_simulation_results import filter_batch_simulation_results, write_csv
from generation_two.tools.split_batch_simulation_queue import split_batch_simulation_queue


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def test_expression_grid_contains_required_families_and_field():
    specs = build_expression_specs()
    families = {spec["expression_family"] for spec in specs}

    assert len(specs) == 486
    assert families == {
        "ts_zscore",
        "rank_ts_zscore",
        "ts_rank",
        "rank_ts_rank",
        "ts_mean_ts_zscore",
        "rank_ts_mean_ts_zscore",
        "ts_mean_rank_ts_zscore",
        "ts_mean_ts_rank",
        "rank_ts_mean_ts_rank",
        "ts_delta_ts_zscore",
        "rank_ts_delta_ts_zscore",
        "ts_min_ts_zscore",
        "ts_max_ts_zscore",
    }
    assert all(TARGET_FIELD in spec["expression"] for spec in specs)


def test_candidate_pool_is_limited_deterministic_and_simulate_only():
    first_records, first_summary = build_candidate_pool(max_candidates=500, seed=42)
    second_records, second_summary = build_candidate_pool(max_candidates=500, seed=42)

    assert first_records == second_records
    assert first_summary == second_summary
    assert len(first_records) == 500
    assert first_summary["eligible_expression_settings_count"] == 486 * 18
    assert first_summary["selected_candidate_count"] == 500
    assert first_summary["skipped_reasons"]["not_selected_due_to_max_candidates"] == (486 * 18) - 500
    assert all(record["simulation_mode"] == "simulate_only" for record in first_records)
    assert all(record["auto_submit_allowed"] is False for record in first_records)
    assert all(record["submit_alpha_allowed"] is False for record in first_records)
    assert all(record["field_family"] == "analyst_normal_forecast" for record in first_records)
    assert first_records[0]["created_at"] == "1970-01-01T00:00:00+00:00"


def test_candidate_pool_deduplicates_exact_expression_settings_pairs():
    records, _ = build_candidate_pool(max_candidates=500, seed=42)
    keys = {
        (
            "".join(record["expression"].lower().split()),
            json.dumps(record["settings"], sort_keys=True),
        )
        for record in records
    }

    assert len(keys) == len(records)


def test_forbidden_patterns_invalid_field_and_weak_direction_are_excluded():
    assert validate_expression("trade_when(close, close, -1)") == ["forbidden_operator:trade_when"]
    assert validate_expression("group_rank(close, sector)") == ["forbidden_operator:group_*"]
    assert validate_expression("vec_avg(close)") == ["forbidden_operator:vec_*"]
    assert validate_expression("reduce_sum(close)") == ["forbidden_operator:reduce_*"]
    assert validate_expression("and(close, open)") == ["forbidden_operator:and"]
    assert validate_expression("or(close, open)") == ["forbidden_operator:or"]
    assert validate_expression("ts_rank(fnd44_cashflow_accruals, 20)") == ["blocked_field:fnd44_cashflow_accruals"]
    assert validate_expression("ts_rank(mdl140_qes_sinc_comp, 20)", "ts_rank") == [
        "blocked_weak_direction:mdl140_qes_sinc_comp_ts_rank"
    ]


def test_candidate_pool_writes_valid_jsonl_and_markdown(tmp_path):
    records, summary = build_candidate_pool(max_candidates=7, seed=42)
    out = tmp_path / "batch_simulation_candidate_pool.jsonl"
    summary_out = tmp_path / "batch_simulation_candidate_pool_summary.md"

    write_jsonl(out, records)
    write_text(summary_out, render_candidate_summary(summary))

    assert _read_jsonl(out) == records
    text = summary_out.read_text(encoding="utf-8")
    assert "# Batch Simulation Candidate Pool" in text
    assert "auto_submit_allowed: false" in text


def test_queue_builder_emits_simulate_only_rows(tmp_path):
    candidates = tmp_path / "batch_simulation_candidate_pool.jsonl"
    records, _ = build_candidate_pool(max_candidates=10, seed=42)
    write_jsonl(candidates, records)

    queue, summary = build_batch_simulation_queue(candidates_path=candidates, max_items=5, seed=42)

    assert len(queue) == 5
    assert summary["queue_count"] == 5
    assert summary["auto_submit_allowed"] is False
    assert queue[0]["queue_id"] == "batch_simulation_queue_0001"
    assert all(row["simulation_mode"] == "simulate_only" for row in queue)
    assert all(row["auto_submit_allowed"] is False for row in queue)
    assert all(row["auto_simulate_allowed"] is False for row in queue)
    assert all(row["ready_for_manual_simulation"] is True for row in queue)


def test_queue_builder_skips_submit_allowed_and_malformed_rows(tmp_path):
    candidates = tmp_path / "bad_candidates.jsonl"
    records, _ = build_candidate_pool(max_candidates=2, seed=42)
    records[0]["auto_submit_allowed"] = True
    records[1]["expression"] = "trade_when(close, close, -1)"
    write_jsonl(candidates, records)

    queue, summary = build_batch_simulation_queue(candidates_path=candidates, max_items=5, seed=42)

    assert queue == []
    assert summary["skipped_reasons"]["candidate_submit_allowed_true"] == 1
    assert summary["skipped_reasons"]["forbidden_operator:trade_when"] == 1


def test_splitter_creates_five_row_chunks(tmp_path):
    candidates = tmp_path / "batch_simulation_candidate_pool.jsonl"
    queue_path = tmp_path / "batch_simulation_queue.jsonl"
    out_dir = tmp_path / "chunks"
    records, _ = build_candidate_pool(max_candidates=13, seed=42)
    write_jsonl(candidates, records)
    queue, _ = build_batch_simulation_queue(candidates_path=candidates, max_items=13, seed=42)
    write_jsonl(queue_path, queue)

    chunks, summary = split_batch_simulation_queue(queue_path=queue_path, out_dir=out_dir, chunk_size=5, seed=42)

    assert summary["chunk_count"] == 3
    assert [chunk["row_count"] for chunk in chunks] == [5, 5, 3]
    assert (out_dir / "batch_simulation_queue_chunk_0001.jsonl").exists()
    assert len(_read_jsonl(out_dir / "batch_simulation_queue_chunk_0001.jsonl")) == 5


def test_filter_results_builds_sorted_strict_and_relaxed_shortlist(tmp_path):
    results = tmp_path / "batch_simulation_results.jsonl"
    rows = [
        {
            "candidate_id": "relaxed",
            "queue_id": "q2",
            "expression": "ts_zscore(field, 50)",
            "sharpe": 0.75,
            "fitness": 0.12,
            "returns": 0.05,
            "turnover": 1.7,
            "drawdown": 0.29,
            "margin": 0.001,
        },
        {
            "candidate_id": "strict",
            "queue_id": "q1",
            "expression": "rank(ts_zscore(field, 50))",
            "sharpe": 0.9,
            "fitness": 0.2,
            "returns": 0.08,
            "turnover": 1.2,
            "drawdown": 0.2,
            "margin": 0.002,
        },
        {
            "candidate_id": "reject",
            "queue_id": "q3",
            "expression": "ts_rank(field, 20)",
            "sharpe": 0.6,
            "fitness": 0.2,
            "returns": 0.08,
            "turnover": 1.0,
            "drawdown": 0.2,
            "margin": 0.002,
        },
    ]
    write_jsonl(results, rows)

    shortlist, summary = filter_batch_simulation_results(result_paths=[results], seed=42)

    assert [row["candidate_id"] for row in shortlist] == ["strict", "relaxed"]
    assert shortlist[0]["strict_pass"] is True
    assert shortlist[1]["strict_pass"] is False
    assert shortlist[1]["relaxed_pass"] is True
    assert summary["strict_count"] == 1
    assert summary["relaxed_only_count"] == 1


def test_filter_writes_csv(tmp_path):
    results = tmp_path / "batch_simulation_results.jsonl"
    csv_out = tmp_path / "batch_simulation_shortlist.csv"
    write_jsonl(
        results,
        [
            {
                "candidate_id": "strict",
                "sharpe": 0.9,
                "fitness": 0.2,
                "returns": 0.08,
                "turnover": 1.2,
                "drawdown": 0.2,
                "margin": 0.002,
                "expression": "rank(ts_zscore(field, 50))",
            }
        ],
    )

    shortlist, _ = filter_batch_simulation_results(result_paths=[results], seed=42)
    write_csv(csv_out, shortlist)

    with csv_out.open("r", encoding="utf-8", newline="") as handle:
        decoded = list(csv.DictReader(handle))
    assert decoded[0]["candidate_id"] == "strict"
    assert decoded[0]["strict_pass"] == "True"


def test_cli_builders_and_splitter_write_outputs(tmp_path):
    candidate_out = tmp_path / "batch_simulation_candidate_pool.jsonl"
    candidate_summary = tmp_path / "batch_simulation_candidate_pool_summary.md"
    queue_out = tmp_path / "batch_simulation_queue.jsonl"
    queue_summary = tmp_path / "batch_simulation_queue_summary.md"
    chunks_dir = tmp_path / "chunks"

    subprocess.run(
        [
            sys.executable,
            "generation_two/tools/build_batch_simulation_candidate_pool.py",
            "--out",
            str(candidate_out),
            "--summary-out",
            str(candidate_summary),
            "--max-candidates",
            "12",
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            sys.executable,
            "generation_two/tools/build_batch_simulation_queue.py",
            "--candidates",
            str(candidate_out),
            "--out",
            str(queue_out),
            "--summary-out",
            str(queue_summary),
            "--max-items",
            "12",
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            sys.executable,
            "generation_two/tools/split_batch_simulation_queue.py",
            "--queue",
            str(queue_out),
            "--out-dir",
            str(chunks_dir),
            "--chunk-size",
            "5",
            "--summary-out",
            str(queue_summary),
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert len(_read_jsonl(candidate_out)) == 12
    assert len(_read_jsonl(queue_out)) == 12
    assert len(list(chunks_dir.glob("batch_simulation_queue_chunk_*.jsonl"))) == 3
    assert "Chunk Index" in queue_summary.read_text(encoding="utf-8")


def test_step17_tools_have_no_api_submission_or_db_imports():
    for path in [
        Path("generation_two/tools/build_batch_simulation_candidate_pool.py"),
        Path("generation_two/tools/build_batch_simulation_queue.py"),
        Path("generation_two/tools/split_batch_simulation_queue.py"),
        Path("generation_two/tools/filter_batch_simulation_results.py"),
    ]:
        source = path.read_text(encoding="utf-8")
        for token in ["import requests", "import sqlite3", "simulator_tester", "backtest_storage", ".submit_alpha(", "submit_alpha("]:
            assert token not in source
