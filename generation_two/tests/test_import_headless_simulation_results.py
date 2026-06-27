import json
from pathlib import Path

from generation_two.tools.import_headless_simulation_results import (
    import_headless_simulation_results,
    main,
)


FIXED_TIME = "2026-05-21T00:00:00Z"


def _settings(decay=4):
    return {
        "region": "USA",
        "universe": "TOP3000",
        "delay": 1,
        "neutralization": "SUBINDUSTRY",
        "decay": decay,
        "truncation": 0.08,
        "pasteurization": "ON",
        "nanHandling": "OFF",
        "unitHandling": "VERIFY",
        "language": "FASTEXPR",
        "instrumentType": "EQUITY",
    }


def _success(queue_id="queue_001", alpha_id="alpha_001", decay=4):
    return {
        "queue_id": queue_id,
        "candidate_id": queue_id.replace("queue", "cand"),
        "alpha_id": alpha_id,
        "expression": "rank(ts_zscore(anl10_cpsnormal_increase_fy1, 50))",
        "settings": _settings(decay=decay),
        "simulation_status": "completed",
        "sharpe": 1.8,
        "fitness": 1.1,
        "returns": 0.12,
        "turnover": 0.28,
        "drawdown": 0.04,
        "margin": 0.0012,
    }


def _write_chunk(input_dir: Path, rows: list[dict], name="batch_simulation_results_chunk_0001.jsonl"):
    input_dir.mkdir(parents=True, exist_ok=True)
    path = input_dir / name
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_importer_generates_expected_output_files(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "memory"
    report = tmp_path / "reports" / "summary.md"
    _write_chunk(
        input_dir,
        [
            _success(),
            {
                **_success(queue_id="queue_timeout", alpha_id="", decay=0),
                "simulation_status": "timeout",
                "error_message": "simulation_runtime_timeout",
                "sharpe": 0,
                "fitness": 0,
            },
            {
                **_success(queue_id="queue_bad", alpha_id="", decay=8),
                "simulation_status": "failed",
                "error_message": "FASTEXPR compile error",
            },
        ],
    )

    result = import_headless_simulation_results(
        input_dir=input_dir,
        output_dir=output_dir,
        report_path=report,
        imported_at=FIXED_TIME,
    )

    assert result.summary["normalized_count"] == 3
    assert (output_dir / "headless_simulation_results_normalized.jsonl").exists()
    assert (output_dir / "headless_successful_alpha_memory.jsonl").exists()
    assert (output_dir / "headless_rejected_alpha_memory.jsonl").exists()
    assert (output_dir / "headless_timeout_alpha_memory.jsonl").exists()
    assert report.exists()
    assert len(_read_jsonl(output_dir / "headless_successful_alpha_memory.jsonl")) == 1
    assert len(_read_jsonl(output_dir / "headless_timeout_alpha_memory.jsonl")) == 1
    assert len(_read_jsonl(output_dir / "headless_rejected_alpha_memory.jsonl")) == 1


def test_dry_run_row_skipped_by_default(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "memory"
    _write_chunk(input_dir, [{**_success(alpha_id=""), "simulation_status": "dry_run_planned", "raw_result_summary": {"mode": "dry_run"}}])

    result = import_headless_simulation_results(
        input_dir=input_dir,
        output_dir=output_dir,
        report_path=tmp_path / "report.md",
        imported_at=FIXED_TIME,
    )

    assert result.summary["dry_run_skipped"] == 1
    assert result.summary["normalized_count"] == 0


def test_dry_run_row_included_with_flag(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "memory"
    _write_chunk(input_dir, [{**_success(alpha_id=""), "simulation_status": "dry_run_planned", "raw_result_summary": {"mode": "dry_run"}}])

    result = import_headless_simulation_results(
        input_dir=input_dir,
        output_dir=output_dir,
        report_path=tmp_path / "report.md",
        include_dry_run=True,
        imported_at=FIXED_TIME,
    )

    assert result.summary["dry_run_skipped"] == 0
    assert result.summary["normalized_count"] == 1
    assert result.normalized_records[0]["normalized_status"] == "dry_run"


def test_duplicate_candidate_hash_deduped(tmp_path):
    input_dir = tmp_path / "input"
    _write_chunk(input_dir, [_success(queue_id="queue_a", alpha_id="alpha_a"), _success(queue_id="queue_b", alpha_id="alpha_b")])

    result = import_headless_simulation_results(
        input_dir=input_dir,
        output_dir=tmp_path / "memory",
        report_path=tmp_path / "report.md",
        imported_at=FIXED_TIME,
    )

    assert result.summary["normalized_count"] == 1
    assert result.summary["duplicate_candidate_hash_skipped"] == 1


def test_same_expression_different_settings_not_deduped(tmp_path):
    input_dir = tmp_path / "input"
    _write_chunk(input_dir, [_success(queue_id="queue_a", alpha_id="alpha_a", decay=0), _success(queue_id="queue_b", alpha_id="alpha_b", decay=8)])

    result = import_headless_simulation_results(
        input_dir=input_dir,
        output_dir=tmp_path / "memory",
        report_path=tmp_path / "report.md",
        imported_at=FIXED_TIME,
    )

    assert result.summary["normalized_count"] == 2
    assert result.normalized_records[0]["candidate_hash"] != result.normalized_records[1]["candidate_hash"]


def test_importer_dry_run_does_not_write_final_memory_files(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "memory"
    report = tmp_path / "report.md"
    _write_chunk(input_dir, [_success()])

    result = import_headless_simulation_results(
        input_dir=input_dir,
        output_dir=output_dir,
        report_path=report,
        dry_run=True,
        imported_at=FIXED_TIME,
    )

    assert result.summary["normalized_count"] == 1
    assert not (output_dir / "headless_simulation_results_normalized.jsonl").exists()
    assert not report.exists()


def test_cli_dry_run_prints_summary_without_writing(tmp_path, capsys):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "memory"
    _write_chunk(input_dir, [_success()])

    code = main(
        [
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--report-path",
            str(tmp_path / "report.md"),
            "--dry-run",
        ]
    )

    assert code == 0
    assert "Headless result import mode: dry-run" in capsys.readouterr().out
    assert not (output_dir / "headless_simulation_results_normalized.jsonl").exists()
