import json
import sqlite3
import subprocess
import sys

from generation_two.core.result_analyzer import (
    ResultAnalyzer,
    extract_field_names,
    extract_lookbacks,
    extract_operator_names,
    infer_template_family,
)


def test_missing_db_returns_safe_empty_summary(tmp_path):
    summary = ResultAnalyzer(tmp_path / "missing.db").analyze()

    assert summary["missing_db"] is True
    assert summary["total_rows"] == 0
    assert summary["top_alpha_records"] == []


def test_empty_db_returns_safe_summary(tmp_path):
    db_path = tmp_path / "empty.db"
    sqlite3.connect(db_path).close()

    summary = ResultAnalyzer(db_path).analyze()

    assert summary["missing_table"] is True
    assert summary["total_rows"] == 0


def test_missing_optional_columns_do_not_crash(tmp_path):
    db_path = tmp_path / "partial.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE backtest_results (alpha_id TEXT, sharpe REAL)")
    conn.execute("INSERT INTO backtest_results VALUES (?, ?)", ("alpha_1", 0.75))
    conn.commit()
    conn.close()

    summary = ResultAnalyzer(db_path).analyze()

    assert summary["total_rows"] == 1
    assert summary["rows_with_sharpe"] == 1
    assert summary["top_alpha_records"][0]["alpha_id"] == "alpha_1"


def test_expression_parser_extracts_operators_fields_and_lookbacks():
    expression = "rank(ts_zscore(ts_corr(field_a, field_b, 20), 10))"

    assert extract_operator_names(expression) == ["rank", "ts_zscore", "ts_corr"]
    assert extract_field_names(expression) == ["field_a", "field_b"]
    assert extract_lookbacks(expression) == [20, 10]


def test_template_family_inference_for_common_phase_c_patterns():
    assert infer_template_family("ts_rank(field, 20)") == "time_series_rank"
    assert infer_template_family("ts_delta(field, 10)") == "momentum_delta"
    assert infer_template_family("ts_corr(field_a, field_b, 20)") == "pairwise_relationship"
    assert infer_template_family("reverse(ts_delta(field, 20))") == "momentum_delta"


def test_analyzer_computes_summary_stats(tmp_path):
    db_path = tmp_path / "results.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE backtest_results (
            alpha_id TEXT,
            expression TEXT,
            sharpe REAL,
            status TEXT,
            region TEXT,
            completed_at TEXT
        )
        """
    )
    rows = [
        ("a1", "ts_rank(sales, 20)", 1.2, "completed", "USA", "2026-01-01"),
        ("a2", "ts_delta(assets, 10)", -0.7, "completed", "USA", "2026-01-02"),
        ("a3", "ts_corr(sales, assets, 20)", -0.2, "completed", "USA", "2026-01-03"),
    ]
    conn.executemany("INSERT INTO backtest_results VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

    summary = ResultAnalyzer(db_path).analyze()

    assert summary["total_rows"] == 3
    assert summary["completed_results"] == 3
    assert summary["positive_sharpe_count"] == 1
    assert summary["negative_sharpe_count"] == 2
    assert summary["best_sharpe"] == 1.2
    assert summary["worst_sharpe"] == -0.7
    assert len(summary["reverse_candidates"]) == 1
    assert summary["operator_stats"]["ts_rank"]["count"] == 1
    assert summary["lookback_stats"]["20"]["count"] == 2


def test_cli_can_run_with_temporary_db(tmp_path):
    db_path = tmp_path / "cli.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE backtest_results (alpha_id TEXT, expression TEXT, sharpe REAL)")
    conn.execute("INSERT INTO backtest_results VALUES ('a1', 'ts_rank(sales, 20)', 0.5)")
    conn.commit()
    conn.close()

    result = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/analyze_backtest_results.py",
            "--db",
            str(db_path),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert payload["total_rows"] == 1
    assert payload["best_sharpe"] == 0.5
