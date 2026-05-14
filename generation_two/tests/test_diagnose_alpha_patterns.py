import json
import os
import sqlite3
import subprocess
import sys
import time

from generation_two.tools.diagnose_alpha_patterns import (
    diagnose_patterns,
    extract_fields,
    extract_lookbacks,
    extract_operators,
    infer_field_family,
    parse_expression,
)


def _make_db(path, schema, rows=()):
    conn = sqlite3.connect(path)
    conn.execute(schema)
    if rows:
        placeholders = ", ".join("?" for _ in rows[0])
        conn.executemany(f"INSERT INTO backtest_results VALUES ({placeholders})", rows)
    conn.commit()
    conn.close()


def _stat_by_value(stats, value):
    for stat in stats:
        if stat["value"] == value:
            return stat
    raise AssertionError(f"missing stat value {value!r}: {stats}")


def test_missing_db_returns_safe_report(tmp_path):
    report = diagnose_patterns(tmp_path / "missing.db")

    assert report["missing_db"] is True
    assert report["total_rows"] == 0
    assert report["operator_performance"] == []
    assert report["recommendations"]


def test_empty_db_returns_safe_report(tmp_path):
    db_path = tmp_path / "empty.db"
    sqlite3.connect(db_path).close()

    report = diagnose_patterns(db_path)

    assert report["missing_table"] is True
    assert report["total_rows"] == 0


def test_missing_optional_columns_do_not_crash(tmp_path):
    db_path = tmp_path / "partial.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (alpha_id TEXT, sharpe REAL)",
        [("alpha_1", 0.75)],
    )

    report = diagnose_patterns(db_path)

    assert report["total_rows"] == 1
    assert report["rows_with_sharpe"] == 1
    assert report["top_alpha_records"][0]["alpha_id"] == "alpha_1"


def test_malformed_expression_is_handled_safely(tmp_path):
    db_path = tmp_path / "malformed.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (alpha_id TEXT, expression TEXT, sharpe REAL)",
        [("bad_1", "ts_rank(anl10_cpsfq1_smart_ests_v1_2357, )", -0.2)],
    )

    report = diagnose_patterns(db_path)

    assert report["total_rows"] == 1
    assert report["operator_performance"][0]["value"] == "ts_rank"
    assert report["field_family_performance"][0]["value"] == "analyst quarterly forecast"


def test_parsing_operators_fields_lookbacks_and_families():
    expression = "rank(ts_zscore(ts_corr(anl10_cpsfq1_smart_ests_v1_2357, mdl140_score, 20), 10))"

    assert extract_operators(expression) == ["rank", "ts_zscore", "ts_corr"]
    assert extract_fields(expression) == ["anl10_cpsfq1_smart_ests_v1_2357", "mdl140_score"]
    assert extract_lookbacks(expression) == [20, 10]

    parsed = parse_expression(expression)
    assert parsed["template_family"] == "pairwise_relationship"
    assert parsed["field_families"] == ["analyst quarterly forecast", "model/qes score"]


def test_field_family_rules():
    assert infer_field_family("anl10_cpsfq1_smart_ests") == "analyst quarterly forecast"
    assert infer_field_family("anl10_cpsfy1_forecast") == "analyst yearly forecast"
    assert infer_field_family("anl10_bpsfq1_consensus") == "analyst quarterly balance-sheet forecast"
    assert infer_field_family("anl10_bpsfy1_consensus_4306") == "analyst yearly balance-sheet forecast"
    assert infer_field_family("anl10_bpsff_4316") == "analyst balance-sheet forecast"
    assert infer_field_family("anl10_cpsnormal_decrease_fq1") == "analyst normal forecast"
    assert infer_field_family("anl10_cpsinnovation_score") == "innovation score"
    assert infer_field_family("anl14_value_actual") == "actual/value/fundamental actual"
    assert infer_field_family("annual_basic_assets") == "annual fundamental"
    assert infer_field_family("mdl140_qes_score") == "model/qes score"
    assert infer_field_family("mdl140_qes_sinc_neut") == "model/qes score"
    assert infer_field_family("standalone_qes_field") == "model/qes score"
    assert infer_field_family("sinc_alpha_score") == "model/qes score"
    assert infer_field_family("credit_risk_coverage_score_main") == "risk/credit score"
    assert infer_field_family("credit_risk_growth_score_main") == "risk/credit score"
    assert infer_field_family("operating_leverage") == "financial strength"
    assert infer_field_family("pred_surps_eps") == "earnings surprise"
    assert infer_field_family("sales_revenue_growth") == "growth"
    assert infer_field_family("roe_ebitda_margin") == "quality/profitability"
    assert infer_field_family("bvps_book_value_yield") == "value/valuation"
    assert infer_field_family("close_volume_vwap_return") == "price/volume"
    assert infer_field_family("annual_basic_eps_value_fast_d1") == "annual fundamental"
    assert infer_field_family("totally_other_field") == "unknown"


def test_required_refined_field_examples_parse_into_expected_families():
    expression = (
        "add(anl10_bpsfy1_consensus_4306, anl10_bpsff_4316, "
        "credit_risk_coverage_score_main, credit_risk_growth_score_main, "
        "anl10_cpsnormal_decrease_fq1, mdl140_qes_sinc_neut, "
        "annual_basic_eps_value_fast_d1)"
    )

    parsed = parse_expression(expression)

    assert parsed["field_families"] == [
        "analyst balance-sheet forecast",
        "analyst normal forecast",
        "analyst yearly balance-sheet forecast",
        "annual fundamental",
        "model/qes score",
        "risk/credit score",
    ]


def test_computing_operator_stats(tmp_path):
    db_path = tmp_path / "operators.db"
    _make_db(
        db_path,
        """
        CREATE TABLE backtest_results (
            id INTEGER,
            alpha_id TEXT,
            expression TEXT,
            sharpe REAL
        )
        """,
        [
            (1, "a1", "ts_rank(anl10_cpsfq1_smart_ests, 20)", 1.0),
            (2, "a2", "ts_rank(anl10_cpsfq2_smart_ests, 20)", 0.5),
            (3, "a3", "ts_min(anl14_value_actual, 5)", -0.6),
        ],
    )

    report = diagnose_patterns(db_path, limit=10)
    rank_stat = _stat_by_value(report["operator_performance"], "ts_rank")
    min_stat = _stat_by_value(report["operator_performance"], "ts_min")

    assert rank_stat["count"] == 2
    assert rank_stat["avg_sharpe"] == 0.75
    assert min_stat["negative_count"] == 1


def test_computing_field_family_stats(tmp_path):
    db_path = tmp_path / "families.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (expression TEXT, sharpe REAL)",
        [
            ("ts_rank(anl10_cpsfq1_smart_ests, 20)", 1.0),
            ("ts_delta(anl10_cpsfq2_smart_ests, 10)", 0.2),
            ("ts_rank(mdl140_score, 20)", -1.0),
        ],
    )

    report = diagnose_patterns(db_path, limit=10)
    analyst = _stat_by_value(report["field_family_performance"], "analyst quarterly forecast")
    model = _stat_by_value(report["field_family_performance"], "model/qes score")

    assert analyst["count"] == 2
    assert analyst["avg_sharpe"] == 0.6
    assert model["avg_sharpe"] == -1.0


def test_recommendations_and_bad_patterns(tmp_path):
    db_path = tmp_path / "recommendations.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (expression TEXT, sharpe REAL)",
        [
            ("ts_rank(anl10_cpsfq1_smart_ests, 20)", 1.0),
            ("ts_rank(anl10_cpsfq2_smart_ests, 20)", 0.8),
            ("ts_min(mdl140_score, 5)", -0.5),
            ("ts_min(mdl140_qes, 5)", -0.7),
            ("ts_corr(mdl140_score, anl14_value_actual, 60)", -0.9),
            ("ts_corr(mdl140_qes, anl14_value_actual, 60)", -0.3),
        ],
    )

    report = diagnose_patterns(db_path, limit=10, min_count=2)
    recommendations = "\n".join(report["recommendations"])

    assert "Increase tested share of operators: ts_rank" in recommendations
    assert "Reduce or review operators:" in recommendations
    assert "Heavy operator warning" in recommendations
    assert "ts_min/ts_max warning" in recommendations
    assert any(pattern["pattern_scope"] == "operator" for pattern in report["candidate_bad_patterns"])
    assert any(pattern["pattern_scope"] == "field_family" for pattern in report["candidate_bad_patterns"])


def test_since_id_and_limit(tmp_path):
    db_path = tmp_path / "since.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, expression TEXT, sharpe REAL)",
        [
            (1, "ts_rank(anl10_cpsfq1_smart_ests, 20)", 1.0),
            (2, "ts_rank(anl10_cpsfq2_smart_ests, 20)", 0.8),
            (3, "ts_delta(anl14_value_actual, 10)", -0.3),
        ],
    )

    report = diagnose_patterns(db_path, limit=1, since_id=1)

    assert report["total_rows"] == 1
    assert report["top_alpha_records"][0]["id"] == 3


def test_cli_writes_json_report(tmp_path):
    db_path = tmp_path / "cli.db"
    out_path = tmp_path / "pattern_diagnosis_latest.json"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (alpha_id TEXT, expression TEXT, sharpe REAL)",
        [("a1", "ts_rank(anl10_cpsfq1_smart_ests, 20)", 0.5)],
    )

    result = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/diagnose_alpha_patterns.py",
            "--db",
            str(db_path),
            "--limit",
            "30",
            "--out",
            str(out_path),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    stdout_payload = json.loads(result.stdout)
    file_payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert stdout_payload["total_rows"] == 1
    assert file_payload["best_sharpe"] == 0.5


def test_no_db_modification(tmp_path):
    db_path = tmp_path / "readonly.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, expression TEXT, sharpe REAL)",
        [(1, "ts_rank(anl10_cpsfq1_smart_ests, 20)", 1.0)],
    )
    before_stat = os.stat(db_path)
    time.sleep(0.01)

    report = diagnose_patterns(db_path)

    after_stat = os.stat(db_path)
    assert report["total_rows"] == 1
    assert after_stat.st_size == before_stat.st_size
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns
