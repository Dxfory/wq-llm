import json
import os
import sqlite3
import subprocess
import sys
import time

from generation_two.core.ra_quality_gate import score_alpha_record
from generation_two.tools.score_ra_quality import score_ra_quality, write_jsonl


def _make_db(path, rows=(), schema=None):
    conn = sqlite3.connect(path)
    conn.execute(
        schema
        or """
        CREATE TABLE backtest_results (
            id INTEGER,
            alpha_id TEXT,
            template TEXT,
            sharpe REAL,
            fitness REAL,
            returns REAL,
            turnover REAL,
            drawdown REAL,
            margin REAL,
            longCount INTEGER,
            shortCount INTEGER,
            success INTEGER,
            error_message TEXT,
            checks TEXT,
            raw_data TEXT,
            created_at TEXT
        )
        """
    )
    if rows:
        placeholders = ", ".join("?" for _ in rows[0])
        conn.executemany(f"INSERT INTO backtest_results VALUES ({placeholders})", rows)
    conn.commit()
    conn.close()


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_high_sharpe_becomes_elite_seed_candidate():
    record = score_alpha_record(
        {
            "id": 1,
            "alpha_id": "a1",
            "template": "ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 20)",
            "sharpe": 1.25,
            "fitness": 0.8,
            "returns": 0.12,
            "turnover": 0.2,
            "longCount": 100,
            "shortCount": 96,
            "success": 1,
        }
    )

    assert record["action"] == "elite_seed_candidate"
    assert record["quality_score"] > 0.75
    assert record["risk_score"] <= 0.45


def test_low_positive_sharpe_becomes_mutate_light_or_observe():
    record = score_alpha_record(
        {
            "id": 2,
            "template": "rank(annual_basic_eps_value_fast_d1)",
            "sharpe": 0.2,
            "fitness": 0.05,
            "returns": 0.02,
            "turnover": 0.3,
            "success": 1,
        },
        feedback_labels=["low_fitness"],
    )

    assert record["action"] in {"mutate_light", "observe"}


def test_malformed_expression_becomes_reject():
    record = score_alpha_record(
        {"id": 3, "template": "ts_rank(anl14_actual_value_cfps_fy0, 20", "sharpe": 1.4, "success": 1},
        feedback_labels=["malformed_expression"],
    )

    assert record["action"] == "reject"
    assert record["quality_score"] < 0.5


def test_unknown_operator_becomes_reject():
    record = score_alpha_record(
        {"id": 4, "template": "unknown_operator(close)", "sharpe": 1.2, "success": 1},
        feedback_labels=["unknown_operator"],
    )

    assert record["action"] == "reject"


def test_runtime_timeout_increases_risk():
    clean = score_alpha_record({"id": 5, "template": "rank(close)", "sharpe": 0.8, "success": 1})
    risky = score_alpha_record(
        {"id": 5, "template": "rank(close)", "sharpe": 0.8, "success": 1},
        feedback_labels=["runtime_timeout"],
    )

    assert risky["risk_score"] > clean["risk_score"]


def test_high_turnover_increases_risk():
    record = score_alpha_record(
        {"id": 6, "template": "rank(close)", "sharpe": 0.7, "turnover": 0.9, "success": 1},
        feedback_labels=["high_turnover"],
    )

    assert record["risk_score"] >= 0.35
    assert "high_turnover" in record["feedback_labels"]


def test_weight_concentration_increases_risk():
    record = score_alpha_record(
        {"id": 7, "template": "rank(close)", "sharpe": 0.7, "success": 1},
        feedback_labels=["weight_concentration"],
    )

    assert record["risk_score"] >= 0.25


def test_negative_sharpe_below_minus_one_can_be_inverse_candidate():
    record = score_alpha_record(
        {"id": 8, "template": "ts_delta(annual_basic_eps_value_fast_d1, 20)", "sharpe": -1.2, "success": 1}
    )

    assert record["inverse_candidate"] is True
    assert record["action"] == "observe"


def test_pass_pending_feedback_is_not_required():
    record = score_alpha_record(
        {"id": 9, "template": "rank(close)", "sharpe": 0.6, "success": 1},
        feedback_labels=[],
    )

    assert record["feedback_labels"] == []
    assert "no failure feedback labels" in record["reasons"]


def test_missing_db_handled_safely(tmp_path):
    result = score_ra_quality(tmp_path / "missing.db", feedback_path=tmp_path / "missing_feedback.jsonl")

    assert result["missing_db"] is True
    assert result["rows_scored"] == 0
    assert result["quality_records"] == []


def test_missing_feedback_handled_safely(tmp_path):
    db_path = tmp_path / "results.db"
    _make_db(
        db_path,
        [
            (
                1,
                "a1",
                "rank(close)",
                0.8,
                0.2,
                0.05,
                0.2,
                0.01,
                0.1,
                100,
                99,
                1,
                "",
                "",
                "",
                "2026-01-01",
            )
        ],
    )

    result = score_ra_quality(db_path, feedback_path=tmp_path / "missing_feedback.jsonl")

    assert result["rows_scored"] == 1
    assert result["quality_records"][0]["feedback_labels"] == []


def test_feedback_file_labels_are_joined_by_source_row_id(tmp_path):
    db_path = tmp_path / "feedback_join.db"
    feedback = tmp_path / "failure_feedback.jsonl"
    _make_db(
        db_path,
        [(1, "a1", "rank(close)", 0.8, 0.2, 0.05, 0.9, 0.01, 0.1, 100, 99, 1, "", "", "", "2026-01-01")],
    )
    write_jsonl(feedback, [{"source_row_id": 1, "alpha_id": "a1", "failure_label": "high_turnover"}])

    result = score_ra_quality(db_path, feedback_path=feedback)

    assert result["quality_records"][0]["feedback_labels"] == ["high_turnover"]


def test_writes_valid_jsonl(tmp_path):
    out = tmp_path / "ra_quality_scores.jsonl"
    records = [{"source_row_id": 1, "quality_score": 0.7, "risk_score": 0.2, "action": "observe"}]

    write_jsonl(out, records)

    assert _read_jsonl(out) == records
    assert not (tmp_path / "ra_quality_scores.jsonl.tmp").exists()


def test_cli_writes_quality_scores(tmp_path):
    db_path = tmp_path / "cli.db"
    feedback = tmp_path / "failure_feedback.jsonl"
    out = tmp_path / "ra_quality_scores.jsonl"
    _make_db(
        db_path,
        [(1, "a1", "rank(close)", 0.8, 0.2, 0.05, 0.2, 0.01, 0.1, 100, 99, 1, "", "", "", "2026-01-01")],
    )
    write_jsonl(feedback, [])

    result = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/score_ra_quality.py",
            "--db",
            str(db_path),
            "--feedback",
            str(feedback),
            "--out",
            str(out),
            "--limit",
            "10",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Rows scored: 1" in result.stdout
    assert len(_read_jsonl(out)) == 1


def test_does_not_modify_db(tmp_path):
    db_path = tmp_path / "readonly.db"
    _make_db(
        db_path,
        [(1, "a1", "rank(close)", 0.8, 0.2, 0.05, 0.2, 0.01, 0.1, 100, 99, 1, "", "", "", "2026-01-01")],
    )
    before = os.stat(db_path)
    time.sleep(0.01)

    result = score_ra_quality(db_path, feedback_path=tmp_path / "missing.jsonl")

    after = os.stat(db_path)
    assert result["rows_scored"] == 1
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
