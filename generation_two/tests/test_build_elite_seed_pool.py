import json
import os
import sqlite3
import subprocess
import sys
import time

from generation_two.tools.build_elite_seed_pool import build_elite_seed_pool, write_jsonl


def _make_db(path, schema=None, rows=()):
    conn = sqlite3.connect(path)
    if schema:
        conn.execute(schema)
    if rows:
        placeholders = ", ".join("?" for _ in rows[0])
        conn.executemany(f"INSERT INTO backtest_results VALUES ({placeholders})", rows)
    conn.commit()
    conn.close()


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_missing_db_returns_empty_result(tmp_path):
    result = build_elite_seed_pool(tmp_path / "missing.db")

    assert result["missing_db"] is True
    assert result["seed_records_written"] == 0
    assert result["family_records_written"] == 0


def test_empty_db_returns_empty_result(tmp_path):
    db_path = tmp_path / "empty.db"
    _make_db(db_path)

    result = build_elite_seed_pool(db_path)

    assert result["missing_table"] is True
    assert result["seed_records"] == []


def test_missing_optional_columns_do_not_crash(tmp_path):
    db_path = tmp_path / "partial.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (alpha_id TEXT, sharpe REAL)",
        [("alpha_1", 0.75)],
    )

    result = build_elite_seed_pool(db_path)

    assert result["source_rows"] == 1
    assert result["candidate_count"] == 1
    assert result["seed_records"][0]["alpha_id"] == "alpha_1"
    assert result["seed_records"][0]["expression"] == ""


def test_extracts_candidates_by_sharpe_fitness_and_quality_tag(tmp_path):
    db_path = tmp_path / "thresholds.db"
    _make_db(
        db_path,
        """
        CREATE TABLE backtest_results (
            id INTEGER,
            alpha_id TEXT,
            expression TEXT,
            sharpe REAL,
            fitness REAL,
            quality_tag TEXT
        )
        """,
        [
            (1, "sharpe_seed", "ts_rank(anl10_cpsfq1_smart_ests, 20)", 0.45, None, None),
            (2, "fitness_seed", "ts_delta(anl14_actual_value, 10)", 0.1, 0.6, None),
            (3, "tag_seed", "ts_zscore(mdl140_qes_sinc_neut, 20)", None, None, "elite"),
            (4, "weak", "ts_mean(unmapped_field, 20)", 0.2, 0.1, None),
        ],
    )

    result = build_elite_seed_pool(db_path, dedup=False)

    assert result["candidate_count"] == 3
    assert {record["alpha_id"] for record in result["seed_records"]} == {
        "sharpe_seed",
        "fitness_seed",
        "tag_seed",
    }


def test_deduplicates_same_family_and_keeps_best_seed(tmp_path):
    db_path = tmp_path / "dedup.db"
    _make_db(
        db_path,
        """
        CREATE TABLE backtest_results (
            id INTEGER,
            alpha_id TEXT,
            expression TEXT,
            sharpe REAL,
            fitness REAL
        )
        """,
        [
            (1, "weak", "ts_rank(anl10_cpsfq1_smart_ests, 20)", 0.45, 0.1),
            (2, "best", "ts_rank(anl10_cpsfq2_consensus, 20)", 0.85, 0.3),
            (3, "other", "ts_delta(anl14_actual_value, 10)", 0.55, 0.2),
        ],
    )

    result = build_elite_seed_pool(db_path)

    assert result["candidate_count"] == 3
    assert result["seed_records_written"] == 2
    assert result["family_records_written"] == 2
    assert result["duplicates_skipped"] == 1
    assert result["seed_records"][0]["alpha_id"] == "best"
    family = [record for record in result["family_records"] if record["kept_seed_id"] == "best"][0]
    assert family["count"] == 2
    assert family["best_sharpe"] == 0.85


def test_since_id_and_limit_are_supported(tmp_path):
    db_path = tmp_path / "since.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, alpha_id TEXT, expression TEXT, sharpe REAL)",
        [
            (1, "old", "ts_rank(anl10_cpsfq1_smart_ests, 20)", 0.9),
            (2, "mid", "ts_delta(anl14_actual_value, 10)", 0.8),
            (3, "new", "ts_zscore(mdl140_qes_sinc_neut, 20)", 0.7),
        ],
    )

    result = build_elite_seed_pool(db_path, since_id=1, limit=1, dedup=False)

    assert result["source_rows"] == 1
    assert result["seed_records"][0]["alpha_id"] == "new"


def test_write_jsonl_safely(tmp_path):
    out_path = tmp_path / "elite_seed_pool.jsonl"
    records = [{"alpha_id": "a1", "quality_score": 1.0}, {"alpha_id": "a2", "quality_score": 0.5}]

    write_jsonl(out_path, records)

    assert _read_jsonl(out_path) == records
    assert not (tmp_path / "elite_seed_pool.jsonl.tmp").exists()


def test_cli_writes_seed_and_family_jsonl(tmp_path):
    db_path = tmp_path / "cli.db"
    out_path = tmp_path / "elite_seed_pool.jsonl"
    family_path = tmp_path / "family_memory.jsonl"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, alpha_id TEXT, expression TEXT, sharpe REAL)",
        [(1, "a1", "ts_rank(anl10_cpsfq1_smart_ests, 20)", 0.8)],
    )

    result = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/build_elite_seed_pool.py",
            "--db",
            str(db_path),
            "--out",
            str(out_path),
            "--family-out",
            str(family_path),
            "--min-sharpe",
            "0.4",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Seed records written: 1" in result.stdout
    assert _read_jsonl(out_path)[0]["alpha_id"] == "a1"
    assert _read_jsonl(family_path)[0]["count"] == 1


def test_malformed_raw_data_is_ignored_safely(tmp_path):
    db_path = tmp_path / "raw.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, alpha_id TEXT, expression TEXT, sharpe REAL, raw_data TEXT)",
        [(1, "a1", "ts_rank(anl10_cpsfq1_smart_ests, 20)", 0.8, "{not-json")],
    )

    result = build_elite_seed_pool(db_path)

    assert result["candidate_count"] == 1
    assert result["malformed_raw_data_count"] == 1


def test_no_db_modification(tmp_path):
    db_path = tmp_path / "readonly.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, alpha_id TEXT, expression TEXT, sharpe REAL)",
        [(1, "a1", "ts_rank(anl10_cpsfq1_smart_ests, 20)", 0.8)],
    )
    before = os.stat(db_path)
    time.sleep(0.01)

    result = build_elite_seed_pool(db_path)

    after = os.stat(db_path)
    assert result["seed_records_written"] == 1
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
