import json
import sqlite3

from generation_two.core.alpha_memory_bank import AlphaMemoryBank, build_bad_pattern_records, quality_tag
from generation_two.core.result_analyzer import ResultAnalyzer


def _read_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _make_db(path, rows):
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE backtest_results (
            alpha_id TEXT,
            expression TEXT,
            sharpe REAL,
            status TEXT,
            completed_at TEXT
        )
        """
    )
    conn.executemany("INSERT INTO backtest_results VALUES (?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()


def test_quality_tags():
    assert quality_tag(1.0) == "elite"
    assert quality_tag(0.1) == "promising"
    assert quality_tag(-0.5) == "reverse_candidate"
    assert quality_tag(-0.1) == "weak"
    assert quality_tag(None) == "unknown"


def test_memory_bank_appends_records(tmp_path):
    db_path = tmp_path / "results.db"
    _make_db(db_path, [("a1", "ts_rank(sales, 20)", 0.8, "completed", "2026-01-01")])
    summary = ResultAnalyzer(db_path).analyze()

    result = AlphaMemoryBank(tmp_path / "memory").write_from_summary(summary, db_path=str(db_path))

    assert result["records_added"] == 1
    records = _read_jsonl(tmp_path / "memory" / "alpha_memory_bank.jsonl")
    assert records[0]["alpha_id"] == "a1"
    assert records[0]["labels"]["quality_tag"] == "promising"


def test_memory_bank_deduplicates_by_alpha_key(tmp_path):
    db_path = tmp_path / "results.db"
    _make_db(
        db_path,
        [
            ("a1", "ts_rank(sales, 20)", 0.8, "completed", "2026-01-01"),
            ("a1", "ts_rank(sales, 20)", 0.9, "completed", "2026-01-02"),
        ],
    )
    summary = ResultAnalyzer(db_path).analyze()
    bank = AlphaMemoryBank(tmp_path / "memory")

    first = bank.write_from_summary(summary, db_path=str(db_path))
    second = bank.write_from_summary(summary, db_path=str(db_path))

    assert first["records_added"] == 1
    assert second["records_added"] == 0
    assert len(_read_jsonl(tmp_path / "memory" / "alpha_memory_bank.jsonl")) == 1


def test_negative_sharpe_creates_reverse_candidate(tmp_path):
    db_path = tmp_path / "results.db"
    _make_db(db_path, [("a1", "ts_delta(sales, 20)", -0.7, "completed", "2026-01-01")])
    summary = ResultAnalyzer(db_path).analyze()

    AlphaMemoryBank(tmp_path / "memory").write_from_summary(summary, db_path=str(db_path))

    record = _read_jsonl(tmp_path / "memory" / "alpha_memory_bank.jsonl")[0]
    assert record["labels"]["quality_tag"] == "reverse_candidate"
    assert record["labels"]["reverse_candidate"] is True


def test_bad_patterns_generated_for_repeated_weak_patterns(tmp_path):
    db_path = tmp_path / "results.db"
    _make_db(
        db_path,
        [
            ("a1", "ts_rank(sales, 20)", -0.1, "completed", "2026-01-01"),
            ("a2", "ts_rank(assets, 20)", -0.2, "completed", "2026-01-02"),
            ("a3", "ts_rank(cashflow, 20)", -0.3, "completed", "2026-01-03"),
        ],
    )
    summary = ResultAnalyzer(db_path).analyze()
    bad_patterns = build_bad_pattern_records(summary)

    assert any(
        record["pattern_scope"] == "operator" and record["pattern_value"] == "ts_rank"
        for record in bad_patterns
    )

    result = AlphaMemoryBank(tmp_path / "memory").write_from_summary(summary, db_path=str(db_path))
    assert result["bad_patterns_added"] >= 1
    stored = _read_jsonl(tmp_path / "memory" / "bad_patterns.jsonl")
    assert any(record["pattern_value"] == "ts_rank" for record in stored)


def test_memory_bank_handles_missing_expression(tmp_path):
    db_path = tmp_path / "missing_expression.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE backtest_results (alpha_id TEXT, sharpe REAL)")
    conn.execute("INSERT INTO backtest_results VALUES ('a1', 0.2)")
    conn.commit()
    conn.close()

    summary = ResultAnalyzer(db_path).analyze()
    result = AlphaMemoryBank(tmp_path / "memory").write_from_summary(summary, db_path=str(db_path))

    assert result["records_added"] == 1
    record = _read_jsonl(tmp_path / "memory" / "alpha_memory_bank.jsonl")[0]
    assert record["alpha_id"] == "a1"
    assert record["expression"] == ""
