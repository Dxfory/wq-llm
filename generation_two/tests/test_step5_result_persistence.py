import os
import sqlite3
from pathlib import Path

from generation_two.core.result_analyzer import ResultAnalyzer
from generation_two.core.runtime_generation_stats import get_runtime_generation_stats
from generation_two.core.simulator_tester import SimulationResult, SimulationSettings
from generation_two.storage.backtest_storage import BacktestStorage, resolve_backtest_db_path


def _result(alpha_id="alpha_step5_1", success=True, **overrides):
    data = {
        "template": "ts_rank(close, 20)",
        "region": "USA",
        "settings": SimulationSettings(region="USA", universe="TOP3000", neutralization="INDUSTRY"),
        "success": success,
        "alpha_id": alpha_id,
        "sharpe": 1.25,
        "returns": 0.08,
        "fitness": 0.72,
        "turnover": 0.31,
        "drawdown": 0.04,
        "margin": 0.002,
    }
    data.update(overrides)
    return SimulationResult(**data)


def test_successful_step5_result_is_inserted_and_analyzer_sees_it(tmp_path):
    db_path = tmp_path / "step5_results.db"
    storage = BacktestStorage(str(db_path))

    outcome = storage.store_step5_simulation_result(_result(), simulation_url="https://example.test/sim/1")

    assert outcome["stored"] is True
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT alpha_id, template, region, sharpe, returns, fitness, success, raw_data FROM backtest_results"
    ).fetchone()
    conn.close()
    assert row[:7] == ("alpha_step5_1", "ts_rank(close, 20)", "USA", 1.25, 0.08, 0.72, 1)
    assert "https://example.test/sim/1" in row[7]

    summary = ResultAnalyzer(db_path).analyze()
    assert summary["total_rows"] == 1
    assert summary["completed_results"] == 1
    assert summary["rows_with_sharpe"] == 1


def test_timeout_result_is_not_stored_as_completed_success(tmp_path):
    stats = get_runtime_generation_stats()
    stats.reset()
    storage = BacktestStorage(str(tmp_path / "timeouts.db"))
    timeout = _result(
        alpha_id="",
        success=False,
        error_message="simulation_runtime_timeout",
        error_classification="simulation_runtime_timeout",
    )

    outcome = storage.store_step5_simulation_result(timeout)

    assert outcome["stored"] is False
    assert outcome["reason"] == "simulation_runtime_timeout"
    assert ResultAnalyzer(storage.db_path).analyze()["total_rows"] == 0
    assert stats.snapshot()["step5_result_timeout_not_persisted"] == 1


def test_missing_alpha_id_result_is_not_stored_as_completed_success(tmp_path):
    stats = get_runtime_generation_stats()
    stats.reset()
    storage = BacktestStorage(str(tmp_path / "missing_alpha.db"))

    outcome = storage.store_step5_simulation_result(_result(alpha_id="", success=True))

    assert outcome["stored"] is False
    assert outcome["reason"] == "missing_alpha_id"
    assert ResultAnalyzer(storage.db_path).analyze()["total_rows"] == 0
    assert stats.snapshot()["step5_result_missing_alpha_id_not_persisted"] == 1


def test_duplicate_alpha_id_is_handled_explicitly(tmp_path):
    stats = get_runtime_generation_stats()
    stats.reset()
    storage = BacktestStorage(str(tmp_path / "duplicates.db"))

    first = storage.store_step5_simulation_result(_result(alpha_id="dup_alpha"))
    duplicate = storage.store_step5_simulation_result(_result(alpha_id="dup_alpha", sharpe=2.0))

    assert first["stored"] is True
    assert duplicate["stored"] is False
    assert duplicate["reason"] == "duplicate_alpha_id"
    conn = sqlite3.connect(storage.db_path)
    count, sharpe = conn.execute("SELECT COUNT(*), MAX(sharpe) FROM backtest_results").fetchone()
    conn.close()
    assert count == 1
    assert sharpe == 1.25
    assert stats.snapshot()["step5_result_duplicate_skipped"] == 1


def test_db_path_resolution_points_to_expected_file(tmp_path):
    explicit = tmp_path / "explicit.db"
    assert resolve_backtest_db_path(str(explicit)) == str(explicit)
    default_path = Path(resolve_backtest_db_path("generation_two_backtests.db"))
    assert default_path.name == "generation_two_backtests.db"
    assert default_path.parent == Path(__file__).resolve().parents[2]


def test_missing_optional_metrics_store_null(tmp_path):
    storage = BacktestStorage(str(tmp_path / "null_metrics.db"))
    payload = {
        "template": "ts_delta(close, 10)",
        "region": "USA",
        "settings": {"region": "USA"},
        "success": True,
        "alpha_id": "alpha_null_metrics",
        "sharpe": 0.4,
    }

    outcome = storage.store_step5_simulation_result(payload)

    assert outcome["stored"] is True
    conn = sqlite3.connect(storage.db_path)
    row = conn.execute("SELECT sharpe, returns, fitness FROM backtest_results").fetchone()
    conn.close()
    assert row == (0.4, None, None)


def test_step5_persistence_tests_do_not_touch_real_database(tmp_path):
    real_db = Path(resolve_backtest_db_path("generation_two_backtests.db"))
    before = (real_db.stat().st_mtime_ns, real_db.stat().st_size) if real_db.exists() else None
    storage = BacktestStorage(str(tmp_path / "isolated.db"))
    storage.store_step5_simulation_result(_result(alpha_id="isolated_alpha"))
    after = (real_db.stat().st_mtime_ns, real_db.stat().st_size) if real_db.exists() else None
    assert after == before
    assert os.path.samefile(Path(storage.db_path).parent, tmp_path)
