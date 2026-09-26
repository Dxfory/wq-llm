from datetime import datetime

import pytest

from generation_two.brain_miner.report import build_report, render_markdown
from generation_two.brain_miner.store import ExperimentStore


def _settings():
    return {"region": "USA", "universe": "TOP3000", "delay": 1}


def _stats(sharpe, fitness):
    return {
        "sharpe": sharpe,
        "fitness": fitness,
        "turnover": 0.125,
        "returns": 0.25,
        "drawdown": 0.05,
        "margin": 0.015625,
        "longCount": 100,
        "shortCount": 80,
    }


@pytest.fixture
def store(tmp_path):
    db = ExperimentStore(tmp_path / "report.db")
    try:
        yield db
    finally:
        db.close()


def _add_done(store, expr, sharpe, fitness, checks, **kwargs):
    exp_id = store.add_candidate(expr, _settings(), expr_hash=expr, **kwargs)
    return store.record_result(
        exp_id,
        alpha_id=f"ID-{expr}",
        is_stats=_stats(sharpe, fitness),
        checks=checks,
    )


def test_report_numbers_and_markdown(store):
    passed = _add_done(
        store,
        "expr_a",
        2.0,
        1.0,
        [
            {"name": "LOW_SHARPE", "result": "PASS", "value": 2.0},
            {"name": "CLUSTER_TEST", "result": "ERROR"},
        ],
        family="value",
        dataset_id="fundamental",
        stage=1,
    )
    store.record_submit_check(
        passed["id"],
        [
            {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.25},
            {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.5},
        ],
    )
    _add_done(
        store,
        "expr_b",
        1.25,
        1.0,
        [
            {"name": "LOW_TURNOVER", "result": "FAIL", "value": 0.8},
            {"name": "CLUSTER_TEST", "result": "ERROR"},
            {"name": "CONCENTRATED_WEIGHT", "result": "WARNING"},
        ],
        family="value",
        dataset_id="fundamental",
        stage=1,
    )
    _add_done(
        store,
        "expr_c",
        0.5,
        0.25,
        [{"name": "LOW_SHARPE", "result": "FAIL", "value": 0.5}],
        family="quality",
        dataset_id="analyst",
        stage=2,
    )
    fitness_fail = _add_done(
        store,
        "expr_d",
        1.5,
        0.5,
        [{"name": "LOW_FITNESS", "result": "FAIL", "value": 0.5}],
        family="quality",
        dataset_id="analyst",
        stage=2,
    )
    store.record_submit_check(
        fitness_fail["id"],
        [
            {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.25},
            {"name": "PROD_CORRELATION", "result": "FAIL", "value": 0.75},
        ],
    )
    error_id = store.add_candidate(
        "expr_e",
        _settings(),
        expr_hash="expr_e",
        family="quality",
        dataset_id="analyst",
    )
    store.record_error(error_id, "sim timeout", retryable=False)
    store.add_candidate("expr_f", _settings(), expr_hash="expr_f")
    skipped_id = store.add_candidate("expr_g", _settings(), expr_hash="expr_g")
    store.mark_skipped(skipped_id, "covered")

    report = build_report(store, top_n=3, near_pass_sharpe=1.2, near_pass_fitness=0.8)
    datetime.fromisoformat(report["generated_at"].replace("Z", "+00:00"))
    assert report["totals"]["counts_by_status"] == {
        "done": 4,
        "error": 1,
        "pending": 1,
        "skipped": 1,
    }
    assert report["totals"]["done"] == 4
    assert report["totals"]["errors"] == 1
    assert report["totals"]["error_rate"] == 0.2
    assert report["near_pass"] == {"count": 2, "rate": 0.5}
    assert report["is_pass"] == {"count": 1, "rate": 0.25}
    assert report["submit_checked"] == 2
    assert report["submittable"] == 1

    assert [row["alpha_id"] for row in report["top"]] == ["ID-expr_a", "ID-expr_d", "ID-expr_b"]
    assert set(report["top"][0]) == {
        "id",
        "alpha_id",
        "expr",
        "region",
        "stage",
        "family",
        "dataset_id",
        "sharpe",
        "fitness",
        "turnover",
        "returns",
        "fail_names",
        "self_corr",
        "prod_corr",
        "submittable",
    }
    assert report["top"][0]["expr"] == "expr_a"
    assert report["top"][0]["region"] == "USA"
    assert report["top"][0]["stage"] == 1
    assert report["top"][0]["family"] == "value"
    assert report["top"][0]["dataset_id"] == "fundamental"
    assert report["top"][0]["sharpe"] == 2.0
    assert report["top"][0]["fitness"] == 1.0
    assert report["top"][0]["turnover"] == 0.125
    assert report["top"][0]["returns"] == 0.25
    assert report["top"][0]["fail_names"] == ""
    assert report["top"][0]["self_corr"] == 0.25
    assert report["top"][0]["prod_corr"] == 0.5
    assert report["top"][0]["submittable"] == 1
    assert report["top"][1]["submittable"] == 0
    assert report["top"][1]["prod_corr"] == 0.75
    assert report["top"][1]["fail_names"] == "LOW_FITNESS"
    assert report["top"][2]["fail_names"] == "LOW_TURNOVER"

    fundamental = {
        "done": 2,
        "near_pass": 2,
        "is_pass": 1,
        "best_sharpe": 2.0,
        "avg_sharpe": 1.625,
    }
    analyst = {
        "done": 2,
        "near_pass": 0,
        "is_pass": 0,
        "best_sharpe": 1.5,
        "avg_sharpe": 1.0,
    }
    assert report["by_dataset"]["fundamental"] == fundamental
    assert report["by_dataset"]["analyst"] == analyst
    assert report["by_family"]["value"] == fundamental
    assert report["by_family"]["quality"] == analyst
    assert report["by_stage"][1] == fundamental
    assert report["by_stage"][2] == analyst
    assert report["fail_check_counts"] == {
        "LOW_FITNESS": 1,
        "LOW_SHARPE": 1,
        "LOW_TURNOVER": 1,
    }
    assert report["recent_errors"] == [{"id": error_id, "expr": "expr_e", "error": "sim timeout"}]

    markdown = render_markdown(report)
    assert "# BRAIN miner report" in markdown
    assert "- done: 4" in markdown
    assert "- errors: 1" in markdown
    assert "- error_rate: 0.2000" in markdown
    assert "- near_pass: 2 (0.5000)" in markdown
    assert "- is_pass: 1 (0.2500)" in markdown
    assert "- submit_checked: 2" in markdown
    assert "- submittable: 1" in markdown
    assert "## Top" in markdown
    assert "## By dataset" in markdown
    assert "ID-expr_a" in markdown
    assert "expr_a" in markdown
    assert "| fundamental |" in markdown
    assert "| analyst |" in markdown
    assert "1.625" in markdown


def test_empty_store_report(store):
    report = build_report(store)
    assert report["totals"]["done"] == 0
    assert report["totals"]["errors"] == 0
    assert report["totals"]["error_rate"] == 0.0
    assert report["totals"]["counts_by_status"] == {}
    assert report["near_pass"] == {"count": 0, "rate": 0.0}
    assert report["is_pass"] == {"count": 0, "rate": 0.0}
    assert report["submit_checked"] == 0
    assert report["submittable"] == 0
    assert report["top"] == []
    assert report["by_dataset"] == {}
    assert report["by_family"] == {}
    assert report["by_stage"] == {}
    assert report["fail_check_counts"] == {}
    assert report["recent_errors"] == []
    markdown = render_markdown(report)
    assert "- done: 0" in markdown
    assert "## Top" in markdown
    assert "## By dataset" in markdown


def test_recent_errors_limited_to_ten(store):
    ids = []
    for index in range(12):
        exp_id = store.add_candidate(f"err{index}", _settings(), expr_hash=f"err{index}")
        store.record_error(exp_id, f"boom{index}", retryable=False)
        ids.append(exp_id)
    report = build_report(store)
    recent = report["recent_errors"]
    assert len(recent) == 10
    assert [row["id"] for row in recent] == list(reversed(ids[-10:]))
    assert recent[0]["expr"] == "err11"
    assert recent[0]["error"] == "boom11"
    assert report["totals"]["done"] == 0
    assert report["totals"]["errors"] == 12
    assert report["totals"]["error_rate"] == 1.0
    assert report["near_pass"]["rate"] == 0.0
    assert report["is_pass"]["count"] == 0
