import pytest

from generation_two.brain_miner.report import build_report, render_markdown
from generation_two.brain_miner.store import ExperimentStore
from generation_two.brain_miner.stress import (
    normalize_submission_expr,
    stress_score,
    submission_family,
    submission_picks,
    yearly_summary,
)

EXPR = "rank(group_rank(ts_rank(ebit, 120), industry)) + 1 * rank(signed_power(rank(ratio) - 0.5, 2))"
EXPR_HALF = "rank(group_rank(ts_rank(ebit, 120), industry)) + 0.5 * rank(signed_power(rank(ratio) - 0.5, 2))"


def _settings(**overrides):
    settings = {
        "region": "USA",
        "universe": "TOP3000",
        "delay": 1,
        "neutralization": "STATISTICAL",
        "decay": 4,
        "truncation": 0.08,
    }
    settings.update(overrides)
    return settings


def _row(expr, *, sharpe, fitness, turnover, prod, sub_value, sub_limit, decay=4, neutralization="STATISTICAL", alpha_id="A"):
    return {
        "id": decay,
        "alpha_id": alpha_id,
        "expr": expr,
        "fields": ["ebit", "ratio"],
        "settings": _settings(decay=decay, neutralization=neutralization),
        "region": "USA",
        "universe": "TOP3000",
        "delay": 1,
        "sharpe": sharpe,
        "fitness": fitness,
        "turnover": turnover,
        "returns": 0.04,
        "drawdown": 0.025,
        "sub_sharpe": sub_value,
        "prod_corr": prod,
        "self_corr": 0.28,
        "submittable": 1,
        "submit_checks": [
            {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": sub_value, "limit": sub_limit},
            {"name": "PROD_CORRELATION", "result": "PASS", "value": prod, "limit": 0.7},
            {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.28, "limit": 0.7},
        ],
        "meta": {},
    }


def test_blend_weight_and_decay_share_one_family():
    full = _row(EXPR, sharpe=2.02, fitness=1.16, turnover=0.06, prod=0.58, sub_value=1.0, sub_limit=0.87, decay=12, alpha_id="FULL")
    half = _row(EXPR_HALF, sharpe=1.98, fitness=1.11, turnover=0.08, prod=0.53, sub_value=0.86, sub_limit=0.86, decay=4, alpha_id="HALF")
    assert normalize_submission_expr(EXPR) == normalize_submission_expr(EXPR_HALF)
    assert submission_family(full) == submission_family(half)
    other_neut = _row(
        EXPR,
        sharpe=2.02,
        fitness=1.16,
        turnover=0.06,
        prod=0.58,
        sub_value=1.0,
        sub_limit=0.87,
        neutralization="INDUSTRY",
        alpha_id="IND",
    )
    assert submission_family(other_neut) != submission_family(full)


def test_sub_universe_margin_outranks_a_higher_sharpe():
    razor = _row(EXPR, sharpe=2.1, fitness=1.2, turnover=0.08, prod=0.53, sub_value=0.86, sub_limit=0.86, alpha_id="RAZOR")
    safer = _row(EXPR, sharpe=2.02, fitness=1.16, turnover=0.08, prod=0.57, sub_value=1.04, sub_limit=0.87, alpha_id="SAFER")
    assert stress_score(safer) > stress_score(razor)
    picks = submission_picks([razor, safer])
    assert len(picks) == 1
    assert picks[0]["alpha_id"] == "SAFER"
    assert picks[0]["family_size"] == 2
    assert picks[0]["also"] == ["RAZOR"]
    assert "sub-universe margin is zero" not in picks[0]["reasons"]


def test_negative_year_lowers_the_score():
    summary = yearly_summary(
        [
            {"year": "2022", "sharpe": "3.2", "returns": 0.08},
            {"year": 2020, "sharpe": 0.39},
            {"year": "2023", "sharpe": 1.1},
        ]
    )
    assert summary["worst_year"] == 2020
    assert summary["worst_year_sharpe"] == pytest.approx(0.39)
    assert summary["sharpe_2022"] == pytest.approx(3.2)
    assert summary["negative_years"] == []
    assert summary["year_min"] == 2020
    assert summary["year_max"] == 2023
    base = _row(EXPR, sharpe=2.0, fitness=1.1, turnover=0.07, prod=0.55, sub_value=1.0, sub_limit=0.87)
    weak = dict(base, meta={"stress": {"worst_year": 2020, "worst_year_sharpe": -0.4}})
    held = dict(base, meta={"stress": {"worst_year": 2020, "worst_year_sharpe": 0.49}})
    assert stress_score(held) > stress_score(weak)
    assert "2020" in " ".join(submission_picks([held])[0]["reasons"])


@pytest.fixture
def store(tmp_path):
    db = ExperimentStore(tmp_path / "stress.db")
    try:
        yield db
    finally:
        db.close()


def _finish(store, expr, expr_hash, settings, sharpe, checks):
    exp_id = store.add_candidate(expr, settings, expr_hash=expr_hash, fields=["ebit", "ratio"], dataset_id="analyst")
    store.record_result(
        exp_id,
        alpha_id=f"ID-{expr_hash}",
        is_stats={
            "sharpe": sharpe,
            "fitness": 1.1,
            "turnover": 0.07,
            "returns": 0.04,
            "drawdown": 0.025,
            "margin": 0.001,
            "longCount": 100,
            "shortCount": 100,
        },
        checks=[{"name": "LOW_SHARPE", "result": "PASS", "value": sharpe, "limit": 1.58}],
    )
    return store.record_submit_check(exp_id, checks)


def test_report_recommends_one_alpha_per_family(store):
    common = [
        {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.28, "limit": 0.7},
    ]
    razor = _finish(
        store,
        EXPR_HALF,
        "half",
        _settings(decay=4),
        1.98,
        common
        + [
            {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": 0.86, "limit": 0.86},
            {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.53, "limit": 0.7},
        ],
    )
    safer = _finish(
        store,
        EXPR,
        "full",
        _settings(decay=12),
        2.02,
        common
        + [
            {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": 1.0, "limit": 0.87},
            {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.58, "limit": 0.7},
        ],
    )
    report = build_report(store)
    assert report["submittable"] == 2
    assert len(report["submission_picks"]) == 1
    pick = report["submission_picks"][0]
    assert pick["id"] == safer["id"]
    assert pick["family_size"] == 2
    assert razor["alpha_id"] in pick["also"]
    markdown = render_markdown(report)
    assert "## Submit one" in markdown
    assert safer["alpha_id"] in markdown
    assert "family_size" not in markdown or "| 2 |" in markdown


def test_skip_pending_copies_keeps_a_different_neutralization(store):
    covered = _finish(
        store,
        EXPR,
        "covered",
        _settings(decay=8),
        2.02,
        [
            {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": 1.0, "limit": 0.87},
            {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.58, "limit": 0.7},
            {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.28, "limit": 0.7},
        ],
    )
    decay_copy = store.add_candidate(EXPR, _settings(decay=15), expr_hash="decay-copy", fields=["ebit", "ratio"])
    weight_copy = store.add_candidate(EXPR_HALF, _settings(decay=8), expr_hash="weight-copy", fields=["ebit", "ratio"])
    industry = store.add_candidate(
        EXPR, _settings(decay=8, neutralization="INDUSTRY"), expr_hash="industry", fields=["ebit", "ratio"]
    )
    other = store.add_candidate("rank(close)", _settings(decay=8), expr_hash="other", fields=["close"])
    running = store.add_candidate(EXPR, _settings(decay=0), expr_hash="running", fields=["ebit", "ratio"])
    store.mark_running([running], sim_url="https://example.invalid/sim")
    stored = store.merge_meta(covered["id"], {"stress": {"worst_year": 2020, "worst_year_sharpe": 0.49}})
    assert stored["meta"]["stress"]["worst_year"] == 2020
    assert store.skip_submission_family(stored) == 2
    assert store.get(decay_copy)["status"] == "skipped"
    assert store.get(weight_copy)["status"] == "skipped"
    assert store.get(industry)["status"] == "pending"
    assert store.get(other)["status"] == "pending"
    assert store.get(running)["status"] == "running"
