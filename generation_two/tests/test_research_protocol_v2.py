import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.build_research_protocol_v2 import (
    LEVEL_EXPRESSION,
    REVISION_EXPRESSION,
    REVISION_SCORE_EXPRESSION,
    SURPRISE_EXPRESSION,
    SURPRISE_RANK_EXPRESSION,
    build_carrier_wave,
    build_cluster_break_wave,
    build_cluster_neutral_wave,
    build_decay_probe,
    build_subindustry_blend,
    build_gap_close_wave,
    build_neutralization_probe,
    build_revision_probe,
    build_earnings_yield_probe,
    build_revision_score_probe,
    build_roa_probe,
    build_surprise_probe,
    build_check_wave,
    build_gap_wave,
    build_family_wave,
    build_statistical_decay,
    build_pass_wave,
    build_price_gap_wave,
    build_value_wave,
    build_quality_wave,
    build_surprise_rank_probe,
    judge_accruals,
    judge_asset_turnover,
    judge_decay_probe,
    judge_pe_blend_statistical,
    judge_pe_blend_subindustry,
    judge_goodwill,
    judge_pe_goodwill,
    judge_pe_rerate,
    judge_decay_stability,
    judge_fast_factors_reversal,
    judge_pe_carrier,
    judge_reversal_blend,
    judge_shareholder_yield,
    judge_ts_rank_reversal,
    judge_neutralization_probe,
    judge_family_row,
    judge_gap_row,
    judge_new_thesis,
    judge_reversal_statistical,
    judge_statistical_decay,
    judge_value_row,
    judge_gross_margin,
    judge_pe_statistical,
    judge_price_gap_row,
    judge_reversal_hump_unary,
    judge_quality_row,
    judge_reversal_hump,
    judge_revision_score,
    judge_surprise_rank,
    judge_yield_rank_wrapper,
)
from generation_two.tools.run_controlled_simulation_queue import map_simulation_settings, validate_queue_row


def _metrics(**overrides):
    record = {
        "expression": LEVEL_EXPRESSION,
        "simulation_status": "simulation_succeeded",
        "settings": {"decay": 4, "neutralization": "INDUSTRY"},
        "sharpe": 0.58,
        "fitness": 0.18,
        "returns": 0.0207,
        "turnover": 0.35,
        "long_count": 400,
        "short_count": 400,
    }
    record.update(overrides)
    return record


def test_decay_queue_changes_only_decay():
    bundle = build_decay_probe(seed=1)
    row = bundle["wave1"][0]
    assert len(bundle["wave1"]) == 1
    assert row["expression"] == LEVEL_EXPRESSION
    assert row["settings"]["decay"] == 4
    assert row["settings"]["neutralization"] == "INDUSTRY"
    assert row["auto_submit_allowed"] is False
    assert bundle["policy"]["max_batch_size"] == 1
    assert validate_queue_row(row) == []
    mapped = map_simulation_settings(row["settings"])
    assert mapped.decay == 4
    assert mapped.neutralization == "INDUSTRY"
    assert mapped.nanHandling == "OFF"
    assert mapped.testPeriod == "P5Y0M0D"


def test_decay_gate_separates_helpful_harmful_and_underpowered():
    helpful = judge_decay_probe(_metrics(sharpe=0.55, fitness=0.18, turnover=0.35))
    assert helpful["verdict"] == "decay_improved"
    assert helpful["escalate_decay_8"] is False
    assert helpful["submit_allowed"] is False

    harmful = judge_decay_probe(_metrics(sharpe=0.50, fitness=0.20, turnover=0.20))
    assert harmful["verdict"] == "decay_harmful_stop"
    assert harmful["escalate_decay_8"] is False

    weak = judge_decay_probe(_metrics(sharpe=0.57, fitness=0.14, turnover=0.40))
    assert weak["verdict"] == "decay_underpowered"
    assert weak["escalate_decay_8"] is True
    assert weak["submit_allowed"] is False

    boundary = judge_decay_probe(_metrics(sharpe=0.53, fitness=0.18, turnover=0.3618))
    assert boundary["verdict"] == "decay_improved"


def test_decay_8_stays_closed_after_harm_and_uses_the_same_gate():
    blocked = judge_decay_stability({"decay_verdict": "decay_harmful_stop"}, _metrics(settings={"decay": 8}, sharpe=0.70, fitness=0.30, turnover=0.20))
    assert blocked["verdict"] == "decay_8_not_released"
    released = judge_decay_stability(
        {"decay_verdict": "decay_underpowered"},
        _metrics(settings={"decay": 8}, sharpe=0.55, fitness=0.18, turnover=0.30),
    )
    assert released["verdict"] == "decay_effect_supported"
    assert released["submit_allowed"] is False
    missed = judge_decay_stability(
        {"decay_verdict": "decay_underpowered"},
        _metrics(settings={"decay": 8}, sharpe=0.58, fitness=0.14, turnover=0.30),
    )
    assert missed["verdict"] == "decay_8_no_improvement"


def test_neutralization_requires_a_sharpe_increase():
    row = build_neutralization_probe(seed=1)["wave1"][0]
    assert row["expression"] == LEVEL_EXPRESSION
    assert row["settings"]["neutralization"] == "SUBINDUSTRY"
    assert row["settings"]["decay"] == 0
    passed = judge_neutralization_probe(_metrics(sharpe=0.68, fitness=0.13, turnover=0.40))
    assert passed["verdict"] == "neutralization_improved"
    missed = judge_neutralization_probe(_metrics(sharpe=0.67, fitness=0.20, turnover=0.20))
    assert missed["verdict"] == "neutralization_no_improvement"
    assert missed["submit_allowed"] is False


def test_new_theses_use_absolute_gates_and_reject_imbalance():
    revision = build_revision_probe(seed=1)["wave1"][0]
    surprise = build_surprise_probe(seed=1)["wave1"][0]
    assert revision["expression"] == REVISION_EXPRESSION
    assert surprise["expression"] == SURPRISE_EXPRESSION
    assert revision["settings"]["decay"] == 0
    good = _metrics(
        expression=REVISION_EXPRESSION,
        sharpe=0.70,
        fitness=0.25,
        returns=0.03,
        turnover=0.20,
        long_count=500,
        short_count=250,
    )
    assert judge_new_thesis(good, REVISION_EXPRESSION)["verdict"] == "new_thesis_candidate"
    assert judge_new_thesis(good, REVISION_EXPRESSION)["submit_allowed"] is False
    imbalanced = dict(good)
    imbalanced["short_count"] = 100
    assert judge_new_thesis(imbalanced, REVISION_EXPRESSION)["verdict"] == "new_thesis_rejected"
    low_sharpe = dict(good)
    low_sharpe["sharpe"] = 0.69
    assert judge_new_thesis(low_sharpe, REVISION_EXPRESSION)["verdict"] == "new_thesis_rejected"
    assert judge_new_thesis(good, SURPRISE_EXPRESSION)["verdict"] == "wrong_expression"


def test_revision_score_keeps_submit_off_and_flags_a_strong_inverse():
    row = build_revision_score_probe(seed=1)["wave1"][0]
    assert row["expression"] == REVISION_SCORE_EXPRESSION
    assert row["settings"]["decay"] == 0
    assert row["settings"]["neutralization"] == "INDUSTRY"
    good = _metrics(
        expression=REVISION_SCORE_EXPRESSION,
        sharpe=0.70,
        fitness=0.25,
        returns=0.033,
        turnover=0.20,
        long_count=600,
        short_count=500,
        drawdown=0.02,
    )
    passed = judge_revision_score(good)
    assert passed["verdict"] == "score_candidate"
    assert passed["submit_allowed"] is False
    assert passed["needs_user_confirmation"] is False
    fragile = dict(good)
    fragile["drawdown"] = 0.05
    assert judge_revision_score(fragile)["verdict"] == "score_fragile_stop"
    inverse = _metrics(
        expression=REVISION_SCORE_EXPRESSION,
        sharpe=-1.0,
        fitness=-0.4,
        returns=-0.04,
        turnover=0.20,
        long_count=500,
        short_count=400,
        drawdown=0.08,
    )
    flagged = judge_revision_score(inverse)
    assert flagged["verdict"] == "inverse_candidate_needs_confirmation"
    assert flagged["needs_user_confirmation"] is True
    assert flagged["submit_allowed"] is False
    mild_negative = dict(inverse)
    mild_negative["sharpe"] = -0.8
    assert judge_revision_score(mild_negative)["verdict"] == "new_thesis_rejected"
    assert judge_revision_score(mild_negative)["needs_user_confirmation"] is False
    yield_row = build_earnings_yield_probe(seed=1)["wave1"][0]
    assert yield_row["expression"] == "rank(earnings_yield_smartest_fy1)"
    assert yield_row["settings"]["decay"] == 0
    assert build_roa_probe(seed=1)["wave1"][0]["expression"] == "rank(anl44_roa_best_eeps_cur_yr)"


def test_surprise_rank_changes_only_the_shell_and_closes_on_a_miss():
    bundle = build_surprise_rank_probe(seed=1)
    assert len(bundle["wave1"]) == 1
    row = bundle["wave1"][0]
    assert row["expression"] == SURPRISE_RANK_EXPRESSION
    assert row["expression"] == "rank(anl10_cpsfq1_pred_surps_v2_2364)"
    assert SURPRISE_EXPRESSION not in row["expression"]
    assert row["settings"]["decay"] == 0
    assert row["settings"]["neutralization"] == "INDUSTRY"
    assert row["settings"]["truncation"] == 0.08
    assert row["settings"]["pasteurization"] == "On"
    assert row["settings"]["region"] == "USA"
    assert row["settings"]["universe"] == "TOP3000"
    assert row["settings"]["delay"] == 1
    assert row["auto_submit_allowed"] is False
    assert bundle["policy"]["max_batch_size"] == 1
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    assert bundle["card"]["parent"]["alpha_id"] == "0mXgn9mv"
    assert validate_queue_row(row) == []
    mapped = map_simulation_settings(row["settings"])
    assert mapped.decay == 0
    assert mapped.neutralization == "INDUSTRY"
    assert mapped.nanHandling == "OFF"
    assert mapped.testPeriod == "P5Y0M0D"

    passed = judge_surprise_rank(
        _metrics(
            expression=SURPRISE_RANK_EXPRESSION,
            sharpe=0.70,
            fitness=0.25,
            returns=0.03,
            turnover=0.20,
            long_count=800,
            short_count=700,
            drawdown=0.02,
        )
    )
    assert passed["verdict"] == "score_candidate"
    assert passed["submit_allowed"] is False
    assert passed["followup_allowed"] is False
    assert passed["next_step"] == "stop_for_stage_success"
    assert passed["needs_user_confirmation"] is True

    fragile = judge_surprise_rank(
        _metrics(
            expression=SURPRISE_RANK_EXPRESSION,
            sharpe=0.70,
            fitness=0.34,
            returns=0.0527,
            turnover=0.0342,
            long_count=1389,
            short_count=1550,
            drawdown=0.4168,
        )
    )
    assert fragile["verdict"] == "score_fragile_stop"
    assert fragile["followup_allowed"] is False
    assert fragile["next_step"] == "surprise_level_closed"
    assert fragile["submit_allowed"] is False

    missed = judge_surprise_rank(
        _metrics(
            expression=SURPRISE_RANK_EXPRESSION,
            sharpe=0.53,
            fitness=0.34,
            returns=0.05,
            turnover=0.04,
            long_count=800,
            short_count=700,
            drawdown=0.20,
        )
    )
    assert missed["verdict"] == "new_thesis_rejected"
    assert missed["followup_allowed"] is False
    assert missed["next_step"] == "surprise_level_closed"

    inverse = judge_surprise_rank(
        _metrics(
            expression=SURPRISE_RANK_EXPRESSION,
            sharpe=-1.0,
            fitness=-0.4,
            returns=-0.04,
            turnover=0.20,
            long_count=800,
            short_count=700,
            drawdown=0.08,
        )
    )
    assert inverse["verdict"] == "inverse_candidate_needs_confirmation"
    assert inverse["followup_allowed"] is False
    assert inverse["submit_allowed"] is False
    wrong = judge_surprise_rank(_metrics(expression=SURPRISE_EXPRESSION, sharpe=1.0, fitness=0.5, returns=0.04, drawdown=0.02))
    assert wrong["verdict"] == "wrong_expression"
    assert wrong["followup_allowed"] is False


def test_quality_wave_runs_three_independent_ranks():
    bundle = build_quality_wave(seed=1)
    rows = bundle["wave1"]
    assert len(rows) == 3
    expressions = [row["expression"] for row in rows]
    assert expressions == [
        "rank(country_percentile_rank_shares_sold_metric)",
        "rank(pct_move_announcement_1)",
        "rank(implied_volatility_skew_opint)",
    ]
    assert len(set(expressions)) == 3
    assert bundle["policy"]["max_batch_size"] == 3
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    assert bundle["card"]["auto_submit_allowed"] is False
    for row in rows:
        assert row["settings"]["region"] == "USA"
        assert row["settings"]["universe"] == "TOP3000"
        assert row["settings"]["delay"] == 1
        assert row["settings"]["neutralization"] == "INDUSTRY"
        assert row["settings"]["decay"] == 0
        assert row["settings"]["truncation"] == 0.08
        assert row["settings"]["pasteurization"] == "On"
        assert row["auto_submit_allowed"] is False
        assert validate_queue_row(row) == []
        mapped = map_simulation_settings(row["settings"])
        assert mapped.neutralization == "INDUSTRY"
        assert mapped.decay == 0
        assert mapped.nanHandling == "OFF"
        assert mapped.testPeriod == "P5Y0M0D"
    blocked = "rank(vega_skew_value)"
    assert blocked not in expressions

    good = _metrics(
        expression=expressions[0],
        sharpe=0.70,
        fitness=0.25,
        returns=0.03,
        turnover=0.20,
        long_count=800,
        short_count=700,
        drawdown=0.02,
    )
    passed = judge_quality_row(good, expressions[0])
    assert passed["verdict"] == "score_candidate"
    assert passed["submit_allowed"] is False
    assert passed["followup_allowed"] is False
    assert passed["next_step"] == "stop_for_stage_success"
    missed = judge_quality_row(
        _metrics(
            expression=expressions[1],
            sharpe=0.40,
            fitness=0.10,
            returns=0.02,
            turnover=0.20,
            long_count=800,
            short_count=700,
            drawdown=0.10,
        ),
        expressions[1],
    )
    assert missed["verdict"] == "new_thesis_rejected"
    assert missed["followup_allowed"] is False
    assert missed["next_step"] == "wave_row_closed"
    assert len(bundle["wave1"]) == 3
    fragile = judge_quality_row(
        _metrics(
            expression=expressions[2],
            sharpe=0.70,
            fitness=0.30,
            returns=0.05,
            turnover=0.08,
            long_count=900,
            short_count=800,
            drawdown=0.40,
        ),
        expressions[2],
    )
    assert fragile["verdict"] == "score_fragile_stop"
    assert fragile["followup_allowed"] is False
    inverse = judge_quality_row(
        _metrics(
            expression=expressions[2],
            sharpe=-1.0,
            fitness=-0.4,
            returns=-0.04,
            turnover=0.20,
            long_count=800,
            short_count=700,
            drawdown=0.08,
        ),
        expressions[2],
    )
    assert inverse["verdict"] == "inverse_candidate_needs_confirmation"
    assert inverse["submit_allowed"] is False
    assert inverse["followup_allowed"] is False
    assert judge_quality_row(good, SURPRISE_EXPRESSION)["verdict"] == "wrong_expression"


def test_family_wave_covers_one_expression_per_family():
    bundle = build_family_wave(seed=1)
    rows = bundle["wave1"]
    expressions = [row["expression"] for row in rows]
    assert expressions == [
        "ts_zscore(earnings_yield_smartest_fy1, 60)",
        "ts_zscore(anl44_roa_best_eeps_cur_yr, 60)",
        "ts_delta(country_percentile_rank_shares_sold_metric, 20)",
        "ts_delta(implied_volatility_skew_opint, 20)",
        "ts_zscore(scl12_sentiment, 20)",
        "ts_zscore(count_institutional_buyers_security, 60)",
        "rank(ts_mean(returns, 5))",
        "rank(ts_mean(returns, 60))",
        "rank(ts_std_dev(returns, 60))",
    ]
    assert len(set(expressions)) == 9
    assert bundle["policy"]["max_batch_size"] == 9
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    blocked_fragments = ("announcement", "event_", "timestamp", "ts_backfill", "group_", "trade_when")
    for row in rows:
        lowered = row["expression"].lower()
        assert not any(fragment in lowered for fragment in blocked_fragments)
        assert row["settings"]["decay"] == 0
        assert row["settings"]["neutralization"] == "INDUSTRY"
        assert row["auto_submit_allowed"] is False
        assert validate_queue_row(row) == []
    good = _metrics(
        expression=expressions[0],
        sharpe=0.80,
        fitness=0.40,
        returns=0.05,
        turnover=0.20,
        long_count=900,
        short_count=800,
        drawdown=0.03,
    )
    passed = judge_family_row(good, expressions[0])
    assert passed["verdict"] == "score_candidate"
    assert passed["submit_allowed"] is False
    assert passed["followup_allowed"] is False
    missed = judge_family_row(
        _metrics(expression=expressions[6], sharpe=0.20, fitness=0.05, returns=0.01, turnover=0.40, long_count=1000, short_count=1000, drawdown=0.05),
        expressions[6],
    )
    assert missed["verdict"] == "new_thesis_rejected"
    assert missed["next_step"] == "wave_row_closed"
    inverse = judge_family_row(
        _metrics(expression=expressions[8], sharpe=-1.2, fitness=-0.5, returns=-0.04, turnover=0.20, long_count=1000, short_count=900, drawdown=0.08),
        expressions[8],
    )
    assert inverse["verdict"] == "inverse_candidate_needs_confirmation"
    assert inverse["submit_allowed"] is False
    assert judge_family_row(good, "rank(earnings_yield_smartest_fy1)")["verdict"] == "wrong_expression"


def test_check_wave_targets_the_platform_gaps():
    bundle = build_check_wave(seed=1)
    rows = bundle["wave1"]
    expressions = [row["expression"] for row in rows]
    assert expressions == [
        "rank(ts_zscore(earnings_yield_smartest_fy1, 60))",
        "rank(-ts_mean(returns, 5))",
        "ts_zscore(earnings_yield_smartest_fy1, 20)",
    ]
    assert bundle["policy"]["max_batch_size"] == 3
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    assert bundle["policy"]["cooldown_seconds_between_runs"] == 5
    assert bundle["card"]["auto_submit_allowed"] is False
    assert bundle["card"]["held_rule"] == "No decay, neutralization, or submission follows this wave."
    blocked_fragments = ("announcement", "event_", "timestamp", "ts_backfill", "group_", "trade_when")
    for row in rows:
        lowered = row["expression"].lower()
        assert not any(fragment in lowered for fragment in blocked_fragments)
        assert row["settings"]["decay"] == 0
        assert row["settings"]["neutralization"] == "INDUSTRY"
        assert row["settings"]["region"] == "USA"
        assert row["settings"]["universe"] == "TOP3000"
        assert row["settings"]["delay"] == 1
        assert row["auto_submit_allowed"] is False
        assert validate_queue_row(row) == []
    wrapper = expressions[0]
    improved = judge_yield_rank_wrapper(
        _metrics(
            expression=wrapper,
            sharpe=1.20,
            fitness=0.55,
            returns=0.06,
            turnover=0.20,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert improved["verdict"] == "rank_wrapper_improved"
    assert improved["probe_pass"] is True
    assert improved["submit_allowed"] is False
    assert improved["followup_allowed"] is False
    assert improved["needs_user_confirmation"] is True
    assert improved["next_step"] == "stop_for_platform_checks"
    no_improvement = judge_yield_rank_wrapper(
        _metrics(
            expression=wrapper,
            sharpe=1.00,
            fitness=0.45,
            returns=0.05,
            turnover=0.20,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert no_improvement["verdict"] == "rank_wrapper_no_improvement"
    assert no_improvement["probe_pass"] is False
    assert no_improvement["submit_allowed"] is False
    assert no_improvement["next_step"] == "rank_wrapper_closed"
    fragile = judge_yield_rank_wrapper(
        _metrics(
            expression=wrapper,
            sharpe=1.12,
            fitness=0.51,
            returns=0.0524,
            turnover=0.2538,
            long_count=1455,
            short_count=1483,
            drawdown=0.0909,
        )
    )
    assert fragile["verdict"] == "score_fragile_stop"
    assert fragile["submit_allowed"] is False
    assert fragile["followup_allowed"] is False
    assert fragile["next_step"] == "rank_wrapper_closed"
    wrong = judge_yield_rank_wrapper(
        _metrics(expression="rank(earnings_yield_smartest_fy1)", sharpe=1.20, fitness=0.55, returns=0.06, turnover=0.20, long_count=1000, short_count=900, drawdown=0.04)
    )
    assert wrong["verdict"] == "wrong_expression"
    assert wrong["submit_allowed"] is False


def test_gap_wave_attacks_the_reversal_consultant_gap():
    bundle = build_gap_wave(seed=1)
    rows = bundle["wave1"]
    expressions = [row["expression"] for row in rows]
    assert expressions == [
        "rank(-ts_mean(returns, 5))",
        "rank(-ts_mean(returns, 20))",
        "rank(-ts_mean(returns, 5)) + 0.10 * rank(ts_zscore(earnings_yield_smartest_fy1, 60))",
    ]
    assert [row["settings"]["neutralization"] for row in rows] == ["STATISTICAL", "INDUSTRY", "INDUSTRY"]
    assert bundle["policy"]["max_batch_size"] == 3
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    assert bundle["card"]["auto_submit_allowed"] is False
    blocked_fragments = ("announcement", "event_", "timestamp", "ts_backfill", "group_", "trade_when")
    for row in rows:
        lowered = row["expression"].lower()
        assert not any(fragment in lowered for fragment in blocked_fragments)
        assert row["settings"]["decay"] == 0
        assert row["settings"]["region"] == "USA"
        assert row["auto_submit_allowed"] is False
        assert validate_queue_row(row) == []
    harmful = judge_reversal_statistical(
        _metrics(expression=expressions[0], settings={"neutralization": "STATISTICAL", "decay": 0}, sharpe=1.20, fitness=0.40, returns=0.08, turnover=0.40, long_count=1000, short_count=900, drawdown=0.05)
    )
    assert harmful["verdict"] == "neutralization_harmful_stop"
    assert harmful["submit_allowed"] is False
    assert harmful["followup_allowed"] is False
    assert harmful["next_step"] == "neutralization_line_closed"
    quiet = judge_reversal_statistical(
        _metrics(expression=expressions[0], settings={"neutralization": "STATISTICAL", "decay": 0}, sharpe=1.35, fitness=0.70, returns=0.10, turnover=0.40, long_count=1000, short_count=900, drawdown=0.05)
    )
    assert quiet["verdict"] == "neutralization_no_improvement"
    assert quiet["submit_allowed"] is False
    improved = judge_reversal_statistical(
        _metrics(expression=expressions[0], settings={"neutralization": "STATISTICAL", "decay": 0}, sharpe=1.50, fitness=0.61, returns=0.10, turnover=0.40, long_count=1000, short_count=900, drawdown=0.05)
    )
    assert improved["verdict"] == "neutralization_improved"
    assert improved["consultant_screen_pass"] is False
    assert improved["submit_allowed"] is False
    assert improved["next_step"] == "read_platform_checks"
    screened = judge_reversal_statistical(
        _metrics(expression=expressions[0], settings={"neutralization": "STATISTICAL", "decay": 0}, sharpe=1.70, fitness=1.10, returns=0.10, turnover=0.40, long_count=1000, short_count=900, drawdown=0.05)
    )
    assert screened["verdict"] == "consultant_screen_pass"
    assert screened["submit_allowed"] is False
    assert screened["needs_user_confirmation"] is True
    assert screened["next_step"] == "stop_for_platform_checks"
    assert judge_reversal_statistical(
        _metrics(expression=expressions[0], settings={"neutralization": "INDUSTRY", "decay": 0}, sharpe=1.70, fitness=1.10, returns=0.10, turnover=0.40)
    )["verdict"] == "wrong_neutralization"
    assert judge_reversal_statistical(_metrics(expression=expressions[1], sharpe=1.70, fitness=1.10, returns=0.10, turnover=0.40))["verdict"] == "wrong_expression"
    local = judge_gap_row(
        _metrics(expression=expressions[1], sharpe=1.20, fitness=0.55, returns=0.08, turnover=0.25, long_count=1000, short_count=900, drawdown=0.05),
        expressions[1],
    )
    assert local["verdict"] == "score_candidate"
    assert local["consultant_screen_pass"] is False
    assert local["submit_allowed"] is False
    assert local["next_step"] == "local_candidate_not_consultant"
    missed = judge_gap_row(
        _metrics(expression=expressions[2], sharpe=0.40, fitness=0.10, returns=0.02, turnover=0.30, long_count=1000, short_count=900, drawdown=0.08),
        expressions[2],
    )
    assert missed["verdict"] == "new_thesis_rejected"
    assert missed["next_step"] == "gap_row_closed"
    assert judge_gap_row(
        _metrics(expression=expressions[0], sharpe=1.2, fitness=0.5, returns=0.08, turnover=0.3, long_count=1000, short_count=900, drawdown=0.04),
        expressions[0],
    )["verdict"] == "wrong_expression"


def test_statistical_decay_must_keep_the_sharpe_pass():
    bundle = build_statistical_decay(seed=1)
    row = bundle["wave1"][0]
    assert row["expression"] == "rank(-ts_mean(returns, 5))"
    assert row["settings"]["decay"] == 4
    assert row["settings"]["neutralization"] == "STATISTICAL"
    assert row["settings"]["region"] == "USA"
    assert row["auto_submit_allowed"] is False
    assert bundle["policy"]["max_batch_size"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    assert validate_queue_row(row) == []
    lost = judge_statistical_decay(
        _metrics(expression=row["expression"], settings={"neutralization": "STATISTICAL", "decay": 4}, sharpe=1.50, fitness=0.90, returns=0.08, turnover=0.40, long_count=1000, short_count=900, drawdown=0.04)
    )
    assert lost["verdict"] == "decay_lost_sharpe_pass"
    assert lost["escalate_decay_8"] is False
    assert lost["submit_allowed"] is False
    assert lost["next_step"] == "decay_line_closed"
    quiet = judge_statistical_decay(
        _metrics(expression=row["expression"], settings={"neutralization": "STATISTICAL", "decay": 4}, sharpe=1.80, fitness=0.70, returns=0.08, turnover=0.50, long_count=1000, short_count=900, drawdown=0.04)
    )
    assert quiet["verdict"] == "decay_underpowered"
    assert quiet["escalate_decay_8"] is False
    assert quiet["submit_allowed"] is False
    improved = judge_statistical_decay(
        _metrics(expression=row["expression"], settings={"neutralization": "STATISTICAL", "decay": 4}, sharpe=1.80, fitness=0.80, returns=0.08, turnover=0.40, long_count=1000, short_count=900, drawdown=0.04)
    )
    assert improved["verdict"] == "decay_improved"
    assert improved["consultant_screen_pass"] is False
    assert improved["submit_allowed"] is False
    screened = judge_statistical_decay(
        _metrics(expression=row["expression"], settings={"neutralization": "STATISTICAL", "decay": 4}, sharpe=1.80, fitness=1.05, returns=0.08, turnover=0.40, long_count=1000, short_count=900, drawdown=0.04)
    )
    assert screened["verdict"] == "decay_consultant_screen"
    assert screened["submit_allowed"] is False
    assert screened["needs_user_confirmation"] is True
    assert judge_statistical_decay(
        _metrics(expression=row["expression"], settings={"neutralization": "STATISTICAL", "decay": 8}, sharpe=1.80, fitness=1.05, returns=0.08, turnover=0.40)
    )["verdict"] == "wrong_decay"


def test_value_wave_uses_two_untouched_fields():
    bundle = build_value_wave(seed=1)
    rows = bundle["wave1"]
    expressions = [row["expression"] for row in rows]
    assert expressions == [
        "ts_zscore(oth685_81v, 60)",
        "rank(-diff_current_vs_hist_pe_ratio)",
    ]
    assert bundle["policy"]["max_batch_size"] == 2
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    for row in rows:
        assert row["settings"]["neutralization"] == "INDUSTRY"
        assert row["settings"]["decay"] == 0
        assert row["auto_submit_allowed"] is False
        assert "earnings_yield_smartest_fy1" not in row["expression"]
        assert validate_queue_row(row) == []
    missed = judge_value_row(
        _metrics(expression=expressions[0], sharpe=0.40, fitness=0.10, returns=0.02, turnover=0.20, long_count=800, short_count=700, drawdown=0.10),
        expressions[0],
    )
    assert missed["verdict"] == "new_thesis_rejected"
    assert missed["next_step"] == "value_row_closed"
    assert missed["submit_allowed"] is False
    assert judge_value_row(
        _metrics(expression="ts_zscore(earnings_yield_smartest_fy1, 60)", sharpe=1.2, fitness=0.5, returns=0.05, turnover=0.2, long_count=800, short_count=700, drawdown=0.04),
        "ts_zscore(earnings_yield_smartest_fy1, 60)",
    )["verdict"] == "wrong_expression"


def test_pass_wave_targets_three_different_gaps():
    bundle = build_pass_wave(seed=1)
    rows = bundle["wave1"]
    assert [row["expression"] for row in rows] == [
        "rank(-diff_current_vs_hist_pe_ratio)",
        "hump(rank(-ts_mean(returns, 5)), 0.01)",
        "rank(gross_profit_margin_ratio)",
    ]
    assert [row["settings"]["neutralization"] for row in rows] == ["STATISTICAL", "STATISTICAL", "INDUSTRY"]
    assert bundle["policy"]["max_batch_size"] == 3
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    for row in rows:
        assert row["settings"]["decay"] == 0
        assert row["auto_submit_allowed"] is False
        assert validate_queue_row(row) == []
    pe = rows[0]["expression"]
    lost = judge_pe_statistical(
        _metrics(expression=pe, settings={"neutralization": "STATISTICAL", "decay": 0}, sharpe=1.70, fitness=0.90, returns=0.05, turnover=0.10, long_count=1000, short_count=900, drawdown=0.04)
    )
    assert lost["verdict"] == "pe_lost_fitness_pass"
    assert lost["submit_allowed"] is False
    improved = judge_pe_statistical(
        _metrics(expression=pe, settings={"neutralization": "STATISTICAL", "decay": 0}, sharpe=1.70, fitness=1.10, returns=0.08, turnover=0.10, long_count=1000, short_count=900, drawdown=0.04)
    )
    assert improved["verdict"] == "pe_consultant_screen"
    assert improved["submit_allowed"] is False
    assert improved["needs_user_confirmation"] is True
    hump = rows[1]["expression"]
    quiet = judge_reversal_hump(
        _metrics(expression=hump, settings={"neutralization": "STATISTICAL", "decay": 0}, sharpe=1.80, fitness=0.70, returns=0.08, turnover=0.40, long_count=1000, short_count=900, drawdown=0.04)
    )
    assert quiet["verdict"] == "hump_underpowered"
    assert quiet["submit_allowed"] is False
    screened = judge_reversal_hump(
        _metrics(expression=hump, settings={"neutralization": "STATISTICAL", "decay": 0}, sharpe=1.80, fitness=1.05, returns=0.08, turnover=0.20, long_count=1000, short_count=900, drawdown=0.04)
    )
    assert screened["verdict"] == "hump_consultant_screen"
    assert screened["submit_allowed"] is False
    missed = judge_gross_margin(
        _metrics(expression=rows[2]["expression"], sharpe=0.30, fitness=0.10, returns=0.02, turnover=0.05, long_count=800, short_count=700, drawdown=0.20)
    )
    assert missed["verdict"] == "new_thesis_rejected"
    assert missed["next_step"] == "gross_margin_closed"
    assert missed["submit_allowed"] is False


def test_price_gap_wave_uses_the_one_input_hump():
    bundle = build_price_gap_wave(seed=1)
    rows = bundle["wave1"]
    assert [row["expression"] for row in rows] == [
        "hump(rank(-ts_mean(returns, 5)))",
        "rank(-pct_diff_50day_moving_average_short_term)",
        "rank(pct_change_from_52week_high_short_term)",
    ]
    assert [row["settings"]["neutralization"] for row in rows] == ["STATISTICAL", "STATISTICAL", "INDUSTRY"]
    assert bundle["policy"]["auto_submit_allowed"] is False
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    for row in rows:
        assert row["settings"]["decay"] == 0
        assert row["auto_submit_allowed"] is False
        assert validate_queue_row(row) == []
    screened = judge_reversal_hump_unary(
        _metrics(expression=rows[0]["expression"], settings={"neutralization": "STATISTICAL", "decay": 0}, sharpe=1.80, fitness=1.05, returns=0.08, turnover=0.20, long_count=1000, short_count=900, drawdown=0.04)
    )
    assert screened["verdict"] == "hump_consultant_screen"
    assert screened["submit_allowed"] is False
    assert judge_reversal_hump_unary(
        _metrics(expression="hump(rank(-ts_mean(returns, 5)), 0.01)", settings={"neutralization": "STATISTICAL", "decay": 0}, sharpe=1.80, fitness=1.05, returns=0.08, turnover=0.20)
    )["verdict"] == "wrong_expression"
    missed = judge_price_gap_row(
        _metrics(expression=rows[1]["expression"], sharpe=0.20, fitness=0.05, returns=0.01, turnover=0.20, long_count=1000, short_count=900, drawdown=0.05),
        rows[1]["expression"],
    )
    assert missed["verdict"] == "new_thesis_rejected"
    assert missed["submit_allowed"] is False
    assert missed["next_step"] == "price_gap_closed"


def test_carrier_wave_keeps_one_weight_and_one_new_family():
    bundle = build_carrier_wave(seed=1)
    rows = bundle["wave1"]
    assert [row["expression"] for row in rows] == [
        "rank(-ts_mean(returns, 5)) + 0.10 * rank(-diff_current_vs_hist_pe_ratio)",
        "rank(-ts_rank(returns, 5))",
        "rank(total_yield_with_buybacks)",
    ]
    assert [row["settings"]["neutralization"] for row in rows] == ["STATISTICAL", "STATISTICAL", "INDUSTRY"]
    assert bundle["policy"]["max_batch_size"] == 3
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    assert bundle["card"]["auto_submit_allowed"] is False
    for row in rows:
        assert row["settings"]["decay"] == 0
        assert row["settings"]["region"] == "USA"
        assert row["auto_submit_allowed"] is False
        assert validate_queue_row(row) == []
    blend = rows[0]["expression"]
    lost = judge_reversal_blend(
        _metrics(
            expression=blend,
            settings={"neutralization": "STATISTICAL", "decay": 0},
            sharpe=1.50,
            fitness=0.90,
            returns=0.08,
            turnover=0.40,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert lost["verdict"] == "blend_lost_sharpe_pass"
    assert lost["submit_allowed"] is False
    assert lost["next_step"] == "blend_line_closed"
    screened = judge_reversal_blend(
        _metrics(
            expression=blend,
            settings={"neutralization": "STATISTICAL", "decay": 0},
            sharpe=1.80,
            fitness=1.05,
            returns=0.08,
            turnover=0.40,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert screened["verdict"] == "blend_consultant_screen"
    assert screened["submit_allowed"] is False
    assert screened["needs_user_confirmation"] is True
    assert (
        judge_reversal_blend(
            _metrics(
                expression="rank(-ts_mean(returns, 5))",
                settings={"neutralization": "STATISTICAL", "decay": 0},
                sharpe=1.80,
                fitness=1.05,
                returns=0.08,
                turnover=0.40,
            )
        )["verdict"]
        == "wrong_expression"
    )
    quiet = judge_ts_rank_reversal(
        _metrics(
            expression=rows[1]["expression"],
            settings={"neutralization": "STATISTICAL", "decay": 0},
            sharpe=1.80,
            fitness=0.70,
            returns=0.08,
            turnover=0.40,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert quiet["verdict"] == "ts_rank_underpowered"
    assert quiet["submit_allowed"] is False
    assert quiet["next_step"] == "ts_rank_line_closed"
    missed = judge_shareholder_yield(
        _metrics(
            expression=rows[2]["expression"],
            sharpe=0.30,
            fitness=0.10,
            returns=0.02,
            turnover=0.05,
            long_count=800,
            short_count=700,
            drawdown=0.20,
        )
    )
    assert missed["verdict"] == "new_thesis_rejected"
    assert missed["next_step"] == "shareholder_yield_closed"
    assert missed["submit_allowed"] is False
    wrong = judge_shareholder_yield(
        _metrics(
            expression="rank(earnings_yield_smartest_fy1)",
            sharpe=1.2,
            fitness=0.5,
            returns=0.05,
            turnover=0.2,
            long_count=800,
            short_count=700,
            drawdown=0.04,
        )
    )
    assert wrong["verdict"] == "wrong_expression"
    assert wrong["next_step"] == "simulation_incomplete"
    assert wrong["submit_allowed"] is False


def test_gap_close_wave_changes_one_variable_per_row():
    bundle = build_gap_close_wave(seed=1)
    rows = bundle["wave1"]
    assert [row["expression"] for row in rows] == [
        "rank(-diff_current_vs_hist_pe_ratio) + 0.10 * rank(-ts_mean(returns, 5))",
        "rank(-ts_mean(returns, 5))",
        "rank(-accruals_percentage_earnings)",
    ]
    assert [row["settings"]["neutralization"] for row in rows] == ["INDUSTRY", "FAST_FACTORS", "INDUSTRY"]
    assert bundle["policy"]["max_batch_size"] == 3
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    for row in rows:
        assert row["settings"]["decay"] == 0
        assert row["auto_submit_allowed"] is False
        assert validate_queue_row(row) == []
    lost = judge_pe_carrier(
        _metrics(
            expression=rows[0]["expression"],
            settings={"neutralization": "INDUSTRY", "decay": 0},
            sharpe=1.80,
            fitness=0.90,
            returns=0.08,
            turnover=0.10,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert lost["verdict"] == "pe_carrier_lost_fitness"
    assert lost["submit_allowed"] is False
    assert lost["next_step"] == "pe_carrier_closed"
    missed = judge_pe_carrier(
        _metrics(
            expression=rows[0]["expression"],
            settings={"neutralization": "INDUSTRY", "decay": 0},
            sharpe=1.55,
            fitness=1.10,
            returns=0.08,
            turnover=0.10,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert missed["verdict"] == "pe_carrier_missed_sharpe"
    assert missed["submit_allowed"] is False
    screened = judge_pe_carrier(
        _metrics(
            expression=rows[0]["expression"],
            settings={"neutralization": "INDUSTRY", "decay": 0},
            sharpe=1.70,
            fitness=1.10,
            returns=0.08,
            turnover=0.10,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert screened["verdict"] == "pe_carrier_consultant_screen"
    assert screened["submit_allowed"] is False
    assert screened["needs_user_confirmation"] is True
    assert (
        judge_pe_carrier(
            _metrics(
                expression="rank(-diff_current_vs_hist_pe_ratio)",
                settings={"neutralization": "INDUSTRY", "decay": 0},
                sharpe=1.70,
                fitness=1.10,
                returns=0.08,
                turnover=0.10,
            )
        )["verdict"]
        == "wrong_expression"
    )
    quiet = judge_fast_factors_reversal(
        _metrics(
            expression=rows[1]["expression"],
            settings={"neutralization": "FAST_FACTORS", "decay": 0},
            sharpe=1.50,
            fitness=0.90,
            returns=0.08,
            turnover=0.40,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert quiet["verdict"] == "fast_factors_lost_sharpe_pass"
    assert quiet["submit_allowed"] is False
    assert quiet["next_step"] == "fast_factors_line_closed"
    assert (
        judge_fast_factors_reversal(
            _metrics(
                expression=rows[1]["expression"],
                settings={"neutralization": "INDUSTRY", "decay": 0},
                sharpe=1.90,
                fitness=1.05,
                returns=0.08,
                turnover=0.40,
            )
        )["verdict"]
        == "wrong_neutralization"
    )
    closed = judge_accruals(
        _metrics(
            expression=rows[2]["expression"],
            sharpe=0.30,
            fitness=0.10,
            returns=0.02,
            turnover=0.05,
            long_count=800,
            short_count=700,
            drawdown=0.20,
        )
    )
    assert closed["verdict"] == "new_thesis_rejected"
    assert closed["next_step"] == "accruals_closed"
    assert closed["submit_allowed"] is False


def test_cluster_break_wave_uses_one_window_and_one_weight():
    bundle = build_cluster_break_wave(seed=1)
    rows = bundle["wave1"]
    assert [row["expression"] for row in rows] == [
        "rank(-ts_zscore(diff_current_vs_hist_pe_ratio, 60))",
        "rank(-oth466_a_bi)",
        "rank(-diff_current_vs_hist_pe_ratio) + 0.10 * rank(-oth466_a_bi)",
    ]
    assert [row["settings"]["neutralization"] for row in rows] == ["INDUSTRY", "INDUSTRY", "INDUSTRY"]
    assert bundle["policy"]["max_batch_size"] == 3
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    for row in rows:
        assert row["settings"]["decay"] == 0
        assert row["auto_submit_allowed"] is False
        assert validate_queue_row(row) == []
    missed = judge_pe_rerate(
        _metrics(
            expression=rows[0]["expression"],
            settings={"neutralization": "INDUSTRY", "decay": 0},
            sharpe=1.40,
            fitness=1.10,
            returns=0.08,
            turnover=0.10,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert missed["verdict"] == "pe_rerate_closed"
    assert missed["submit_allowed"] is False
    screened = judge_pe_rerate(
        _metrics(
            expression=rows[0]["expression"],
            settings={"neutralization": "INDUSTRY", "decay": 0},
            sharpe=1.70,
            fitness=1.10,
            returns=0.08,
            turnover=0.10,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert screened["verdict"] == "pe_rerate_consultant_screen"
    assert screened["submit_allowed"] is False
    assert screened["needs_user_confirmation"] is True
    quiet = judge_goodwill(
        _metrics(
            expression=rows[1]["expression"],
            sharpe=0.20,
            fitness=0.05,
            returns=0.01,
            turnover=0.05,
            long_count=800,
            short_count=700,
            drawdown=0.10,
        )
    )
    assert quiet["verdict"] == "new_thesis_rejected"
    assert quiet["next_step"] == "goodwill_closed"
    assert quiet["submit_allowed"] is False
    blend = judge_pe_goodwill(
        _metrics(
            expression=rows[2]["expression"],
            settings={"neutralization": "INDUSTRY", "decay": 0},
            sharpe=1.70,
            fitness=1.10,
            returns=0.08,
            turnover=0.10,
            long_count=1000,
            short_count=900,
            drawdown=0.04,
        )
    )
    assert blend["verdict"] == "pe_goodwill_consultant_screen"
    assert blend["submit_allowed"] is False
    assert (
        judge_pe_goodwill(
            _metrics(
                expression=rows[0]["expression"],
                settings={"neutralization": "INDUSTRY", "decay": 0},
                sharpe=1.70,
                fitness=1.10,
                returns=0.08,
                turnover=0.10,
            )
        )["verdict"]
        == "wrong_expression"
    )


def test_cluster_neutral_wave_changes_one_setting():
    bundle = build_cluster_neutral_wave(seed=1)
    rows = bundle["wave1"]
    assert [row["expression"] for row in rows] == [
        "rank(-diff_current_vs_hist_pe_ratio) + 0.10 * rank(-ts_mean(returns, 5))",
        "rank(mdl31_ass_tvr_last_qtr)",
    ]
    assert [row["settings"]["neutralization"] for row in rows] == ["STATISTICAL", "INDUSTRY"]
    assert bundle["policy"]["max_batch_size"] == 2
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    for row in rows:
        assert row["settings"]["decay"] == 0
        assert row["auto_submit_allowed"] is False
        assert validate_queue_row(row) == []
    lost = judge_pe_blend_statistical(
        _metrics(
            expression=rows[0]["expression"],
            settings={"neutralization": "STATISTICAL", "decay": 0},
            sharpe=1.40,
            fitness=1.20,
            returns=0.08,
            turnover=0.12,
            long_count=1000,
            short_count=900,
            drawdown=0.05,
        )
    )
    assert lost["verdict"] == "pe_blend_statistical_closed"
    assert lost["submit_allowed"] is False
    screened = judge_pe_blend_statistical(
        _metrics(
            expression=rows[0]["expression"],
            settings={"neutralization": "STATISTICAL", "decay": 0},
            sharpe=1.70,
            fitness=1.20,
            returns=0.08,
            turnover=0.12,
            long_count=1000,
            short_count=900,
            drawdown=0.05,
        )
    )
    assert screened["verdict"] == "pe_blend_statistical_consultant_screen"
    assert screened["submit_allowed"] is False
    assert screened["needs_user_confirmation"] is True
    assert (
        judge_pe_blend_statistical(
            _metrics(
                expression=rows[0]["expression"],
                settings={"neutralization": "INDUSTRY", "decay": 0},
                sharpe=1.70,
                fitness=1.20,
                returns=0.08,
                turnover=0.12,
            )
        )["verdict"]
        == "wrong_neutralization"
    )
    missed = judge_asset_turnover(
        _metrics(
            expression=rows[1]["expression"],
            sharpe=0.30,
            fitness=0.10,
            returns=0.02,
            turnover=0.05,
            long_count=800,
            short_count=700,
            drawdown=0.20,
        )
    )
    assert missed["verdict"] == "new_thesis_rejected"
    assert missed["next_step"] == "asset_turnover_closed"
    assert missed["submit_allowed"] is False


def test_subindustry_blend_is_the_last_neutralization():
    bundle = build_subindustry_blend(seed=1)
    row = bundle["wave1"][0]
    assert row["expression"] == "rank(-diff_current_vs_hist_pe_ratio) + 0.10 * rank(-ts_mean(returns, 5))"
    assert row["settings"]["neutralization"] == "SUBINDUSTRY"
    assert row["settings"]["decay"] == 0
    assert row["auto_submit_allowed"] is False
    assert bundle["policy"]["max_batch_size"] == 1
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    assert bundle["policy"]["auto_submit_allowed"] is False
    assert validate_queue_row(row) == []
    lost = judge_pe_blend_subindustry(
        _metrics(
            expression=row["expression"],
            settings={"neutralization": "SUBINDUSTRY", "decay": 0},
            sharpe=1.50,
            fitness=1.20,
            returns=0.08,
            turnover=0.12,
            long_count=1000,
            short_count=900,
            drawdown=0.05,
        )
    )
    assert lost["verdict"] == "pe_blend_subindustry_closed"
    assert lost["submit_allowed"] is False
    screened = judge_pe_blend_subindustry(
        _metrics(
            expression=row["expression"],
            settings={"neutralization": "SUBINDUSTRY", "decay": 0},
            sharpe=1.70,
            fitness=1.20,
            returns=0.08,
            turnover=0.12,
            long_count=1000,
            short_count=900,
            drawdown=0.05,
        )
    )
    assert screened["verdict"] == "pe_blend_subindustry_consultant_screen"
    assert screened["submit_allowed"] is False
    assert screened["needs_user_confirmation"] is True


def test_consultant_screen_does_not_submit():
    record = _metrics(sharpe=1.70, fitness=1.20, returns=0.08, turnover=0.20)
    verdict = judge_decay_probe(record)
    assert verdict["consultant_screen_pass"] is True
    assert verdict["submit_allowed"] is False
    assert verdict["verdict"] == "decay_improved"


def test_cli_writes_one_decay_row(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/build_research_protocol_v2.py",
            "--card",
            str(tmp_path / "card.json"),
            "--queue",
            str(tmp_path / "queue.jsonl"),
            "--policy",
            str(tmp_path / "policy.json"),
            "--summary",
            str(tmp_path / "summary.md"),
            "--seed",
            "1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    rows = [json.loads(line) for line in (tmp_path / "queue.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["settings"]["decay"] == 4
    assert "Submit Alpha: disabled" in completed.stdout
    source = Path("generation_two/tools/build_research_protocol_v2.py").read_text(encoding="utf-8")
    assert "simulator_tester" not in source
    assert "credential" not in source
