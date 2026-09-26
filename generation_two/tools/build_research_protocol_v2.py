"""Pre-registered follow-ups after the failed 66-day lookback.

Each runnable queue changes one factor. Later probes stay in code until the
previous gate passes. This module does not simulate, submit, or read a database.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


ROOT = Path(__file__).resolve().parents[2]
FIELD = "anl10_cpsfq1_smart_ests_v1_2357"
SURPRISE_FIELD = "anl10_cpsfq1_pred_surps_v2_2364"
LEVEL_EXPRESSION = f"ts_zscore({FIELD}, 20)"
REVISION_EXPRESSION = f"ts_delta({FIELD}, 20)"
SURPRISE_EXPRESSION = f"ts_zscore({SURPRISE_FIELD}, 20)"
SURPRISE_RANK_EXPRESSION = f"rank({SURPRISE_FIELD})"
SURPRISE_ZSCORE_PARENT = {
    "alpha_id": "0mXgn9mv",
    "expression": SURPRISE_EXPRESSION,
    "sharpe": 0.38,
    "fitness": 0.06,
    "returns": 0.0121,
    "turnover": 0.4237,
    "drawdown": 0.0632,
}
REVISION_SCORE_FIELD = "secondary_earnings_revision_component_medium_term_2"
REVISION_SCORE_EXPRESSION = f"rank({REVISION_SCORE_FIELD})"
EARNINGS_YIELD_FIELD = "earnings_yield_smartest_fy1"
EARNINGS_YIELD_EXPRESSION = f"rank({EARNINGS_YIELD_FIELD})"
ROA_FIELD = "anl44_roa_best_eeps_cur_yr"
ROA_EXPRESSION = f"rank({ROA_FIELD})"
RETURN_DRAWDOWN_MIN = 1.1

BASELINE_METRICS = {
    "alpha_id": "xA3Gg3xq",
    "expression": LEVEL_EXPRESSION,
    "sharpe": 0.58,
    "fitness": 0.13,
    "returns": 0.0207,
    "turnover": 0.4118,
}

DECAY_HELPFUL = {
    "min_fitness_delta": 0.05,
    "min_sharpe_delta": -0.05,
    "min_turnover_drop": 0.05,
}
DECAY_HARM = {"max_sharpe_delta_before_stop": -0.05}
NEUTRALIZATION_HELPFUL = {"min_sharpe_delta": 0.10, "min_fitness_delta": 0.0}
NEW_THESIS_GATE = {
    "sharpe_gte": 0.70,
    "fitness_gte": 0.25,
    "returns_gte": 0.03,
    "turnover_gt": 0.01,
    "turnover_lt": 0.70,
    "min_side_ratio": 0.5,
}
CONSULTANT_SCREEN = {"sharpe_gt": 1.58, "fitness_gt": 1.0, "turnover_gt": 0.01, "turnover_lt": 0.70}
COMPARISON_EPSILON = 1e-9

BASE_SETTINGS = {
    "language": "Fast Expression",
    "instrument_type": "Equity",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "neutralization": "INDUSTRY",
    "decay": 0,
    "pasteurization": "On",
    "truncation": 0.08,
}

DEFAULTS = {
    "card": ROOT / "generation_two" / "memory" / "hypothesis_batch_002.json",
    "queue": ROOT / "generation_two" / "memory" / "hypothesis_batch_002_queue.jsonl",
    "policy": ROOT / "generation_two" / "memory" / "hypothesis_batch_002_policy.json",
    "summary": ROOT / "generation_two" / "reports" / "hypothesis_batch_002.md",
}


def build_decay_probe(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """Return the single decay=4 probe. Decay 8 is not queued."""

    created_at = _generated_at(seed)
    row = _row(
        queue_id="hypothesis_batch_002_0001",
        expression=LEVEL_EXPRESSION,
        created_at=created_at,
        settings=_settings(decay=4),
        role="decay_4",
        reason="Decay 4 only. Same expression and neutralization as the replicated baseline.",
    )
    card = {
        "batch_id": "hypothesis_batch_002",
        "hypothesis_id": "analyst_q1_cps_decay_v1",
        "created_at": created_at,
        "seed": seed,
        "single_variable": "decay",
        "baseline": dict(BASELINE_METRICS),
        "probe_decay": 4,
        "held_decay": 8,
        "held_rule": "Queue decay 8 only when decay 4 is underpowered: Sharpe delta >= -0.05 and the helpful gate misses.",
        "stop_rule": "If Sharpe delta < -0.05, stop. Do not try decay 2, 5, 6, 8, or 10.",
        "helpful_gate": dict(DECAY_HELPFUL),
        "settings": _settings(decay=4),
        "auto_submit_allowed": False,
    }
    policy = _policy("analyst_q1_cps_decay_v1")
    return {"card": card, "wave1": [row], "policy": policy}


def build_neutralization_probe(*, seed: Optional[int] = None) -> Dict[str, Any]:
    row = _row(
        queue_id="hypothesis_batch_003_0001",
        expression=LEVEL_EXPRESSION,
        created_at=_generated_at(seed),
        settings=_settings(neutralization="SUBINDUSTRY"),
        role="neutralization_subindustry",
        reason="SUBINDUSTRY only. Decay stays 0.",
    )
    return {"wave1": [row], "policy": _policy("analyst_q1_cps_neutralization_v1")}


def build_revision_probe(*, seed: Optional[int] = None) -> Dict[str, Any]:
    row = _row(
        queue_id="hypothesis_batch_004_0001",
        expression=REVISION_EXPRESSION,
        created_at=_generated_at(seed),
        settings=_settings(),
        role="revision_delta_20",
        reason="New thesis: 20-day change in the same Q1 cash-per-share estimate. Decay stays 0.",
    )
    return {"wave1": [row], "policy": _policy("analyst_q1_cps_revision_v1")}


def build_surprise_probe(*, seed: Optional[int] = None) -> Dict[str, Any]:
    row = _row(
        queue_id="hypothesis_batch_005_0001",
        expression=SURPRISE_EXPRESSION,
        created_at=_generated_at(seed),
        settings=_settings(),
        role="surprise_level_20",
        reason="New thesis: 20-day z-score of predicted Q1 cash-per-share surprise. Decay stays 0.",
    )
    return {"wave1": [row], "policy": _policy("analyst_q1_cps_surprise_v1")}


def judge_decay_probe(record: Dict[str, Any]) -> Dict[str, Any]:
    """Classify decay 4. Submit Alpha stays off in every branch."""

    if not isinstance(record, dict):
        return _decision("not_simulated", {}, False, False)
    if str(record.get("simulation_status") or "") != "simulation_succeeded":
        status = "simulation_incomplete" if str(record.get("simulation_status") or "") == "simulation_failed" else "not_simulated"
        return _decision(status, {}, False, False)
    if str(record.get("expression") or LEVEL_EXPRESSION) not in ("", LEVEL_EXPRESSION):
        return _decision("wrong_expression", {}, False, False)
    if _int_or_none(_settings_value(record, "decay")) not in (None, 4):
        return _decision("wrong_decay", {}, False, False)
    deltas = _deltas(record)
    if _missing_core(record):
        return _decision("metrics_unreadable", deltas, False, False)
    harmful = float(deltas["sharpe_delta"]) < DECAY_HARM["max_sharpe_delta_before_stop"] - COMPARISON_EPSILON
    helpful = _helpful_decay(deltas)
    if harmful:
        verdict = "decay_harmful_stop"
        escalate = False
    elif helpful:
        verdict = "decay_improved"
        escalate = False
    else:
        verdict = "decay_underpowered"
        escalate = True
    return _decision(verdict, deltas, helpful, _consultant(record), escalate_decay_8=escalate)


def judge_decay_stability(baseline: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    """Decay 8 is allowed only after decay 4 was helpful or underpowered."""

    if not isinstance(record, dict) or str(record.get("simulation_status") or "") != "simulation_succeeded":
        return _decision("simulation_incomplete", {}, False, False)
    if _int_or_none(_settings_value(record, "decay")) not in (None, 8):
        return _decision("wrong_decay", {}, False, False)
    parent = str(baseline.get("decay_verdict") or "")
    if parent not in ("decay_improved", "decay_underpowered"):
        return _decision("decay_8_not_released", {}, False, False)
    deltas = _deltas(record)
    if _missing_core(record):
        return _decision("metrics_unreadable", deltas, False, False)
    passed = _helpful_decay(deltas)
    verdict = "decay_effect_supported" if passed else "decay_8_no_improvement"
    return _decision(verdict, deltas, passed, _consultant(record), escalate_decay_8=False)


def judge_neutralization_probe(record: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(record, dict) or str(record.get("simulation_status") or "") != "simulation_succeeded":
        return _decision("not_simulated" if not isinstance(record, dict) else "simulation_incomplete", {}, False, False)
    if str(record.get("expression") or "") not in ("", LEVEL_EXPRESSION):
        return _decision("wrong_expression", {}, False, False)
    deltas = _deltas(record)
    if _missing_core(record):
        return _decision("metrics_unreadable", deltas, False, False)
    passed = (
        float(deltas["sharpe_delta"]) + COMPARISON_EPSILON >= NEUTRALIZATION_HELPFUL["min_sharpe_delta"]
        and float(deltas["fitness_delta"]) + COMPARISON_EPSILON >= NEUTRALIZATION_HELPFUL["min_fitness_delta"]
        and float(deltas["probe_returns"]) > 0
        and float(deltas["probe_sharpe"]) > 0
    )
    return _decision("neutralization_improved" if passed else "neutralization_no_improvement", deltas, passed, _consultant(record))


def build_revision_score_probe(*, seed: Optional[int] = None) -> Dict[str, Any]:
    row = _row(
        queue_id="hypothesis_batch_006_0001",
        expression=REVISION_SCORE_EXPRESSION,
        created_at=_generated_at(seed),
        settings=_settings(),
        role="revision_score_rank",
        reason="Single test of the medium-term secondary-earnings revision score. No extra operator or lookback.",
    )
    return {"wave1": [row], "policy": _policy("secondary_earnings_revision_score_v1")}


def build_earnings_yield_probe(*, seed: Optional[int] = None) -> Dict[str, Any]:
    row = _row(
        queue_id="hypothesis_batch_007_0001",
        expression=EARNINGS_YIELD_EXPRESSION,
        created_at=_generated_at(seed),
        settings=_settings(),
        role="earnings_yield_rank",
        reason="Cross-sectional FY1 SmartEstimate earnings yield. One operator, no lookback sweep.",
    )
    return {"wave1": [row], "policy": _policy("fy1_earnings_yield_v1")}


def build_surprise_rank_probe(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """Rank the same predicted-surprise field already tested as a 20-day z-score."""

    created_at = _generated_at(seed)
    row = _row(
        queue_id="hypothesis_batch_009_0001",
        expression=SURPRISE_RANK_EXPRESSION,
        created_at=created_at,
        settings=_settings(),
        role="surprise_rank",
        reason="One variable versus ts_zscore of the same predicted surprise: cross-sectional rank only.",
    )
    card = {
        "batch_id": "hypothesis_batch_009",
        "hypothesis_id": "analyst_q1_predicted_surprise_rank_v1",
        "created_at": created_at,
        "seed": seed,
        "single_variable": "operator_shell",
        "parent": dict(SURPRISE_ZSCORE_PARENT),
        "expression": SURPRISE_RANK_EXPRESSION,
        "held_rule": "No decay, neutralization, truncation, or second operator follows this row.",
        "stop_rule": "Any miss closes the cross-sectional surprise level. A pass stops for review and does not submit.",
        "gate": dict(NEW_THESIS_GATE),
        "return_drawdown_min": RETURN_DRAWDOWN_MIN,
        "settings": _settings(),
        "auto_submit_allowed": False,
    }
    return {"card": card, "wave1": [row], "policy": _policy("analyst_q1_predicted_surprise_rank_v1")}


QUALITY_WAVE = (
    {
        "queue_id": "hypothesis_batch_010_0001",
        "role": "short_interest_level",
        "field": "country_percentile_rank_shares_sold_metric",
        "dataset": "shortinterest2",
        "coverage": 0.9415,
        "alpha_count": 12,
        "hypothesis": "Stocks shorted more heavily than other US names have worse subsequent returns.",
    },
    {
        "queue_id": "hypothesis_batch_010_0002",
        "role": "earnings_announcement_drift",
        "field": "pct_move_announcement_1",
        "dataset": "earnings4",
        "coverage": 0.9692,
        "alpha_count": 11,
        "hypothesis": "The most recent earnings-announcement return continues.",
    },
    {
        "queue_id": "hypothesis_batch_010_0003",
        "role": "implied_volatility_skew",
        "field": "implied_volatility_skew_opint",
        "dataset": "option4",
        "coverage": 1.0,
        "alpha_count": 8,
        "hypothesis": "Richer downside implied volatility than at-the-money calls predicts subsequent returns.",
    },
)


def build_quality_wave(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """Three independent rank probes. A miss on one does not cancel the others."""

    created_at = _generated_at(seed)
    rows = []
    for spec in QUALITY_WAVE:
        expression = f"rank({spec['field']})"
        rows.append(
            _row(
                queue_id=spec["queue_id"],
                expression=expression,
                created_at=created_at,
                settings=_settings(),
                role=spec["role"],
                reason=spec["hypothesis"],
            )
        )
    policy = _policy("usa_d1_quality_wave_v1")
    policy["max_batch_size"] = len(rows)
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_010",
        "hypothesis_id": "usa_d1_quality_wave_v1",
        "created_at": created_at,
        "seed": seed,
        "independence": "Each row is a separate mechanism. A miss does not cancel the remaining rows.",
        "held_rule": "No decay, neutralization, truncation, or second operator follows any row.",
        "stop_rule": "Judge every row. A pass or an inverse Sharpe at or below -1 stops for review. Other misses close only that row.",
        "gate": dict(NEW_THESIS_GATE),
        "return_drawdown_min": RETURN_DRAWDOWN_MIN,
        "settings": _settings(),
        "auto_submit_allowed": False,
        "probes": [
            {
                "role": spec["role"],
                "expression": f"rank({spec['field']})",
                "dataset": spec["dataset"],
                "coverage": spec["coverage"],
                "alpha_count": spec["alpha_count"],
                "hypothesis": spec["hypothesis"],
            }
            for spec in QUALITY_WAVE
        ],
    }
    return {"card": card, "wave1": rows, "policy": policy}


FAMILY_WAVE = (
    {
        "queue_id": "hypothesis_batch_011_0001",
        "role": "value_change",
        "expression": "ts_zscore(earnings_yield_smartest_fy1, 60)",
        "dataset": "other685",
        "hypothesis": "A stock's own 60-day deviation in FY1 earnings yield, not the yield level, predicts return.",
    },
    {
        "queue_id": "hypothesis_batch_011_0002",
        "role": "quality_change",
        "expression": "ts_zscore(anl44_roa_best_eeps_cur_yr, 60)",
        "dataset": "analyst44",
        "hypothesis": "A stock's own 60-day deviation in the current-year ROA estimate predicts return.",
    },
    {
        "queue_id": "hypothesis_batch_011_0003",
        "role": "short_interest_change",
        "expression": "ts_delta(country_percentile_rank_shares_sold_metric, 20)",
        "dataset": "shortinterest2",
        "hypothesis": "A 20-day increase in relative short interest predicts worse subsequent returns.",
    },
    {
        "queue_id": "hypothesis_batch_011_0004",
        "role": "skew_change",
        "expression": "ts_delta(implied_volatility_skew_opint, 20)",
        "dataset": "option4",
        "hypothesis": "A 20-day change in put-versus-call implied-volatility skew predicts return.",
    },
    {
        "queue_id": "hypothesis_batch_011_0005",
        "role": "sentiment_change",
        "expression": "ts_zscore(scl12_sentiment, 20)",
        "dataset": "socialmedia12",
        "hypothesis": "Unusual sentiment versus the stock's own 20-day history predicts return.",
    },
    {
        "queue_id": "hypothesis_batch_011_0006",
        "role": "institutional_buying_change",
        "expression": "ts_zscore(count_institutional_buyers_security, 60)",
        "dataset": "institutions6",
        "hypothesis": "Unusual institutional buying versus the stock's own 60-day history predicts return.",
    },
    {
        "queue_id": "hypothesis_batch_011_0007",
        "role": "short_horizon_return",
        "expression": "rank(ts_mean(returns, 5))",
        "dataset": "pv1",
        "hypothesis": "The last five days of return continue or reverse. A large negative Sharpe is the reversal case.",
    },
    {
        "queue_id": "hypothesis_batch_011_0008",
        "role": "medium_horizon_return",
        "expression": "rank(ts_mean(returns, 60))",
        "dataset": "pv1",
        "hypothesis": "The last 60 days of return continue.",
    },
    {
        "queue_id": "hypothesis_batch_011_0009",
        "role": "volatility_level",
        "expression": "rank(ts_std_dev(returns, 60))",
        "dataset": "pv1",
        "hypothesis": "Higher 60-day return volatility predicts worse subsequent returns.",
    },
)


def build_family_wave(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """One expression for each untouched economic family. Rows do not gate each other."""

    created_at = _generated_at(seed)
    rows = [
        _row(
            queue_id=spec["queue_id"],
            expression=spec["expression"],
            created_at=created_at,
            settings=_settings(),
            role=spec["role"],
            reason=spec["hypothesis"],
        )
        for spec in FAMILY_WAVE
    ]
    policy = _policy("usa_d1_family_wave_v1")
    policy["max_batch_size"] = len(rows)
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_011",
        "hypothesis_id": "usa_d1_family_wave_v1",
        "created_at": created_at,
        "seed": seed,
        "independence": "Each row is one family. A miss does not cancel the remaining rows.",
        "held_rule": "No second field, decay, neutralization, or extra operator follows any row.",
        "stop_rule": "Judge every completed row. Do not flip a sign unless Sharpe is at or below -1.",
        "gate": dict(NEW_THESIS_GATE),
        "return_drawdown_min": RETURN_DRAWDOWN_MIN,
        "settings": _settings(),
        "auto_submit_allowed": False,
        "probes": [
            {
                "role": spec["role"],
                "expression": spec["expression"],
                "dataset": spec["dataset"],
                "hypothesis": spec["hypothesis"],
            }
            for spec in FAMILY_WAVE
        ],
    }
    return {"card": card, "wave1": rows, "policy": policy}


YIELD_Z60_PARENT = {
    "alpha_id": "88jJnGQz",
    "expression": "ts_zscore(earnings_yield_smartest_fy1, 60)",
    "sharpe": 1.12,
    "fitness": 0.51,
    "returns": 0.0524,
    "turnover": 0.2538,
    "drawdown": 0.0909,
    "return_drawdown": 0.5765,
}
RANK_WRAPPER_GATE = {
    "min_sharpe": 1.02,
    "min_fitness": 0.40,
    "min_return_drawdown": 0.68,
}
REVERSAL_PARENT = {
    "alpha_id": "P02zpNrW",
    "expression": "rank(ts_mean(returns, 5))",
    "sharpe": -1.32,
    "fitness": -0.61,
    "returns": -0.128,
    "turnover": 0.5971,
    "drawdown": 1.2979,
}

CHECK_WAVE = (
    {
        "queue_id": "hypothesis_batch_012_0001",
        "role": "yield_z60_rank_wrapper",
        "expression": "rank(ts_zscore(earnings_yield_smartest_fy1, 60))",
        "hypothesis": "Cross-sectional rank of the 60-day earnings-yield z-score improves return over drawdown without giving back the Sharpe.",
    },
    {
        "queue_id": "hypothesis_batch_012_0002",
        "role": "five_day_reversal",
        "expression": "rank(-ts_mean(returns, 5))",
        "hypothesis": "The measured five-day return is an inverse. Recent years are the negative leg, so the reversed sign is the reversal test.",
    },
    {
        "queue_id": "hypothesis_batch_012_0003",
        "role": "yield_z20",
        "expression": "ts_zscore(earnings_yield_smartest_fy1, 20)",
        "hypothesis": "A 20-day earnings-yield deviation responds to 2022-2023, where the 60-day window faded.",
    },
)


def build_check_wave(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """Three probes aimed at the platform check gaps. Submit stays off."""

    created_at = _generated_at(seed)
    rows = [
        _row(
            queue_id=spec["queue_id"],
            expression=spec["expression"],
            created_at=created_at,
            settings=_settings(),
            role=spec["role"],
            reason=spec["hypothesis"],
        )
        for spec in CHECK_WAVE
    ]
    policy = _policy("usa_d1_check_gap_v1")
    policy["max_batch_size"] = len(rows)
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_012",
        "hypothesis_id": "usa_d1_check_gap_v1",
        "created_at": created_at,
        "seed": seed,
        "yield_parent": dict(YIELD_Z60_PARENT),
        "reversal_parent": dict(REVERSAL_PARENT),
        "rank_wrapper_gate": dict(RANK_WRAPPER_GATE),
        "platform_gaps": {
            "LOW_SHARPE": {"value": 1.12, "limit": 1.58, "result": "WARNING"},
            "LOW_FITNESS": {"value": 0.51, "limit": 1.0, "result": "WARNING"},
            "LOW_2Y_SHARPE": {"value": 0.42, "limit": 1.58, "result": "WARNING"},
        },
        "held_rule": "No decay, neutralization, or submission follows this wave.",
        "settings": _settings(),
        "auto_submit_allowed": False,
        "probes": [
            {"role": spec["role"], "expression": spec["expression"], "hypothesis": spec["hypothesis"]}
            for spec in CHECK_WAVE
        ],
    }
    return {"card": card, "wave1": rows, "policy": policy}


def judge_yield_rank_wrapper(record: Dict[str, Any]) -> Dict[str, Any]:
    """Rank wrapper must keep most of the Sharpe and raise return over drawdown."""

    expression = "rank(ts_zscore(earnings_yield_smartest_fy1, 60))"
    decision = _judge_ranked_level(record, expression)
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if decision["verdict"] != "score_candidate":
        if decision["verdict"] in ("new_thesis_rejected", "score_fragile_stop"):
            decision["next_step"] = "rank_wrapper_closed"
        else:
            decision["next_step"] = "simulation_incomplete"
        return decision
    drawdown = _float_or_none(record.get("drawdown"))
    returns = _float_or_none(record.get("returns"))
    sharpe = _float_or_none(record.get("sharpe"))
    fitness = _float_or_none(record.get("fitness"))
    ratio = None if drawdown is None or drawdown <= 0 or returns is None else returns / drawdown
    improved = (
        sharpe is not None
        and fitness is not None
        and ratio is not None
        and sharpe + COMPARISON_EPSILON >= RANK_WRAPPER_GATE["min_sharpe"]
        and fitness + COMPARISON_EPSILON >= RANK_WRAPPER_GATE["min_fitness"]
        and ratio + COMPARISON_EPSILON >= RANK_WRAPPER_GATE["min_return_drawdown"]
    )
    decision["deltas"] = dict(decision.get("deltas") or {})
    decision["deltas"]["return_drawdown"] = ratio
    if not improved:
        decision["verdict"] = "rank_wrapper_no_improvement"
        decision["probe_pass"] = False
        decision["next_step"] = "rank_wrapper_closed"
        return decision
    decision["verdict"] = "rank_wrapper_improved"
    decision["probe_pass"] = True
    decision["needs_user_confirmation"] = True
    decision["next_step"] = "stop_for_platform_checks"
    return decision


REVERSAL_MEASURED = {
    "alpha_id": "GrbzGzm3",
    "expression": "rank(-ts_mean(returns, 5))",
    "sharpe": 1.32,
    "fitness": 0.61,
    "returns": 0.128,
    "turnover": 0.5971,
    "drawdown": 0.1115,
    "return_drawdown": 1.148,
    "low_2y_sharpe": 1.86,
    "risk_neutralized_sharpe": 3.86,
}
GAP_WAVE = (
    {
        "queue_id": "hypothesis_batch_013_0001",
        "role": "reversal_statistical_neutralization",
        "expression": "rank(-ts_mean(returns, 5))",
        "neutralization": "STATISTICAL",
        "hypothesis": "The five-day reversal checks at Sharpe 1.32 while its risk-neutralized Sharpe is 3.86. Statistical neutralization is the one settings change aimed at that gap.",
    },
    {
        "queue_id": "hypothesis_batch_013_0002",
        "role": "twenty_day_reversal",
        "expression": "rank(-ts_mean(returns, 20))",
        "neutralization": "INDUSTRY",
        "hypothesis": "A 20-day reversal keeps the recent-year sign and lowers the turnover that holds Fitness at 0.61.",
    },
    {
        "queue_id": "hypothesis_batch_013_0003",
        "role": "reversal_yield_blend",
        "expression": "rank(-ts_mean(returns, 5)) + 0.10 * rank(ts_zscore(earnings_yield_smartest_fy1, 60))",
        "neutralization": "INDUSTRY",
        "hypothesis": "The reversal is strong in 2022-2023 and the 60-day earnings-yield z-score is strong in 2016-2017 and 2019-2021. A 0.10 yield rank is the one conservative overlay.",
    },
)


def build_gap_wave(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """Three probes aimed at the five-day reversal's remaining consultant gaps."""

    created_at = _generated_at(seed)
    rows = [
        _row(
            queue_id=spec["queue_id"],
            expression=spec["expression"],
            created_at=created_at,
            settings=_settings(neutralization=spec["neutralization"]),
            role=spec["role"],
            reason=spec["hypothesis"],
        )
        for spec in GAP_WAVE
    ]
    policy = _policy("usa_d1_reversal_gap_v1")
    policy["max_batch_size"] = len(rows)
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_013",
        "hypothesis_id": "usa_d1_reversal_gap_v1",
        "created_at": created_at,
        "seed": seed,
        "reversal_parent": dict(REVERSAL_MEASURED),
        "held_rule": "One neutralization, one horizon, and one 0.10 blend. No second weight, decay, or submission follows.",
        "settings_default": _settings(),
        "auto_submit_allowed": False,
        "probes": [
            {
                "role": spec["role"],
                "expression": spec["expression"],
                "neutralization": spec["neutralization"],
                "hypothesis": spec["hypothesis"],
            }
            for spec in GAP_WAVE
        ],
    }
    return {"card": card, "wave1": rows, "policy": policy}


def judge_reversal_statistical(record: Dict[str, Any]) -> Dict[str, Any]:
    """Statistical neutralization must beat the measured five-day reversal. Submit stays off."""

    expression = REVERSAL_MEASURED["expression"]
    if not isinstance(record, dict) or str(record.get("simulation_status") or "") != "simulation_succeeded":
        decision = _decision("not_simulated" if not isinstance(record, dict) else "simulation_incomplete", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    if str(record.get("expression") or "") != expression:
        decision = _decision("wrong_expression", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    neutralization = _settings_value(record, "neutralization")
    if neutralization is not None and str(neutralization).upper() != "STATISTICAL":
        decision = _decision("wrong_neutralization", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    if _int_or_none(_settings_value(record, "decay")) not in (None, 0):
        decision = _decision("wrong_decay", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    sharpe = _float_or_none(record.get("sharpe"))
    fitness = _float_or_none(record.get("fitness"))
    returns = _float_or_none(record.get("returns"))
    if sharpe is None or fitness is None or returns is None:
        decision = _decision("metrics_unreadable", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    deltas = {
        "sharpe_delta": sharpe - REVERSAL_MEASURED["sharpe"],
        "fitness_delta": fitness - REVERSAL_MEASURED["fitness"],
        "probe_sharpe": sharpe,
        "probe_fitness": fitness,
        "probe_returns": returns,
    }
    consultant = _consultant(record)
    decision = _decision("neutralization_no_improvement", deltas, False, consultant)
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if consultant:
        decision["verdict"] = "consultant_screen_pass"
        decision["probe_pass"] = True
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if deltas["sharpe_delta"] < DECAY_HARM["max_sharpe_delta_before_stop"] - COMPARISON_EPSILON:
        decision["verdict"] = "neutralization_harmful_stop"
        decision["next_step"] = "neutralization_line_closed"
        return decision
    improved = (
        deltas["sharpe_delta"] + COMPARISON_EPSILON >= NEUTRALIZATION_HELPFUL["min_sharpe_delta"]
        and deltas["fitness_delta"] + COMPARISON_EPSILON >= NEUTRALIZATION_HELPFUL["min_fitness_delta"]
        and returns > 0
        and sharpe > 0
    )
    if improved:
        decision["verdict"] = "neutralization_improved"
        decision["probe_pass"] = True
        decision["next_step"] = "read_platform_checks"
        return decision
    decision["next_step"] = "neutralization_line_closed"
    return decision


def gap_wave_expressions() -> Dict[str, str]:
    return {spec["role"]: spec["expression"] for spec in GAP_WAVE if spec["role"] != "reversal_statistical_neutralization"}


def judge_gap_row(record: Dict[str, Any], expression: str) -> Dict[str, Any]:
    """Judge the horizon row or the single 0.10 blend. Submit stays off."""

    if expression not in set(gap_wave_expressions().values()):
        decision = _decision("wrong_expression", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    decision = _judge_ranked_level(record, expression)
    verdict = str(decision.get("verdict") or "")
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if decision.get("consultant_screen_pass"):
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if verdict == "score_candidate":
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "local_candidate_not_consultant"
    elif verdict == "inverse_candidate_needs_confirmation":
        decision["next_step"] = "stop_for_confirmation"
    elif verdict in ("new_thesis_rejected", "score_fragile_stop"):
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "gap_row_closed"
    else:
        decision["next_step"] = "simulation_incomplete"
    return decision


STATISTICAL_REVERSAL = {
    "alpha_id": "Vkaz6EJb",
    "expression": "rank(-ts_mean(returns, 5))",
    "neutralization": "STATISTICAL",
    "decay": 0,
    "sharpe": 1.92,
    "fitness": 0.67,
    "returns": 0.0797,
    "turnover": 0.6496,
    "drawdown": 0.0552,
    "low_sharpe_result": "PASS",
    "low_fitness": 0.67,
    "low_2y_sharpe": 1.46,
    "cluster_sharpe": 1.43,
}
STATISTICAL_DECAY_GATE = {"min_fitness_delta": 0.05, "sharpe_gt": 1.58}


def build_statistical_decay(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """One decay change on the statistical five-day reversal. Submit stays off."""

    created_at = _generated_at(seed)
    expression = STATISTICAL_REVERSAL["expression"]
    row = _row(
        queue_id="hypothesis_batch_014_0001",
        expression=expression,
        created_at=created_at,
        settings=_settings(neutralization="STATISTICAL", decay=4),
        role="statistical_reversal_decay_4",
        reason="Decay 4 is the one turnover test. It must keep Sharpe above 1.58 and raise Fitness.",
    )
    policy = _policy("usa_d1_statistical_reversal_decay_v1")
    policy["max_batch_size"] = 1
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_014",
        "hypothesis_id": "usa_d1_statistical_reversal_decay_v1",
        "created_at": created_at,
        "seed": seed,
        "parent": dict(STATISTICAL_REVERSAL),
        "gate": dict(STATISTICAL_DECAY_GATE),
        "held_rule": "Decay 8, 2, 5, 6, and 10 are not queued. No neutralization change and no submission follow this row.",
        "settings": _settings(neutralization="STATISTICAL", decay=4),
        "auto_submit_allowed": False,
        "probes": [
            {
                "role": "statistical_reversal_decay_4",
                "expression": expression,
                "neutralization": "STATISTICAL",
                "decay": 4,
                "hypothesis": "Decay 4 lowers the 65% turnover enough to raise Fitness without giving back the Sharpe pass.",
            }
        ],
    }
    return {"card": card, "wave1": [row], "policy": policy}


def judge_statistical_decay(record: Dict[str, Any]) -> Dict[str, Any]:
    """Decay 4 must keep the Sharpe pass and raise Fitness. Submit stays off."""

    expression = STATISTICAL_REVERSAL["expression"]
    if not isinstance(record, dict) or str(record.get("simulation_status") or "") != "simulation_succeeded":
        decision = _decision("not_simulated" if not isinstance(record, dict) else "simulation_incomplete", {}, False, False)
        decision["followup_allowed"] = False
        decision["escalate_decay_8"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    if str(record.get("expression") or "") != expression:
        decision = _decision("wrong_expression", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    neutralization = _settings_value(record, "neutralization")
    if neutralization is not None and str(neutralization).upper() != "STATISTICAL":
        decision = _decision("wrong_neutralization", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    if _int_or_none(_settings_value(record, "decay")) not in (None, 4):
        decision = _decision("wrong_decay", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    sharpe = _float_or_none(record.get("sharpe"))
    fitness = _float_or_none(record.get("fitness"))
    returns = _float_or_none(record.get("returns"))
    turnover = _float_or_none(record.get("turnover"))
    if sharpe is None or fitness is None or returns is None or turnover is None:
        decision = _decision("metrics_unreadable", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    deltas = {
        "sharpe_delta": sharpe - STATISTICAL_REVERSAL["sharpe"],
        "fitness_delta": fitness - STATISTICAL_REVERSAL["fitness"],
        "turnover_drop": STATISTICAL_REVERSAL["turnover"] - turnover,
        "probe_sharpe": sharpe,
        "probe_fitness": fitness,
        "probe_returns": returns,
        "probe_turnover": turnover,
    }
    consultant = _consultant(record)
    decision = _decision("decay_underpowered", deltas, False, consultant, escalate_decay_8=False)
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if consultant and sharpe > STATISTICAL_DECAY_GATE["sharpe_gt"]:
        decision["verdict"] = "decay_consultant_screen"
        decision["probe_pass"] = True
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if sharpe <= STATISTICAL_DECAY_GATE["sharpe_gt"]:
        decision["verdict"] = "decay_lost_sharpe_pass"
        decision["next_step"] = "decay_line_closed"
        return decision
    if deltas["fitness_delta"] + COMPARISON_EPSILON < STATISTICAL_DECAY_GATE["min_fitness_delta"]:
        decision["verdict"] = "decay_underpowered"
        decision["next_step"] = "decay_line_closed"
        return decision
    decision["verdict"] = "decay_improved"
    decision["probe_pass"] = True
    decision["next_step"] = "read_platform_checks"
    return decision


VALUE_WAVE = (
    {
        "queue_id": "hypothesis_batch_015_0001",
        "role": "fcf_ev_yield_change",
        "expression": "ts_zscore(oth685_81v, 60)",
        "hypothesis": "A stock's own 60-day deviation in free-cash-flow yield to enterprise value predicts return. This is not the earnings-yield field.",
    },
    {
        "queue_id": "hypothesis_batch_015_0002",
        "role": "pe_versus_own_history",
        "expression": "rank(-diff_current_vs_hist_pe_ratio)",
        "hypothesis": "A stock priced below its own historical P/E is cheap. Positive values of the raw difference mean expensive, so the sign is negative.",
    },
)


def build_value_wave(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """Two untouched value mechanisms. Submit stays off."""

    created_at = _generated_at(seed)
    rows = [
        _row(
            queue_id=spec["queue_id"],
            expression=spec["expression"],
            created_at=created_at,
            settings=_settings(),
            role=spec["role"],
            reason=spec["hypothesis"],
        )
        for spec in VALUE_WAVE
    ]
    policy = _policy("usa_d1_value_wave_v1")
    policy["max_batch_size"] = len(rows)
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_015",
        "hypothesis_id": "usa_d1_value_wave_v1",
        "created_at": created_at,
        "seed": seed,
        "held_rule": "No second cash-flow ratio, no percentile sibling, no decay, and no submission follow either row.",
        "settings": _settings(),
        "auto_submit_allowed": False,
        "probes": [
            {"role": spec["role"], "expression": spec["expression"], "hypothesis": spec["hypothesis"]}
            for spec in VALUE_WAVE
        ],
    }
    return {"card": card, "wave1": rows, "policy": policy}


def value_wave_expressions() -> Dict[str, str]:
    return {spec["role"]: spec["expression"] for spec in VALUE_WAVE}


def judge_value_row(record: Dict[str, Any], expression: str) -> Dict[str, Any]:
    """Judge one new value row. Submit stays off."""

    if expression not in set(value_wave_expressions().values()):
        decision = _decision("wrong_expression", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    decision = _judge_ranked_level(record, expression)
    verdict = str(decision.get("verdict") or "")
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if decision.get("consultant_screen_pass"):
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if verdict == "score_candidate":
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "local_candidate_not_consultant"
    elif verdict == "inverse_candidate_needs_confirmation":
        decision["next_step"] = "stop_for_confirmation"
    elif verdict in ("new_thesis_rejected", "score_fragile_stop"):
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "value_row_closed"
    else:
        decision["next_step"] = "simulation_incomplete"
    return decision


PE_HISTORY = {
    "alpha_id": "zq8GrKMV",
    "expression": "rank(-diff_current_vs_hist_pe_ratio)",
    "sharpe": 1.49,
    "fitness": 1.19,
    "returns": 0.0798,
    "turnover": 0.0803,
    "drawdown": 0.1005,
    "low_2y_sharpe": 2.03,
    "sub_universe_sharpe": 0.60,
    "cluster_sharpe": 0.92,
    "risk_neutralized_sharpe": 1.81,
}
HUMP_EXPRESSION = "hump(rank(-ts_mean(returns, 5)), 0.01)"
GROSS_MARGIN_EXPRESSION = "rank(gross_profit_margin_ratio)"
PASS_WAVE = (
    {
        "queue_id": "hypothesis_batch_016_0001",
        "role": "pe_statistical_neutralization",
        "expression": PE_HISTORY["expression"],
        "neutralization": "STATISTICAL",
        "hypothesis": "The own-history P/E already passes Fitness and two-year Sharpe. Cluster 0.92 and Sharpe 1.49 are the factor-exposure gap. Statistical neutralization is the one settings change.",
    },
    {
        "queue_id": "hypothesis_batch_016_0002",
        "role": "reversal_hump",
        "expression": HUMP_EXPRESSION,
        "neutralization": "STATISTICAL",
        "hypothesis": "The default hump cuts the 65% turnover of the statistical five-day reversal. Large recent reversal moves still pass through, so Fitness can rise without the two-year damage from decay.",
    },
    {
        "queue_id": "hypothesis_batch_016_0003",
        "role": "gross_margin_level",
        "expression": GROSS_MARGIN_EXPRESSION,
        "neutralization": "INDUSTRY",
        "hypothesis": "High gross margin is a slow quality signal with almost no existing alphas. A real Sharpe can clear the cluster test.",
    },
)


def build_pass_wave(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """Three probes aimed at a webpage-visible consultant pass. Submit stays off."""

    created_at = _generated_at(seed)
    rows = [
        _row(
            queue_id=spec["queue_id"],
            expression=spec["expression"],
            created_at=created_at,
            settings=_settings(neutralization=spec["neutralization"]),
            role=spec["role"],
            reason=spec["hypothesis"],
        )
        for spec in PASS_WAVE
    ]
    policy = _policy("usa_d1_pass_gap_v1")
    policy["max_batch_size"] = len(rows)
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_016",
        "hypothesis_id": "usa_d1_pass_gap_v1",
        "created_at": created_at,
        "seed": seed,
        "pe_parent": dict(PE_HISTORY),
        "reversal_parent": dict(STATISTICAL_REVERSAL),
        "held_rule": "One neutralization, the default hump, and one quality field. No second hump, decay, or submission follows.",
        "auto_submit_allowed": False,
        "probes": [
            {
                "role": spec["role"],
                "expression": spec["expression"],
                "neutralization": spec["neutralization"],
                "hypothesis": spec["hypothesis"],
            }
            for spec in PASS_WAVE
        ],
    }
    return {"card": card, "wave1": rows, "policy": policy}


def judge_pe_statistical(record: Dict[str, Any]) -> Dict[str, Any]:
    """Statistical neutralization must keep Fitness above 1 and raise Sharpe. Submit stays off."""

    expression = PE_HISTORY["expression"]
    decision = _scoped_probe(
        record,
        expression=expression,
        neutralization="STATISTICAL",
        decay=0,
    )
    if decision is not None:
        return decision
    sharpe = float(record["sharpe"])
    fitness = float(record["fitness"])
    returns = float(record["returns"])
    deltas = {
        "sharpe_delta": sharpe - PE_HISTORY["sharpe"],
        "fitness_delta": fitness - PE_HISTORY["fitness"],
        "probe_sharpe": sharpe,
        "probe_fitness": fitness,
        "probe_returns": returns,
    }
    consultant = _consultant(record)
    decision = _decision("pe_no_improvement", deltas, False, consultant)
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if consultant and sharpe > CONSULTANT_SCREEN["sharpe_gt"] and fitness > CONSULTANT_SCREEN["fitness_gt"]:
        decision["verdict"] = "pe_consultant_screen"
        decision["probe_pass"] = True
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if fitness <= CONSULTANT_SCREEN["fitness_gt"]:
        decision["verdict"] = "pe_lost_fitness_pass"
        decision["next_step"] = "pe_statistical_closed"
        return decision
    if deltas["sharpe_delta"] < DECAY_HARM["max_sharpe_delta_before_stop"] - COMPARISON_EPSILON:
        decision["verdict"] = "pe_harmful_stop"
        decision["next_step"] = "pe_statistical_closed"
        return decision
    if deltas["sharpe_delta"] + COMPARISON_EPSILON >= NEUTRALIZATION_HELPFUL["min_sharpe_delta"] and fitness > 1.0:
        decision["verdict"] = "pe_improved"
        decision["probe_pass"] = True
        decision["next_step"] = "read_platform_checks"
        return decision
    decision["next_step"] = "pe_statistical_closed"
    return decision


def judge_reversal_hump(record: Dict[str, Any]) -> Dict[str, Any]:
    """The default hump must keep the Sharpe pass and raise Fitness. Submit stays off."""

    decision = _scoped_probe(
        record,
        expression=HUMP_EXPRESSION,
        neutralization="STATISTICAL",
        decay=0,
    )
    if decision is not None:
        return decision
    sharpe = float(record["sharpe"])
    fitness = float(record["fitness"])
    turnover = float(record["turnover"])
    deltas = {
        "sharpe_delta": sharpe - STATISTICAL_REVERSAL["sharpe"],
        "fitness_delta": fitness - STATISTICAL_REVERSAL["fitness"],
        "turnover_drop": STATISTICAL_REVERSAL["turnover"] - turnover,
        "probe_sharpe": sharpe,
        "probe_fitness": fitness,
        "probe_turnover": turnover,
    }
    consultant = _consultant(record)
    decision = _decision("hump_underpowered", deltas, False, consultant)
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if consultant and sharpe > STATISTICAL_DECAY_GATE["sharpe_gt"]:
        decision["verdict"] = "hump_consultant_screen"
        decision["probe_pass"] = True
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if sharpe <= STATISTICAL_DECAY_GATE["sharpe_gt"]:
        decision["verdict"] = "hump_lost_sharpe_pass"
        decision["next_step"] = "hump_line_closed"
        return decision
    if deltas["fitness_delta"] + COMPARISON_EPSILON < STATISTICAL_DECAY_GATE["min_fitness_delta"]:
        decision["verdict"] = "hump_underpowered"
        decision["next_step"] = "hump_line_closed"
        return decision
    decision["verdict"] = "hump_improved"
    decision["probe_pass"] = True
    decision["next_step"] = "read_platform_checks"
    return decision


def judge_gross_margin(record: Dict[str, Any]) -> Dict[str, Any]:
    """Judge the single gross-margin rank. Submit stays off."""

    decision = _judge_ranked_level(record, GROSS_MARGIN_EXPRESSION)
    verdict = str(decision.get("verdict") or "")
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if decision.get("consultant_screen_pass"):
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if verdict == "score_candidate":
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "local_candidate_not_consultant"
    elif verdict == "inverse_candidate_needs_confirmation":
        decision["next_step"] = "stop_for_confirmation"
    elif verdict in ("new_thesis_rejected", "score_fragile_stop", "wrong_expression"):
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "gross_margin_closed" if verdict != "wrong_expression" else "simulation_incomplete"
    else:
        decision["next_step"] = "simulation_incomplete"
    return decision


def _scoped_probe(
    record: Dict[str, Any],
    *,
    expression: str,
    neutralization: str,
    decay: int,
) -> Optional[Dict[str, Any]]:
    """Return an early decision when the row is incomplete or off-template."""

    if not isinstance(record, dict) or str(record.get("simulation_status") or "") != "simulation_succeeded":
        decision = _decision("not_simulated" if not isinstance(record, dict) else "simulation_incomplete", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    if str(record.get("expression") or "") != expression:
        decision = _decision("wrong_expression", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    seen_neutralization = _settings_value(record, "neutralization")
    if seen_neutralization is not None and str(seen_neutralization).upper() != neutralization:
        decision = _decision("wrong_neutralization", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    if _int_or_none(_settings_value(record, "decay")) not in (None, decay):
        decision = _decision("wrong_decay", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    if any(_float_or_none(record.get(name)) is None for name in ("sharpe", "fitness", "returns", "turnover")):
        decision = _decision("metrics_unreadable", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    return None


UNARY_HUMP_EXPRESSION = "hump(rank(-ts_mean(returns, 5)))"
PRICE_GAP_WAVE = (
    {
        "queue_id": "hypothesis_batch_017_0001",
        "role": "reversal_hump_unary",
        "expression": UNARY_HUMP_EXPRESSION,
        "neutralization": "STATISTICAL",
        "hypothesis": "The platform hump operator takes one input. That default hump cuts turnover on the statistical five-day reversal while large recent moves still pass through.",
    },
    {
        "queue_id": "hypothesis_batch_017_0002",
        "role": "ma50_reversal",
        "expression": "rank(-pct_diff_50day_moving_average_short_term)",
        "neutralization": "STATISTICAL",
        "hypothesis": "A stock above its own 50-day average reverses. Statistical neutralization is the setting that made five-day return reversal pass LOW_SHARPE, and the moving-average gap turns over less.",
    },
    {
        "queue_id": "hypothesis_batch_017_0003",
        "role": "near_52w_high",
        "expression": "rank(pct_change_from_52week_high_short_term)",
        "neutralization": "INDUSTRY",
        "hypothesis": "Stocks closer to their own 52-week high continue. The field is already a percentage gap, so the rank has no extra lookback.",
    },
)


def build_price_gap_wave(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """One corrected hump and two price-gap probes. Submit stays off."""

    created_at = _generated_at(seed)
    rows = [
        _row(
            queue_id=spec["queue_id"],
            expression=spec["expression"],
            created_at=created_at,
            settings=_settings(neutralization=spec["neutralization"]),
            role=spec["role"],
            reason=spec["hypothesis"],
        )
        for spec in PRICE_GAP_WAVE
    ]
    policy = _policy("usa_d1_price_gap_v1")
    policy["max_batch_size"] = len(rows)
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_017",
        "hypothesis_id": "usa_d1_price_gap_v1",
        "created_at": created_at,
        "seed": seed,
        "held_rule": "The two-input hump is closed. No second hump value, decay, or submission follows.",
        "auto_submit_allowed": False,
        "probes": [
            {
                "role": spec["role"],
                "expression": spec["expression"],
                "neutralization": spec["neutralization"],
                "hypothesis": spec["hypothesis"],
            }
            for spec in PRICE_GAP_WAVE
        ],
    }
    return {"card": card, "wave1": rows, "policy": policy}


def judge_reversal_hump_unary(record: Dict[str, Any]) -> Dict[str, Any]:
    """The one-input hump must keep the Sharpe pass and raise Fitness. Submit stays off."""

    decision = _scoped_probe(
        record,
        expression=UNARY_HUMP_EXPRESSION,
        neutralization="STATISTICAL",
        decay=0,
    )
    if decision is not None:
        return decision
    sharpe = float(record["sharpe"])
    fitness = float(record["fitness"])
    turnover = float(record["turnover"])
    deltas = {
        "sharpe_delta": sharpe - STATISTICAL_REVERSAL["sharpe"],
        "fitness_delta": fitness - STATISTICAL_REVERSAL["fitness"],
        "turnover_drop": STATISTICAL_REVERSAL["turnover"] - turnover,
        "probe_sharpe": sharpe,
        "probe_fitness": fitness,
        "probe_turnover": turnover,
    }
    consultant = _consultant(record)
    decision = _decision("hump_underpowered", deltas, False, consultant)
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if consultant and sharpe > STATISTICAL_DECAY_GATE["sharpe_gt"]:
        decision["verdict"] = "hump_consultant_screen"
        decision["probe_pass"] = True
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if sharpe <= STATISTICAL_DECAY_GATE["sharpe_gt"]:
        decision["verdict"] = "hump_lost_sharpe_pass"
        decision["next_step"] = "hump_line_closed"
        return decision
    if deltas["fitness_delta"] + COMPARISON_EPSILON < STATISTICAL_DECAY_GATE["min_fitness_delta"]:
        decision["verdict"] = "hump_underpowered"
        decision["next_step"] = "hump_line_closed"
        return decision
    decision["verdict"] = "hump_improved"
    decision["probe_pass"] = True
    decision["next_step"] = "read_platform_checks"
    return decision


def price_gap_expressions() -> Dict[str, str]:
    return {
        spec["role"]: spec["expression"]
        for spec in PRICE_GAP_WAVE
        if spec["role"] != "reversal_hump_unary"
    }


def judge_price_gap_row(record: Dict[str, Any], expression: str) -> Dict[str, Any]:
    """Judge one price-gap row. Submit stays off."""

    if expression not in set(price_gap_expressions().values()):
        decision = _decision("wrong_expression", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    decision = _judge_ranked_level(record, expression)
    verdict = str(decision.get("verdict") or "")
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if decision.get("consultant_screen_pass"):
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if verdict == "score_candidate":
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "local_candidate_not_consultant"
    elif verdict == "inverse_candidate_needs_confirmation":
        decision["next_step"] = "stop_for_confirmation"
    elif verdict in ("new_thesis_rejected", "score_fragile_stop"):
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "price_gap_closed"
    else:
        decision["next_step"] = "simulation_incomplete"
    return decision


REVERSAL_BLEND_EXPRESSION = "rank(-ts_mean(returns, 5)) + 0.10 * rank(-diff_current_vs_hist_pe_ratio)"
TS_RANK_REVERSAL_EXPRESSION = "rank(-ts_rank(returns, 5))"
SHAREHOLDER_YIELD_EXPRESSION = "rank(total_yield_with_buybacks)"
CARRIER_WAVE = (
    {
        "queue_id": "hypothesis_batch_018_0001",
        "role": "reversal_pe_blend",
        "expression": REVERSAL_BLEND_EXPRESSION,
        "neutralization": "STATISTICAL",
        "hypothesis": "The statistical reversal carries Sharpe and cluster. A 0.10 own-history P/E rank adds the 2022-2023 leg without a second weight.",
    },
    {
        "queue_id": "hypothesis_batch_018_0002",
        "role": "five_day_ts_rank_reversal",
        "expression": TS_RANK_REVERSAL_EXPRESSION,
        "neutralization": "STATISTICAL",
        "hypothesis": "Replacing the five-day mean with a five-day rank keeps the reversal and reduces outlier-driven turnover.",
    },
    {
        "queue_id": "hypothesis_batch_018_0003",
        "role": "shareholder_yield_level",
        "expression": SHAREHOLDER_YIELD_EXPRESSION,
        "neutralization": "INDUSTRY",
        "hypothesis": "Dividend yield plus net buyback yield is a slow shareholder-yield level with almost no existing alphas.",
    },
)


def build_carrier_wave(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """One 0.10 blend, one operator swap, and one yield level. Submit stays off."""

    created_at = _generated_at(seed)
    rows = [
        _row(
            queue_id=spec["queue_id"],
            expression=spec["expression"],
            created_at=created_at,
            settings=_settings(neutralization=spec["neutralization"]),
            role=spec["role"],
            reason=spec["hypothesis"],
        )
        for spec in CARRIER_WAVE
    ]
    policy = _policy("usa_d1_carrier_v1")
    policy["max_batch_size"] = len(rows)
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_018",
        "hypothesis_id": "usa_d1_carrier_v1",
        "created_at": created_at,
        "seed": seed,
        "held_rule": "The weight stays 0.10. No decay, second operator swap, or submission follows.",
        "auto_submit_allowed": False,
        "probes": [
            {
                "role": spec["role"],
                "expression": spec["expression"],
                "neutralization": spec["neutralization"],
                "hypothesis": spec["hypothesis"],
            }
            for spec in CARRIER_WAVE
        ],
    }
    return {"card": card, "wave1": rows, "policy": policy}


def judge_reversal_blend(record: Dict[str, Any]) -> Dict[str, Any]:
    """The 0.10 blend must keep the Sharpe pass and raise Fitness. Submit stays off."""

    return _judge_against_reversal(record, REVERSAL_BLEND_EXPRESSION, "blend")


def judge_ts_rank_reversal(record: Dict[str, Any]) -> Dict[str, Any]:
    """The ts_rank swap must keep the Sharpe pass and raise Fitness. Submit stays off."""

    return _judge_against_reversal(record, TS_RANK_REVERSAL_EXPRESSION, "ts_rank")


def judge_shareholder_yield(record: Dict[str, Any]) -> Dict[str, Any]:
    """Judge the shareholder-yield rank. Submit stays off."""

    decision = _judge_ranked_level(record, SHAREHOLDER_YIELD_EXPRESSION)
    verdict = str(decision.get("verdict") or "")
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if decision.get("consultant_screen_pass"):
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if verdict == "score_candidate":
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "local_candidate_not_consultant"
    elif verdict == "inverse_candidate_needs_confirmation":
        decision["next_step"] = "stop_for_confirmation"
    elif verdict in ("new_thesis_rejected", "score_fragile_stop", "wrong_expression"):
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "shareholder_yield_closed" if verdict != "wrong_expression" else "simulation_incomplete"
    else:
        decision["next_step"] = "simulation_incomplete"
    return decision


def _judge_against_reversal(
    record: Dict[str, Any],
    expression: str,
    label: str,
    neutralization: str = "STATISTICAL",
) -> Dict[str, Any]:
    decision = _scoped_probe(record, expression=expression, neutralization=neutralization, decay=0)
    if decision is not None:
        return decision
    sharpe = float(record["sharpe"])
    fitness = float(record["fitness"])
    turnover = float(record["turnover"])
    deltas = {
        "sharpe_delta": sharpe - STATISTICAL_REVERSAL["sharpe"],
        "fitness_delta": fitness - STATISTICAL_REVERSAL["fitness"],
        "turnover_drop": STATISTICAL_REVERSAL["turnover"] - turnover,
        "probe_sharpe": sharpe,
        "probe_fitness": fitness,
        "probe_turnover": turnover,
    }
    consultant = _consultant(record)
    decision = _decision(f"{label}_underpowered", deltas, False, consultant)
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if consultant and sharpe > STATISTICAL_DECAY_GATE["sharpe_gt"]:
        decision["verdict"] = f"{label}_consultant_screen"
        decision["probe_pass"] = True
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if sharpe <= STATISTICAL_DECAY_GATE["sharpe_gt"]:
        decision["verdict"] = f"{label}_lost_sharpe_pass"
        decision["next_step"] = f"{label}_line_closed"
        return decision
    if deltas["fitness_delta"] + COMPARISON_EPSILON < STATISTICAL_DECAY_GATE["min_fitness_delta"]:
        decision["verdict"] = f"{label}_underpowered"
        decision["next_step"] = f"{label}_line_closed"
        return decision
    decision["verdict"] = f"{label}_improved"
    decision["probe_pass"] = True
    decision["next_step"] = "read_platform_checks"
    return decision


PE_CARRIER_EXPRESSION = "rank(-diff_current_vs_hist_pe_ratio) + 0.10 * rank(-ts_mean(returns, 5))"
ACCRUALS_EXPRESSION = "rank(-accruals_percentage_earnings)"
CLOSE_WAVE = (
    {
        "queue_id": "hypothesis_batch_019_0001",
        "role": "pe_carrier_blend",
        "expression": PE_CARRIER_EXPRESSION,
        "neutralization": "INDUSTRY",
        "hypothesis": "Own-history P/E already passes Fitness and two-year Sharpe. A 0.10 five-day reversal is the one overlay aimed at the 1.49 Sharpe.",
    },
    {
        "queue_id": "hypothesis_batch_019_0002",
        "role": "fast_factors_reversal",
        "expression": STATISTICAL_REVERSAL["expression"],
        "neutralization": "FAST_FACTORS",
        "hypothesis": "FAST_FACTORS is the neutralization not yet run on the five-day reversal. It is the one settings change aimed at the remaining cluster gap.",
    },
    {
        "queue_id": "hypothesis_batch_019_0003",
        "role": "accruals_level",
        "expression": ACCRUALS_EXPRESSION,
        "neutralization": "INDUSTRY",
        "hypothesis": "Earnings with a high accruals share are lower quality. The rank is the level, with no lookback.",
    },
)


def build_gap_close_wave(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """One P/E-carrier blend, one FAST_FACTORS reversal, and one accruals rank. Submit stays off."""

    created_at = _generated_at(seed)
    rows = [
        _row(
            queue_id=spec["queue_id"],
            expression=spec["expression"],
            created_at=created_at,
            settings=_settings(neutralization=spec["neutralization"]),
            role=spec["role"],
            reason=spec["hypothesis"],
        )
        for spec in CLOSE_WAVE
    ]
    policy = _policy("usa_d1_gap_close_v1")
    policy["max_batch_size"] = len(rows)
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_019",
        "hypothesis_id": "usa_d1_gap_close_v1",
        "created_at": created_at,
        "seed": seed,
        "held_rule": "The blend weight stays 0.10. No second neutralization, decay, or submission follows.",
        "auto_submit_allowed": False,
        "probes": [
            {
                "role": spec["role"],
                "expression": spec["expression"],
                "neutralization": spec["neutralization"],
                "hypothesis": spec["hypothesis"],
            }
            for spec in CLOSE_WAVE
        ],
    }
    return {"card": card, "wave1": rows, "policy": policy}


def judge_pe_carrier(record: Dict[str, Any]) -> Dict[str, Any]:
    """The P/E carrier must keep Fitness above 1 and clear Sharpe 1.58. Submit stays off."""

    decision = _scoped_probe(record, expression=PE_CARRIER_EXPRESSION, neutralization="INDUSTRY", decay=0)
    if decision is not None:
        return decision
    sharpe = float(record["sharpe"])
    fitness = float(record["fitness"])
    deltas = {
        "sharpe_delta": sharpe - PE_HISTORY["sharpe"],
        "fitness_delta": fitness - PE_HISTORY["fitness"],
        "probe_sharpe": sharpe,
        "probe_fitness": fitness,
    }
    consultant = _consultant(record)
    decision = _decision("pe_carrier_closed", deltas, False, consultant)
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if consultant and sharpe > CONSULTANT_SCREEN["sharpe_gt"] and fitness > CONSULTANT_SCREEN["fitness_gt"]:
        decision["verdict"] = "pe_carrier_consultant_screen"
        decision["probe_pass"] = True
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if fitness <= CONSULTANT_SCREEN["fitness_gt"]:
        decision["verdict"] = "pe_carrier_lost_fitness"
        decision["next_step"] = "pe_carrier_closed"
        return decision
    if sharpe <= CONSULTANT_SCREEN["sharpe_gt"] or not _turnover_legal(record):
        decision["verdict"] = "pe_carrier_missed_sharpe"
        decision["next_step"] = "pe_carrier_closed"
        return decision
    decision["next_step"] = "pe_carrier_closed"
    return decision


def judge_fast_factors_reversal(record: Dict[str, Any]) -> Dict[str, Any]:
    """FAST_FACTORS must keep the Sharpe pass and raise Fitness. Submit stays off."""

    return _judge_against_reversal(
        record,
        STATISTICAL_REVERSAL["expression"],
        "fast_factors",
        neutralization="FAST_FACTORS",
    )


def judge_accruals(record: Dict[str, Any]) -> Dict[str, Any]:
    """Judge the accruals rank. Submit stays off."""

    decision = _judge_ranked_level(record, ACCRUALS_EXPRESSION)
    verdict = str(decision.get("verdict") or "")
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if decision.get("consultant_screen_pass"):
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if verdict == "score_candidate":
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "local_candidate_not_consultant"
    elif verdict == "inverse_candidate_needs_confirmation":
        decision["next_step"] = "stop_for_confirmation"
    elif verdict in ("new_thesis_rejected", "score_fragile_stop", "wrong_expression"):
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "accruals_closed" if verdict != "wrong_expression" else "simulation_incomplete"
    else:
        decision["next_step"] = "simulation_incomplete"
    return decision


PE_CHANGE_EXPRESSION = "rank(-ts_zscore(diff_current_vs_hist_pe_ratio, 60))"
GOODWILL_EXPRESSION = "rank(-oth466_a_bi)"
PE_GOODWILL_EXPRESSION = "rank(-diff_current_vs_hist_pe_ratio) + 0.10 * rank(-oth466_a_bi)"
CLUSTER_BREAK_WAVE = (
    {
        "queue_id": "hypothesis_batch_020_0001",
        "role": "pe_rerate",
        "expression": PE_CHANGE_EXPRESSION,
        "neutralization": "INDUSTRY",
        "hypothesis": "A 60-day re-rating of own-history P/E is a change, not the level that still fails the cluster test.",
    },
    {
        "queue_id": "hypothesis_batch_020_0002",
        "role": "goodwill_impairment",
        "expression": GOODWILL_EXPRESSION,
        "neutralization": "INDUSTRY",
        "hypothesis": "A larger goodwill or intangibles impairment is lower quality. The field has coverage 1 and few alphas.",
    },
    {
        "queue_id": "hypothesis_batch_020_0003",
        "role": "pe_goodwill_blend",
        "expression": PE_GOODWILL_EXPRESSION,
        "neutralization": "INDUSTRY",
        "hypothesis": "Own-history P/E already passes every hard check except cluster. A 0.10 impairment rank is the diversifier.",
    },
)


def build_cluster_break_wave(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """One P/E change, one impairment rank, and one 0.10 blend. Submit stays off."""

    created_at = _generated_at(seed)
    rows = [
        _row(
            queue_id=spec["queue_id"],
            expression=spec["expression"],
            created_at=created_at,
            settings=_settings(neutralization=spec["neutralization"]),
            role=spec["role"],
            reason=spec["hypothesis"],
        )
        for spec in CLUSTER_BREAK_WAVE
    ]
    policy = _policy("usa_d1_cluster_break_v1")
    policy["max_batch_size"] = len(rows)
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_020",
        "hypothesis_id": "usa_d1_cluster_break_v1",
        "created_at": created_at,
        "seed": seed,
        "held_rule": "One 60-day window and one 0.10 weight. No second window, decay, or submission follows.",
        "auto_submit_allowed": False,
        "probes": [
            {
                "role": spec["role"],
                "expression": spec["expression"],
                "neutralization": spec["neutralization"],
                "hypothesis": spec["hypothesis"],
            }
            for spec in CLUSTER_BREAK_WAVE
        ],
    }
    return {"card": card, "wave1": rows, "policy": policy}


def _judge_pe_screen(
    record: Dict[str, Any],
    expression: str,
    label: str,
    neutralization: str = "INDUSTRY",
) -> Dict[str, Any]:
    decision = _scoped_probe(record, expression=expression, neutralization=neutralization, decay=0)
    if decision is not None:
        return decision
    sharpe = float(record["sharpe"])
    fitness = float(record["fitness"])
    deltas = {
        "sharpe_delta": sharpe - PE_HISTORY["sharpe"],
        "fitness_delta": fitness - PE_HISTORY["fitness"],
        "probe_sharpe": sharpe,
        "probe_fitness": fitness,
    }
    consultant = _consultant(record)
    decision = _decision(f"{label}_closed", deltas, False, consultant)
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if consultant and sharpe > CONSULTANT_SCREEN["sharpe_gt"] and fitness > CONSULTANT_SCREEN["fitness_gt"]:
        decision["verdict"] = f"{label}_consultant_screen"
        decision["probe_pass"] = True
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    decision["verdict"] = f"{label}_closed"
    decision["next_step"] = f"{label}_closed"
    return decision


def judge_pe_rerate(record: Dict[str, Any]) -> Dict[str, Any]:
    """The 60-day P/E change must clear Sharpe and Fitness. Submit stays off."""

    return _judge_pe_screen(record, PE_CHANGE_EXPRESSION, "pe_rerate")


def judge_pe_goodwill(record: Dict[str, Any]) -> Dict[str, Any]:
    """The impairment overlay must keep the P/E screen. Submit stays off."""

    return _judge_pe_screen(record, PE_GOODWILL_EXPRESSION, "pe_goodwill")


def judge_goodwill(record: Dict[str, Any]) -> Dict[str, Any]:
    """Judge the impairment rank. Submit stays off."""

    decision = _judge_ranked_level(record, GOODWILL_EXPRESSION)
    verdict = str(decision.get("verdict") or "")
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if decision.get("consultant_screen_pass"):
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if verdict == "score_candidate":
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "local_candidate_not_consultant"
    elif verdict == "inverse_candidate_needs_confirmation":
        decision["next_step"] = "stop_for_confirmation"
    elif verdict in ("new_thesis_rejected", "score_fragile_stop", "wrong_expression"):
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "goodwill_closed" if verdict != "wrong_expression" else "simulation_incomplete"
    else:
        decision["next_step"] = "simulation_incomplete"
    return decision


ASSET_TURNOVER_EXPRESSION = "rank(mdl31_ass_tvr_last_qtr)"
NEUTRAL_CLUSTER_WAVE = (
    {
        "queue_id": "hypothesis_batch_021_0001",
        "role": "pe_blend_statistical",
        "expression": PE_CARRIER_EXPRESSION,
        "neutralization": "STATISTICAL",
        "hypothesis": "The industry P/E blend passes every hard check except cluster 1.05. Statistical neutralization is the one setting that has raised cluster on a related book.",
    },
    {
        "queue_id": "hypothesis_batch_021_0002",
        "role": "asset_turnover_level",
        "expression": ASSET_TURNOVER_EXPRESSION,
        "neutralization": "INDUSTRY",
        "hypothesis": "Last-quarter revenue over assets is an efficiency level with few existing alphas.",
    },
)


def build_cluster_neutral_wave(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """One statistical neutralization and one efficiency rank. Submit stays off."""

    created_at = _generated_at(seed)
    rows = [
        _row(
            queue_id=spec["queue_id"],
            expression=spec["expression"],
            created_at=created_at,
            settings=_settings(neutralization=spec["neutralization"]),
            role=spec["role"],
            reason=spec["hypothesis"],
        )
        for spec in NEUTRAL_CLUSTER_WAVE
    ]
    policy = _policy("usa_d1_cluster_neutral_v1")
    policy["max_batch_size"] = len(rows)
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_021",
        "hypothesis_id": "usa_d1_cluster_neutral_v1",
        "created_at": created_at,
        "seed": seed,
        "held_rule": "One neutralization on the passing blend. No decay, second weight, or submission follows.",
        "auto_submit_allowed": False,
        "probes": [
            {
                "role": spec["role"],
                "expression": spec["expression"],
                "neutralization": spec["neutralization"],
                "hypothesis": spec["hypothesis"],
            }
            for spec in NEUTRAL_CLUSTER_WAVE
        ],
    }
    return {"card": card, "wave1": rows, "policy": policy}


def judge_pe_blend_statistical(record: Dict[str, Any]) -> Dict[str, Any]:
    """Statistical neutralization must keep Sharpe and Fitness. Submit stays off."""

    return _judge_pe_screen(record, PE_CARRIER_EXPRESSION, "pe_blend_statistical", neutralization="STATISTICAL")


def judge_asset_turnover(record: Dict[str, Any]) -> Dict[str, Any]:
    """Judge the asset-turnover rank. Submit stays off."""

    decision = _judge_ranked_level(record, ASSET_TURNOVER_EXPRESSION)
    verdict = str(decision.get("verdict") or "")
    decision["followup_allowed"] = False
    decision["submit_allowed"] = False
    if decision.get("consultant_screen_pass"):
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_platform_checks"
        return decision
    if verdict == "score_candidate":
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "local_candidate_not_consultant"
    elif verdict == "inverse_candidate_needs_confirmation":
        decision["next_step"] = "stop_for_confirmation"
    elif verdict in ("new_thesis_rejected", "score_fragile_stop", "wrong_expression"):
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "asset_turnover_closed" if verdict != "wrong_expression" else "simulation_incomplete"
    else:
        decision["next_step"] = "simulation_incomplete"
    return decision


def build_subindustry_blend(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """One SUBINDUSTRY change on the blend that fails only the cluster test. Submit stays off."""

    created_at = _generated_at(seed)
    row = _row(
        queue_id="hypothesis_batch_022_0001",
        expression=PE_CARRIER_EXPRESSION,
        created_at=created_at,
        settings=_settings(neutralization="SUBINDUSTRY"),
        role="pe_blend_subindustry",
        reason="SUBINDUSTRY is the last confirmed neutralization. It must keep Sharpe and Fitness while the page is read for cluster.",
    )
    policy = _policy("usa_d1_subindustry_blend_v1")
    policy["max_batch_size"] = 1
    policy["max_concurrent_simulations"] = 1
    policy["cooldown_seconds_between_runs"] = 5
    card = {
        "batch_id": "hypothesis_batch_022",
        "hypothesis_id": "usa_d1_subindustry_blend_v1",
        "created_at": created_at,
        "seed": seed,
        "held_rule": "This is the last neutralization of the blend. No MARKET, SECTOR, decay, or second weight follows.",
        "auto_submit_allowed": False,
        "probes": [
            {
                "role": "pe_blend_subindustry",
                "expression": PE_CARRIER_EXPRESSION,
                "neutralization": "SUBINDUSTRY",
                "hypothesis": "Finer grouping may lift cluster 1.05 without the subuniverse damage from statistical neutralization.",
            }
        ],
    }
    return {"card": card, "wave1": [row], "policy": policy}


def judge_pe_blend_subindustry(record: Dict[str, Any]) -> Dict[str, Any]:
    """SUBINDUSTRY must keep Sharpe and Fitness. Submit stays off."""

    return _judge_pe_screen(record, PE_CARRIER_EXPRESSION, "pe_blend_subindustry", neutralization="SUBINDUSTRY")


def build_roa_probe(*, seed: Optional[int] = None) -> Dict[str, Any]:
    row = _row(
        queue_id="hypothesis_batch_008_0001",
        expression=ROA_EXPRESSION,
        created_at=_generated_at(seed),
        settings=_settings(),
        role="roa_estimate_rank",
        reason="Cross-sectional current-year analyst ROA estimate. Runs only if earnings yield misses.",
    )
    return {"wave1": [row], "policy": _policy("current_year_roa_estimate_v1")}


def judge_revision_score(record: Dict[str, Any]) -> Dict[str, Any]:
    return _judge_ranked_level(record, REVISION_SCORE_EXPRESSION)


def judge_earnings_yield(record: Dict[str, Any]) -> Dict[str, Any]:
    return _judge_ranked_level(record, EARNINGS_YIELD_EXPRESSION)


def judge_roa_estimate(record: Dict[str, Any]) -> Dict[str, Any]:
    return _judge_ranked_level(record, ROA_EXPRESSION)


def quality_wave_expressions() -> Dict[str, str]:
    return {spec["role"]: f"rank({spec['field']})" for spec in QUALITY_WAVE}


def judge_quality_row(record: Dict[str, Any], expression: str) -> Dict[str, Any]:
    """Judge one pre-registered quality-wave row. Follow-ups stay closed."""

    allowed = set(quality_wave_expressions().values())
    if expression not in allowed:
        decision = _decision("wrong_expression", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    decision = _judge_ranked_level(record, expression)
    verdict = str(decision.get("verdict") or "")
    decision["followup_allowed"] = False
    if verdict == "score_candidate":
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_stage_success"
    elif verdict == "inverse_candidate_needs_confirmation":
        decision["next_step"] = "stop_for_confirmation"
    elif verdict in ("new_thesis_rejected", "score_fragile_stop"):
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "wave_row_closed"
    else:
        decision["next_step"] = "simulation_incomplete"
    return decision


def family_wave_expressions() -> Dict[str, str]:
    return {spec["role"]: spec["expression"] for spec in FAMILY_WAVE}


def judge_family_row(record: Dict[str, Any], expression: str) -> Dict[str, Any]:
    """Judge one family-wave row. Follow-ups stay closed."""

    if expression not in set(family_wave_expressions().values()):
        decision = _decision("wrong_expression", {}, False, False)
        decision["followup_allowed"] = False
        decision["next_step"] = "simulation_incomplete"
        return decision
    decision = _judge_ranked_level(record, expression)
    verdict = str(decision.get("verdict") or "")
    decision["followup_allowed"] = False
    if verdict == "score_candidate":
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_stage_success"
    elif verdict == "inverse_candidate_needs_confirmation":
        decision["next_step"] = "stop_for_confirmation"
    elif verdict in ("new_thesis_rejected", "score_fragile_stop"):
        decision["needs_user_confirmation"] = False
        decision["next_step"] = "wave_row_closed"
    else:
        decision["next_step"] = "simulation_incomplete"
    return decision


def judge_surprise_rank(record: Dict[str, Any]) -> Dict[str, Any]:
    """Judge the ranked surprise level. Every branch keeps follow-ups closed."""

    decision = _judge_ranked_level(record, SURPRISE_RANK_EXPRESSION)
    verdict = str(decision.get("verdict") or "")
    decision["followup_allowed"] = False
    if verdict == "score_candidate":
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "stop_for_stage_success"
    elif verdict == "inverse_candidate_needs_confirmation":
        decision["next_step"] = "stop_for_confirmation"
    elif verdict in ("new_thesis_rejected", "score_fragile_stop"):
        decision["needs_user_confirmation"] = True
        decision["next_step"] = "surprise_level_closed"
    else:
        decision["next_step"] = "simulation_incomplete"
    return decision


def _judge_ranked_level(record: Dict[str, Any], expression: str) -> Dict[str, Any]:
    """Judge one ranked level. A large negative Sharpe stops for confirmation."""

    if not isinstance(record, dict) or str(record.get("simulation_status") or "") != "simulation_succeeded":
        return _decision("not_simulated" if not isinstance(record, dict) else "simulation_incomplete", {}, False, False)
    if str(record.get("expression") or "") != expression:
        return _decision("wrong_expression", {}, False, False)
    sharpe = _float_or_none(record.get("sharpe"))
    if sharpe is not None and sharpe <= -1.0 and _balanced(record) and _turnover_legal(record):
        decision = _decision("inverse_candidate_needs_confirmation", {"probe_sharpe": sharpe}, False, False)
        decision["needs_user_confirmation"] = True
        return decision
    base = judge_new_thesis(record, expression)
    if not base["probe_pass"]:
        base["needs_user_confirmation"] = False
        return base
    drawdown = _float_or_none(record.get("drawdown"))
    returns = _float_or_none(record.get("returns"))
    if drawdown is None or drawdown <= 0 or returns is None:
        return _decision("metrics_unreadable", base["deltas"], False, base["consultant_screen_pass"])
    ratio = returns / drawdown
    base["deltas"] = dict(base["deltas"])
    base["deltas"]["return_drawdown"] = ratio
    if ratio + COMPARISON_EPSILON < RETURN_DRAWDOWN_MIN:
        rejected = _decision("score_fragile_stop", base["deltas"], False, base["consultant_screen_pass"])
        rejected["needs_user_confirmation"] = False
        return rejected
    base["verdict"] = "score_candidate"
    base["needs_user_confirmation"] = bool(base["consultant_screen_pass"])
    return base


def judge_new_thesis(record: Dict[str, Any], expression: str) -> Dict[str, Any]:
    if not isinstance(record, dict) or str(record.get("simulation_status") or "") != "simulation_succeeded":
        return _decision("not_simulated" if not isinstance(record, dict) else "simulation_incomplete", {}, False, False)
    if str(record.get("expression") or "") != expression:
        return _decision("wrong_expression", {}, False, False)
    if _missing_core(record) or _float_or_none(record.get("long_count")) is None or _float_or_none(record.get("short_count")) is None:
        return _decision("metrics_unreadable", _deltas(record) if not _missing_core(record) else {}, False, False)
    sharpe = float(record["sharpe"])
    fitness = float(record["fitness"])
    returns = float(record["returns"])
    turnover = float(record["turnover"])
    long_count = float(record["long_count"])
    short_count = float(record["short_count"])
    side_ratio = min(long_count, short_count) / max(long_count, short_count) if max(long_count, short_count) else 0.0
    passed = (
        sharpe + COMPARISON_EPSILON >= NEW_THESIS_GATE["sharpe_gte"]
        and fitness + COMPARISON_EPSILON >= NEW_THESIS_GATE["fitness_gte"]
        and returns + COMPARISON_EPSILON >= NEW_THESIS_GATE["returns_gte"]
        and NEW_THESIS_GATE["turnover_gt"] < turnover < NEW_THESIS_GATE["turnover_lt"]
        and long_count > 0
        and short_count > 0
        and side_ratio + COMPARISON_EPSILON >= NEW_THESIS_GATE["min_side_ratio"]
    )
    verdict = "new_thesis_candidate" if passed else "new_thesis_rejected"
    return _decision(verdict, {"side_ratio": side_ratio}, passed, _consultant(record))


def render_markdown(bundle: Dict[str, Any]) -> str:
    card = bundle["card"]
    lines = [
        "# Hypothesis Batch 002",
        "",
        f"- hypothesis_id: {card['hypothesis_id']}",
        "- runnable simulations: 1",
        "- auto_submit_allowed: false",
        "",
        "## Probe",
        "",
        f"- expression: `{LEVEL_EXPRESSION}`",
        "- decay: 4",
        "- neutralization: INDUSTRY",
        "",
        "## Gates",
        "",
        "- helpful: fitness delta >= 0.05, Sharpe delta >= -0.05, turnover drop >= 0.05, Sharpe > 0, returns > 0",
        "- harmful: Sharpe delta < -0.05 stops the decay line",
        "- otherwise decay 4 is underpowered and decay 8 may run once under the same helpful gate",
        "- decay 2, 5, 6, and 10 are not part of this protocol",
        "",
        "## Later protocols, not queued",
        "",
        "- SUBINDUSTRY only if the decay line stops. Pass: Sharpe delta >= 0.10 and fitness delta >= 0.",
        f"- `{REVISION_EXPRESSION}` absolute gate: Sharpe >= 0.70, Fitness >= 0.25, returns >= 0.03, turnover strictly between 1% and 70%, long/short ratio >= 0.5.",
        f"- `{SURPRISE_EXPRESSION}` uses that same absolute gate.",
        "- Consultant screen remains record-only: Sharpe > 1.58, Fitness > 1, turnover strictly between 1% and 70%.",
        "",
    ]
    return "\n".join(lines)


def write_bundle(bundle: Dict[str, Any], paths: Dict[str, Path]) -> None:
    _write_json(paths["card"], {"card": bundle["card"], "policy": bundle["policy"]})
    _write_jsonl(paths["queue"], bundle["wave1"])
    _write_json(paths["policy"], bundle["policy"])
    _write_text(paths["summary"], render_markdown(bundle))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Write the decay=4 research probe.")
    parser.add_argument("--card", default=str(DEFAULTS["card"]))
    parser.add_argument("--queue", default=str(DEFAULTS["queue"]))
    parser.add_argument("--policy", default=str(DEFAULTS["policy"]))
    parser.add_argument("--summary", default=str(DEFAULTS["summary"]))
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    bundle = build_decay_probe(seed=args.seed)
    write_bundle(
        bundle,
        {"card": Path(args.card), "queue": Path(args.queue), "policy": Path(args.policy), "summary": Path(args.summary)},
    )
    print("Submit Alpha: disabled")
    print("Runnable simulations: 1")
    return 0


def _helpful_decay(deltas: Dict[str, float]) -> bool:
    return (
        float(deltas["fitness_delta"]) + COMPARISON_EPSILON >= DECAY_HELPFUL["min_fitness_delta"]
        and float(deltas["sharpe_delta"]) + COMPARISON_EPSILON >= DECAY_HELPFUL["min_sharpe_delta"]
        and float(deltas["turnover_drop"]) + COMPARISON_EPSILON >= DECAY_HELPFUL["min_turnover_drop"]
        and float(deltas["probe_sharpe"]) > 0
        and float(deltas["probe_returns"]) > 0
    )


def _deltas(record: Dict[str, Any]) -> Dict[str, Optional[float]]:
    sharpe = _float_or_none(record.get("sharpe"))
    fitness = _float_or_none(record.get("fitness"))
    returns = _float_or_none(record.get("returns"))
    turnover = _float_or_none(record.get("turnover"))
    return {
        "sharpe_delta": None if sharpe is None else sharpe - BASELINE_METRICS["sharpe"],
        "fitness_delta": None if fitness is None else fitness - BASELINE_METRICS["fitness"],
        "returns_delta": None if returns is None else returns - BASELINE_METRICS["returns"],
        "turnover_drop": None if turnover is None else BASELINE_METRICS["turnover"] - turnover,
        "probe_sharpe": sharpe,
        "probe_fitness": fitness,
        "probe_returns": returns,
        "probe_turnover": turnover,
    }


def _decision(
    verdict: str,
    deltas: Dict[str, Optional[float]],
    passed: bool,
    consultant_screen_pass: bool,
    escalate_decay_8: bool = False,
) -> Dict[str, Any]:
    return {
        "verdict": verdict,
        "probe_pass": passed,
        "submit_allowed": False,
        "auto_submit_allowed": False,
        "escalate_decay_8": escalate_decay_8,
        "consultant_screen_pass": consultant_screen_pass,
        "deltas": deltas,
    }


def _consultant(record: Dict[str, Any]) -> bool:
    sharpe = _float_or_none(record.get("sharpe"))
    fitness = _float_or_none(record.get("fitness"))
    turnover = _float_or_none(record.get("turnover"))
    if sharpe is None or fitness is None or turnover is None:
        return False
    return (
        sharpe > CONSULTANT_SCREEN["sharpe_gt"]
        and fitness > CONSULTANT_SCREEN["fitness_gt"]
        and CONSULTANT_SCREEN["turnover_gt"] < turnover < CONSULTANT_SCREEN["turnover_lt"]
    )


def _balanced(record: Dict[str, Any]) -> bool:
    long_count = _float_or_none(record.get("long_count"))
    short_count = _float_or_none(record.get("short_count"))
    if long_count is None or short_count is None or long_count <= 0 or short_count <= 0:
        return False
    return min(long_count, short_count) / max(long_count, short_count) + COMPARISON_EPSILON >= NEW_THESIS_GATE["min_side_ratio"]


def _turnover_legal(record: Dict[str, Any]) -> bool:
    turnover = _float_or_none(record.get("turnover"))
    if turnover is None:
        return False
    return NEW_THESIS_GATE["turnover_gt"] < turnover < NEW_THESIS_GATE["turnover_lt"]


def _missing_core(record: Dict[str, Any]) -> bool:
    return any(_float_or_none(record.get(name)) is None for name in ("sharpe", "fitness", "returns", "turnover"))


def _settings_value(record: Dict[str, Any], key: str) -> Any:
    settings = record.get("settings")
    if isinstance(settings, dict) and key in settings:
        return settings.get(key)
    return record.get(key)


def _settings(**overrides: Any) -> Dict[str, Any]:
    settings = dict(BASE_SETTINGS)
    settings.update(overrides)
    return settings


def _policy(hypothesis_id: str) -> Dict[str, Any]:
    return {
        "policy_status": "controlled_simulation",
        "hypothesis_id": hypothesis_id,
        "auto_simulate_allowed": False,
        "auto_submit_allowed": False,
        "max_concurrent_simulations": 1,
        "max_batch_size": 1,
        "stop_on_rate_limit": True,
        "stop_on_invalid_field": True,
        "stop_on_error_count": 3,
        "manual_review_required_before_submit": True,
    }


def _row(queue_id: str, expression: str, created_at: str, settings: Dict[str, Any], role: str, reason: str) -> Dict[str, Any]:
    return {
        "auto_simulate_allowed": False,
        "auto_submit_allowed": False,
        "expression": expression,
        "hypothesis_id": role,
        "manual_review_required_before_submit": True,
        "queue_id": queue_id,
        "queued_at": created_at,
        "reason": reason,
        "role": role,
        "safe_queue_id": queue_id,
        "settings": settings,
        "status": "pending_simulation",
        "submitted_alpha": False,
    }


def _generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _float_or_none(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> Optional[int]:
    number = _float_or_none(value)
    if number is None:
        return None
    return int(number)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    _atomic(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    _atomic(path, "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def _write_text(path: Path, text: str) -> None:
    _atomic(path, text if text.endswith("\n") else text + "\n")


def _atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


if __name__ == "__main__":
    raise SystemExit(main())
