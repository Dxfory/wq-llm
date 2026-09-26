"""One-variable USA analyst lookback protocol.

Sidecar only. The runnable queue contains the replication row. Longer
lookbacks stay held until the pre-registered numeric gates pass. This module
does not call WorldQuant, submit alphas, simulate, open a database, or change
Step4 generation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
HYPOTHESIS_ID = "analyst_q1_cps_lookback_v2"
BATCH_ID = "hypothesis_batch_001"
FIELD = "anl10_cpsfq1_smart_ests_v1_2357"
OPERATOR = "ts_zscore"

DEFAULTS = {
    "card": ROOT / "generation_two" / "memory" / "hypothesis_batch_001.json",
    "queue": ROOT / "generation_two" / "memory" / "hypothesis_batch_001_queue.jsonl",
    "policy": ROOT / "generation_two" / "memory" / "hypothesis_batch_001_policy.json",
    "summary": ROOT / "generation_two" / "reports" / "hypothesis_batch_001.md",
}

LOCKED_SETTINGS = {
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

RUNNER_EFFECTIVE_SETTINGS = {
    "nanHandling": "OFF",
    "unitHandling": "VERIFY",
    "maxTrade": "OFF",
    "testPeriod": "P5Y0M0D",
    "visualization": False,
}

REPLICATION_REFERENCE = {
    "source_alpha_id": "GrnAwppQ",
    "expression": f"{OPERATOR}({FIELD}, 20)",
    "sharpe": 0.58,
    "fitness": 0.13,
    "returns": 0.0207,
    "turnover": 0.4118,
}

REPLICATION_TOLERANCE = {
    "sharpe": 0.10,
    "fitness": 0.05,
    "returns": 0.01,
    "turnover": 0.08,
}

PRIMARY_IMPROVEMENT = {
    "lookback": 66,
    "min_fitness_delta": 0.05,
    "min_sharpe_delta": -0.05,
    "min_turnover_drop": 0.05,
}

SECONDARY_STABILITY = {
    "lookback": 126,
    "min_fitness_delta": 0.0,
    "min_sharpe_delta": -0.05,
    "min_turnover_drop": 0.0,
}

CONSULTANT_SCREEN = {
    "sharpe_gt": 1.58,
    "fitness_gt": 1.0,
    "turnover_gt": 0.01,
    "turnover_lt": 0.70,
    "self_correlation_lt": 0.7,
    "subuniverse_factor": 0.75,
}

FIELDS = (FIELD,)
LOOKBACKS = (20, 66, 126)
ALLOWED_OPERATORS = frozenset({OPERATOR})
WAVE1_LIMIT = 1
CATALOG_LIMIT = 3
COMPARISON_EPSILON = 1e-9

FORBIDDEN_TERMS = frozenset(
    {
        "abs",
        "and",
        "bucket",
        "fnd44_cashflow_accruals",
        "not",
        "or",
        "power",
        "quantile",
        "rank",
        "self_corr",
        "signed_power",
        "trade_when",
        "ts_backfill",
        "ts_max",
        "ts_min",
        "ts_rank",
        "ts_scale",
        "winsorize",
    }
)
FORBIDDEN_PREFIXES = ("group_", "vec_", "reduce_")
INVALID_FIELD_MARKERS = (
    "unknown variable",
    "attempted to use unknown variable",
    "attempted to use inaccessible",
    "invalid field",
    "inaccessible field",
)

TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
OPERATOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
PLACEHOLDER_RE = re.compile(r"(<\s*field\s*>|\{\s*field\s*\}|\b(?:OPERATOR|DATA_FIELD)[A-Za-z0-9_]*\b)")


def build_hypothesis_batch(*, seed: Optional[int] = None) -> Dict[str, Any]:
    """Return the replication queue, held lookbacks, and numeric gates."""

    created_at = generated_at(seed)
    catalog = _catalog()
    for spec in catalog:
        reasons = screen_expression(spec["expression"])
        if reasons:
            raise RuntimeError(f"catalog expression failed screening: {spec['expression']}: {reasons}")
    if len(catalog) != CATALOG_LIMIT:
        raise RuntimeError(f"catalog size {len(catalog)} != {CATALOG_LIMIT}")

    replication = _queue_row(catalog[0], 1, created_at, step=1, status="pending_simulation", role="replication")
    primary = _queue_row(catalog[1], 2, created_at, step=2, status="held_until_replication_passes", role="primary_lookback")
    secondary = _queue_row(catalog[2], 3, created_at, step=3, status="held_until_primary_lookback_improves", role="secondary_lookback")
    card = {
        "batch_id": BATCH_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "protocol_version": 2,
        "created_at": created_at,
        "seed": seed,
        "economic_thesis": (
            "A longer window on one Q1 cash-per-share smart estimate lowers turnover "
            "and raises fitness relative to the replicated 20-day ts_zscore, with Sharpe staying near the baseline."
        ),
        "single_variable": "lookback",
        "fixed_factors": {
            "field": FIELD,
            "operator": OPERATOR,
            "outer_rank": False,
            "settings": dict(LOCKED_SETTINGS),
            "runner_defaults_sent_with_every_simulation": dict(RUNNER_EFFECTIVE_SETTINGS),
        },
        "rejected_protocol": {
            "hypothesis_id": "analyst_quarterly_medium_horizon_v1",
            "status": "not_executed",
            "reason": (
                "That catalog changed field, operator, and lookback together and used "
                "Sharpe >= 1.25 with turnover 0.05-0.40."
            ),
        },
        "replication_reference": dict(REPLICATION_REFERENCE),
        "replication_tolerance": dict(REPLICATION_TOLERANCE),
        "primary_improvement": dict(PRIMARY_IMPROVEMENT),
        "secondary_stability": dict(SECONDARY_STABILITY),
        "consultant_screen": dict(CONSULTANT_SCREEN),
        "settings": dict(LOCKED_SETTINGS),
        "runner_effective_settings": dict(RUNNER_EFFECTIVE_SETTINGS),
        "fields": [FIELD],
        "lookbacks": list(LOOKBACKS),
        "operators": [OPERATOR],
        "catalog_count": CATALOG_LIMIT,
        "wave1_count": 1,
        "held_count": 2,
        "smoke_expression": replication["expression"],
        "steps": [
            {
                "step": 1,
                "name": "replication",
                "expression": replication["expression"],
                "max_simulations": 1,
                "pass_verdict": "replication_passed",
                "on_pass": "release_step_2",
                "on_fail": "stop_hypothesis",
            },
            {
                "step": 2,
                "name": "primary_lookback_66",
                "expression": primary["expression"],
                "max_simulations": 1,
                "requires": "replication_passed",
                "pass_verdict": "primary_improved",
                "on_pass": "release_step_3",
                "on_fail": "stop_hypothesis",
            },
            {
                "step": 3,
                "name": "secondary_lookback_126",
                "expression": secondary["expression"],
                "max_simulations": 1,
                "requires": "primary_improved",
                "pass_verdict": "lookback_effect_supported",
                "on_fail": "primary_improved_secondary_unstable",
            },
        ],
        "stop_rules": [
            "Simulate only the replication row until its four metrics sit inside the frozen tolerances.",
            "A replication miss stops the hypothesis. Do not retune the tolerances after seeing the result.",
            "Simulate lookback 66 only after replication_passed, and lookback 126 only after primary_improved.",
            "Stop on an invalid field, a rate limit, or 3 simulation errors.",
            "Consultant Sharpe, fitness, turnover, ladder, weight, sub-universe, and correlation checks do not authorize Submit Alpha.",
        ],
        "runner_limits": {
            "max_batch_size": 1,
            "max_concurrent_simulations": 1,
            "reason": "Each step simulates one pre-registered expression.",
        },
        "held_rows": [primary, secondary],
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
    }
    policy = {
        "policy_status": "controlled_simulation",
        "hypothesis_id": HYPOTHESIS_ID,
        "auto_simulate_allowed": False,
        "auto_submit_allowed": False,
        "max_concurrent_simulations": 1,
        "max_batch_size": 1,
        "stop_on_rate_limit": True,
        "stop_on_invalid_field": True,
        "stop_on_error_count": 3,
        "manual_review_required_before_submit": True,
    }
    return {"card": card, "wave1": [replication], "held": [primary, secondary], "policy": policy}


def screen_expression(expression: str) -> List[str]:
    """Return rejection reasons. Only the three frozen strings pass."""

    text = str(expression or "").strip()
    reasons: List[str] = []
    if not text:
        return ["missing_expression"]
    if PLACEHOLDER_RE.search(text):
        reasons.append("unreplaced_placeholder")
    if not _balanced_parentheses(text):
        reasons.append("malformed_parentheses")
    operators = [match.group(1).lower() for match in OPERATOR_RE.finditer(text)]
    tokens = {token.lower() for token in TOKEN_RE.findall(text)}
    for term in FORBIDDEN_TERMS:
        if term in tokens:
            reasons.append(f"hard_block:{term}")
    for token in tokens:
        for prefix in FORBIDDEN_PREFIXES:
            if token.startswith(prefix):
                reasons.append(f"hard_block:{prefix}*")
    if operators != [OPERATOR]:
        reasons.append("operator_not_in_batch_allowlist")
    if tokens & {"rank", "ts_rank"}:
        reasons.append("operator_not_in_batch_allowlist")
    fields = sorted(token for token in tokens if token.startswith("anl") or token.startswith("fnd") or token.startswith("mdl"))
    if fields != [FIELD.lower()]:
        reasons.append("field_not_in_allowlist")
    lookbacks = _lookbacks(text)
    if lookbacks != [lookback for lookback in lookbacks if lookback in LOOKBACKS] or len(lookbacks) != 1:
        reasons.append("lookback_not_in_allowlist")
    if text not in _catalog_expressions():
        reasons.append("expression_outside_frozen_catalog")
    return _dedupe(reasons)


def judge_hypothesis_results(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Judge the replication step. This never authorizes Submit Alpha."""

    usable = [record for record in records if isinstance(record, dict)]
    invalid_field_count = 0
    succeeded = 0
    failed = 0
    dry_run = 0
    for record in usable:
        status = str(record.get("simulation_status") or "")
        error_message = str(record.get("error_message") or "")
        if status == "dry_run_planned":
            dry_run += 1
        elif status == "simulation_succeeded":
            succeeded += 1
        elif status == "simulation_failed":
            failed += 1
        if _is_invalid_field(error_message) or _is_invalid_field(status):
            invalid_field_count += 1
    smoke_invalid = _smoke_invalid(usable)
    replication_rows = [record for record in usable if _is_replication_row(record) and str(record.get("simulation_status") or "") == "simulation_succeeded"]
    consultant_ids = [str(record.get("queue_id") or "") for record in replication_rows if _passes_consultant_screen(record)]
    if invalid_field_count or smoke_invalid:
        verdict = "field_unavailable"
        reasons = ["invalid_or_inaccessible_field"]
        replication_pass = False
        deltas: Dict[str, Optional[float]] = {}
    elif failed:
        verdict = "simulation_incomplete"
        reasons = ["simulation_failed"]
        replication_pass = False
        deltas = {}
    elif replication_rows:
        deltas = _metric_deltas(replication_rows[0], REPLICATION_REFERENCE)
        if _metrics_missing(replication_rows[0]):
            verdict = "replication_unreadable"
            reasons = ["missing_replication_metric"]
            replication_pass = False
        elif _within_replication_tolerance(replication_rows[0]):
            verdict = "replication_passed"
            reasons = ["inside_frozen_replication_tolerance"]
            replication_pass = True
        else:
            verdict = "replication_failed"
            reasons = ["outside_frozen_replication_tolerance"]
            replication_pass = False
    elif succeeded:
        verdict = "replication_unreadable"
        reasons = ["succeeded_without_replication_row"]
        replication_pass = False
        deltas = {}
    else:
        verdict = "not_simulated"
        reasons = ["no_simulation_result"]
        replication_pass = False
        deltas = {}
    return {
        "verdict": verdict,
        "submit_allowed": False,
        "auto_submit_allowed": False,
        "wave2_allowed": verdict == "replication_passed",
        "replication_pass": replication_pass,
        "replication_deltas": deltas,
        "consultant_screen_pass": bool(consultant_ids),
        "consultant_screen_ids": consultant_ids,
        "reasons": reasons,
        "invalid_field_count": invalid_field_count,
        "simulated_count": succeeded,
        "failed_count": failed,
        "dry_run_count": dry_run,
        "rows_read": len(usable),
    }


def judge_primary_lookback(baseline: Dict[str, Any], probe: Dict[str, Any]) -> Dict[str, Any]:
    """Compare lookback 66 with the new replication simulation."""

    return _judge_probe(
        baseline,
        probe,
        expected_lookback=66,
        gates=PRIMARY_IMPROVEMENT,
        pass_verdict="primary_improved",
        fail_verdict="primary_no_improvement",
    )


def judge_secondary_lookback(
    baseline: Dict[str, Any],
    probe: Dict[str, Any],
    primary_verdict: str,
) -> Dict[str, Any]:
    """Check lookback 126 only after lookback 66 has already improved."""

    if primary_verdict != "primary_improved":
        return _probe_result("primary_not_improved", {}, False, ["step_3_requires_primary_improved"])
    return _judge_probe(
        baseline,
        probe,
        expected_lookback=126,
        gates=SECONDARY_STABILITY,
        pass_verdict="lookback_effect_supported",
        fail_verdict="primary_improved_secondary_unstable",
    )


def render_markdown(bundle: Dict[str, Any]) -> str:
    card = bundle["card"]
    reference = card["replication_reference"]
    tolerance = card["replication_tolerance"]
    primary = card["primary_improvement"]
    secondary = card["secondary_stability"]
    screen = card["consultant_screen"]
    lines = [
        "# Hypothesis Batch 001",
        "",
        f"- hypothesis_id: {card['hypothesis_id']}",
        f"- protocol_version: {card['protocol_version']}",
        "- runnable simulations in this file: 1",
        "- auto_submit_allowed: false",
        "",
        "## Thesis",
        "",
        card["economic_thesis"],
        "",
        "## Single variable",
        "",
        "- variable: lookback",
        f"- replication: `{reference['expression']}`",
        f"- primary, held: `{OPERATOR}({FIELD}, 66)`",
        f"- secondary, held: `{OPERATOR}({FIELD}, 126)`",
        "- field, operator, rank wrapper, and settings stay fixed",
        "",
        "## Locked settings",
        "",
    ]
    for key, value in card["settings"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Settings the current runner also sends", ""])
    for key, value in card["runner_effective_settings"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Step 1 replication gate",
            "",
            f"- reference alpha: {reference['source_alpha_id']}",
            f"- sharpe {reference['sharpe']} ± {tolerance['sharpe']}",
            f"- fitness {reference['fitness']} ± {tolerance['fitness']}",
            f"- returns {reference['returns']} ± {tolerance['returns']}",
            f"- turnover {reference['turnover']} ± {tolerance['turnover']}",
            "- all four bands are inclusive and frozen against the 2026-05-12 record",
            "- a miss stops the hypothesis and the bands stay unchanged",
            "",
            "## Step 2 primary gate, lookback 66 versus the new baseline",
            "",
            f"- fitness delta >= {primary['min_fitness_delta']}",
            f"- sharpe delta >= {primary['min_sharpe_delta']}",
            f"- turnover drop >= {primary['min_turnover_drop']}",
            "- sharpe > 0 and returns > 0",
            "- a miss stops the hypothesis and does not release lookback 126",
            "",
            "## Step 3 stability gate, lookback 126 versus the new baseline",
            "",
            f"- fitness delta >= {secondary['min_fitness_delta']}",
            f"- sharpe delta >= {secondary['min_sharpe_delta']}",
            f"- turnover drop >= {secondary['min_turnover_drop']}",
            "- sharpe > 0 and returns > 0",
            "",
            "## Consultant screen, record only",
            "",
            f"- sharpe > {screen['sharpe_gt']}",
            f"- fitness > {screen['fitness_gt']}",
            f"- {screen['turnover_gt']} < turnover < {screen['turnover_lt']}",
            f"- self-correlation < {screen['self_correlation_lt']} still requires the platform check",
            "- ladder, weight, sub-universe, and production correlation stay outside this batch",
            "- Submit Alpha: disabled",
            "",
            "## Runnable row",
            "",
        ]
    )
    for row in bundle["wave1"]:
        lines.append(f"- {row['queue_id']} ({row['role']}): `{row['expression']}`")
    lines.extend(["", "## Held", ""])
    for row in bundle["held"]:
        lines.append(f"- {row['queue_id']} ({row['status']}): `{row['expression']}`")
    lines.extend(["", "## Stop rules", ""])
    for rule in card["stop_rules"]:
        lines.append(f"- {rule}")
    lines.append("")
    return "\n".join(lines)


def write_bundle(bundle: Dict[str, Any], paths: Dict[str, Path]) -> None:
    write_json(paths["card"], {"card": bundle["card"], "policy": bundle["policy"]})
    write_jsonl(paths["queue"], bundle["wave1"])
    write_json(paths["policy"], bundle["policy"])
    write_text(paths["summary"], render_markdown(bundle))


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    _atomic_write(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    _atomic_write(path, "".join(json.dumps(record, sort_keys=True) + "\n" for record in records))


def write_text(path: Path, text: str) -> None:
    _atomic_write(path, text if text.endswith("\n") else text + "\n")


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the one-variable lookback protocol.")
    parser.add_argument("--card", default=str(DEFAULTS["card"]))
    parser.add_argument("--queue", default=str(DEFAULTS["queue"]))
    parser.add_argument("--policy", default=str(DEFAULTS["policy"]))
    parser.add_argument("--summary", default=str(DEFAULTS["summary"]))
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    bundle = build_hypothesis_batch(seed=args.seed)
    write_bundle(
        bundle,
        {
            "card": Path(args.card),
            "queue": Path(args.queue),
            "policy": Path(args.policy),
            "summary": Path(args.summary),
        },
    )
    print(f"Hypothesis card written: {args.card}")
    print(f"Replication queue written: {args.queue}")
    print(f"Policy written: {args.policy}")
    print(f"Summary written: {args.summary}")
    print("Submit Alpha: disabled")
    print("Runnable simulations: 1")
    return 0


def _catalog_expressions() -> set[str]:
    return {spec["expression"] for spec in _catalog()}


def _catalog() -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for lookback in LOOKBACKS:
        specs.append(
            {
                "field": FIELD,
                "operator": OPERATOR,
                "lookback": lookback,
                "expression": f"{OPERATOR}({FIELD}, {lookback})",
            }
        )
    return specs


def _queue_row(spec: Dict[str, Any], index: int, created_at: str, *, step: int, status: str, role: str) -> Dict[str, Any]:
    queue_id = f"{BATCH_ID}_{index:04d}"
    return {
        "auto_simulate_allowed": False,
        "auto_submit_allowed": False,
        "expression": spec["expression"],
        "field": spec["field"],
        "hypothesis_id": HYPOTHESIS_ID,
        "lookback": spec["lookback"],
        "manual_review_required_before_submit": True,
        "operator": spec["operator"],
        "queue_id": queue_id,
        "queued_at": created_at,
        "reason": "One-variable lookback protocol. Submit Alpha remains disabled.",
        "role": role,
        "safe_queue_id": queue_id,
        "settings": dict(LOCKED_SETTINGS),
        "source_alpha_id": REPLICATION_REFERENCE["source_alpha_id"] if step == 1 else HYPOTHESIS_ID,
        "status": status,
        "step": step,
        "submitted_alpha": False,
        "wave": 1 if step == 1 else step,
    }


def _judge_probe(
    baseline: Dict[str, Any],
    probe: Dict[str, Any],
    *,
    expected_lookback: int,
    gates: Dict[str, Any],
    pass_verdict: str,
    fail_verdict: str,
) -> Dict[str, Any]:
    if not isinstance(baseline, dict) or not isinstance(probe, dict):
        return _probe_result("not_simulated", {}, False, ["missing_record"])
    if str(baseline.get("simulation_status") or "") != "simulation_succeeded" or not _within_replication_tolerance(baseline):
        return _probe_result("baseline_not_replicated", {}, False, ["baseline_outside_replication_gate"])
    if _is_invalid_field(str(probe.get("error_message") or "")):
        return _probe_result("field_unavailable", {}, False, ["invalid_or_inaccessible_field"])
    if str(probe.get("simulation_status") or "") == "simulation_failed":
        return _probe_result("simulation_incomplete", {}, False, ["simulation_failed"])
    if str(probe.get("simulation_status") or "") != "simulation_succeeded":
        return _probe_result("not_simulated", {}, False, ["probe_not_simulated"])
    if _lookback_of_record(probe) != expected_lookback:
        return _probe_result("wrong_probe", {}, False, ["probe_lookback_mismatch"])
    if _metrics_missing(probe) or _metrics_missing(baseline):
        return _probe_result("metrics_unreadable", {}, False, ["missing_metric"])
    deltas = _change_from_baseline(baseline, probe)
    passed = _passes_change_gate(deltas, gates)
    verdict = pass_verdict if passed else fail_verdict
    return _probe_result(
        verdict,
        deltas,
        passed,
        ["inside_frozen_change_gate" if passed else "outside_frozen_change_gate"],
        consultant_screen_pass=_passes_consultant_screen(probe),
    )


def _probe_result(
    verdict: str,
    deltas: Dict[str, Optional[float]],
    passed: bool,
    reasons: List[str],
    consultant_screen_pass: bool = False,
) -> Dict[str, Any]:
    return {
        "verdict": verdict,
        "probe_pass": passed,
        "submit_allowed": False,
        "auto_submit_allowed": False,
        "deltas": deltas,
        "reasons": reasons,
        "consultant_screen_pass": consultant_screen_pass,
    }


def _passes_change_gate(deltas: Dict[str, Optional[float]], gates: Dict[str, Any]) -> bool:
    fitness_delta = deltas.get("fitness_delta")
    sharpe_delta = deltas.get("sharpe_delta")
    turnover_drop = deltas.get("turnover_drop")
    sharpe = deltas.get("probe_sharpe")
    returns = deltas.get("probe_returns")
    if None in (fitness_delta, sharpe_delta, turnover_drop, sharpe, returns):
        return False
    return (
        float(fitness_delta) + COMPARISON_EPSILON >= float(gates["min_fitness_delta"])
        and float(sharpe_delta) + COMPARISON_EPSILON >= float(gates["min_sharpe_delta"])
        and float(turnover_drop) + COMPARISON_EPSILON >= float(gates["min_turnover_drop"])
        and float(sharpe) > 0
        and float(returns) > 0
    )


def _change_from_baseline(baseline: Dict[str, Any], probe: Dict[str, Any]) -> Dict[str, Optional[float]]:
    base_sharpe = _float_or_none(baseline.get("sharpe"))
    base_fitness = _float_or_none(baseline.get("fitness"))
    base_turnover = _float_or_none(baseline.get("turnover"))
    probe_sharpe = _float_or_none(probe.get("sharpe"))
    probe_fitness = _float_or_none(probe.get("fitness"))
    probe_turnover = _float_or_none(probe.get("turnover"))
    probe_returns = _float_or_none(probe.get("returns"))
    return {
        "sharpe_delta": None if base_sharpe is None or probe_sharpe is None else probe_sharpe - base_sharpe,
        "fitness_delta": None if base_fitness is None or probe_fitness is None else probe_fitness - base_fitness,
        "turnover_drop": None if base_turnover is None or probe_turnover is None else base_turnover - probe_turnover,
        "probe_sharpe": probe_sharpe,
        "probe_returns": probe_returns,
    }


def _within_replication_tolerance(record: Dict[str, Any]) -> bool:
    if _metrics_missing(record):
        return False
    for metric, tolerance in REPLICATION_TOLERANCE.items():
        value = _float_or_none(record.get(metric))
        target = float(REPLICATION_REFERENCE[metric])
        if value is None or abs(value - target) > float(tolerance) + COMPARISON_EPSILON:
            return False
    return True


def _metrics_missing(record: Dict[str, Any]) -> bool:
    return any(_float_or_none(record.get(metric)) is None for metric in ("sharpe", "fitness", "returns", "turnover"))


def _metric_deltas(record: Dict[str, Any], reference: Dict[str, Any]) -> Dict[str, Optional[float]]:
    deltas: Dict[str, Optional[float]] = {}
    for metric in ("sharpe", "fitness", "returns", "turnover"):
        value = _float_or_none(record.get(metric))
        target = _float_or_none(reference.get(metric))
        deltas[metric] = None if value is None or target is None else value - target
    return deltas


def _passes_consultant_screen(record: Dict[str, Any]) -> bool:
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


def _is_replication_row(record: Dict[str, Any]) -> bool:
    if record.get("role") == "replication" or record.get("step") == 1:
        return True
    expression = str(record.get("expression") or "")
    queue_id = str(record.get("queue_id") or "")
    return expression == REPLICATION_REFERENCE["expression"] or queue_id.endswith("_0001")


def _lookback_of_record(record: Dict[str, Any]) -> Optional[int]:
    lookback = record.get("lookback")
    if isinstance(lookback, int):
        return lookback
    try:
        if lookback is not None and lookback != "":
            return int(lookback)
    except (TypeError, ValueError):
        pass
    values = _lookbacks(str(record.get("expression") or ""))
    if len(values) == 1:
        return values[0]
    return None


def _lookbacks(expression: str) -> List[int]:
    values: List[int] = []
    for _operator, args_text in _function_calls(expression):
        args = _split_top_level_args(args_text)
        if len(args) == 2:
            try:
                values.append(int(args[1]))
            except ValueError:
                values.append(-1)
    return values


def _function_calls(expression: str) -> List[Tuple[str, str]]:
    calls: List[Tuple[str, str]] = []
    for match in OPERATOR_RE.finditer(expression):
        open_index = expression.find("(", match.start())
        close_index = _matching_paren_index(expression, open_index)
        if close_index is None:
            continue
        calls.append((match.group(1), expression[open_index + 1 : close_index]))
    return calls


def _split_top_level_args(args_text: str) -> List[str]:
    args: List[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(args_text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            args.append(args_text[start:index].strip())
            start = index + 1
    tail = args_text[start:].strip()
    if tail:
        args.append(tail)
    return args


def _matching_paren_index(text: str, open_index: int) -> Optional[int]:
    if open_index < 0 or open_index >= len(text) or text[open_index] != "(":
        return None
    depth = 0
    for index in range(open_index, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _balanced_parentheses(expression: str) -> bool:
    depth = 0
    for char in expression:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _smoke_invalid(records: Sequence[Dict[str, Any]]) -> bool:
    for record in records:
        if _is_replication_row(record):
            message = f"{record.get('error_message') or ''} {record.get('simulation_status') or ''}"
            if _is_invalid_field(message):
                return True
    return False


def _is_invalid_field(message: str) -> bool:
    lowered = str(message or "").lower()
    return any(marker in lowered for marker in INVALID_FIELD_MARKERS)


def _float_or_none(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _dedupe(values: Iterable[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


if __name__ == "__main__":
    raise SystemExit(main())
