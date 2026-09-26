"""Frozen USA analyst-quarterly hypothesis batch.

Sidecar only. This module writes a queue the existing controlled runner can
dry-run. It does not call WorldQuant, submit alphas, simulate, open a
database, or change Step4 generation.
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
HYPOTHESIS_ID = "analyst_quarterly_medium_horizon_v1"
BATCH_ID = "hypothesis_batch_001"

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
    "neutralization": "SUBINDUSTRY",
    "decay": 6,
    "pasteurization": "On",
    "truncation": 0.08,
}

FIELDS = (
    "anl10_cpsfq1_smart_ests_v1_2357",
    "anl10_cpsfq1_smart_ests_v0_2372",
    "anl10_cpsfq1_pred_surps_v2_2364",
)
LOOKBACKS = (66, 126)
INNER_OPERATORS = ("ts_zscore", "ts_rank")
ALLOWED_OPERATORS = frozenset({"rank", "ts_zscore", "ts_rank"})
WAVE1_LIMIT = 10
CATALOG_LIMIT = 12

SHARPE_BAR = 1.25
FITNESS_BAR = 1.0
TURNOVER_MIN = 0.05
TURNOVER_MAX = 0.40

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
        "self_corr",
        "signed_power",
        "trade_when",
        "ts_backfill",
        "ts_max",
        "ts_min",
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
    """Return the frozen card, wave-1 queue, held rows, and runner policy."""

    created_at = generated_at(seed)
    catalog = _catalog()
    screened: List[Dict[str, Any]] = []
    for spec in catalog:
        reasons = screen_expression(spec["expression"])
        if reasons:
            raise RuntimeError(f"catalog expression failed screening: {spec['expression']}: {reasons}")
        screened.append(spec)
    if len(screened) != CATALOG_LIMIT:
        raise RuntimeError(f"catalog size {len(screened)} != {CATALOG_LIMIT}")

    wave1 = [_queue_row(spec, index, created_at, wave=1, status="pending_simulation") for index, spec in enumerate(screened[:WAVE1_LIMIT], start=1)]
    held = [
        _queue_row(spec, index, created_at, wave=2, status="held_until_wave_1_passes")
        for index, spec in enumerate(screened[WAVE1_LIMIT:], start=WAVE1_LIMIT + 1)
    ]
    card = {
        "batch_id": BATCH_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "created_at": created_at,
        "seed": seed,
        "economic_thesis": (
            "Quarterly analyst estimate level and surprise persist over a medium horizon "
            "after subindustry neutralization. Longer lookbacks are used because short windows "
            "on these fields produced turnover too high for fitness."
        ),
        "settings": dict(LOCKED_SETTINGS),
        "fields": list(FIELDS),
        "lookbacks": list(LOOKBACKS),
        "operators": sorted(ALLOWED_OPERATORS),
        "catalog_count": len(screened),
        "wave1_count": len(wave1),
        "held_count": len(held),
        "smoke_expression": wave1[0]["expression"],
        "promotion_bar": {
            "sharpe_min": SHARPE_BAR,
            "fitness_min": FITNESS_BAR,
            "turnover_min": TURNOVER_MIN,
            "turnover_max": TURNOVER_MAX,
            "submit_allowed": False,
        },
        "stop_rules": [
            "Stop wave 1 if the smoke row reports an invalid or inaccessible field.",
            "Stop wave 1 after 3 simulation errors or a rate limit.",
            "Do not release held rows unless every wave-1 row finished and at least one passed the promotion bar.",
        "A rate limit or any simulation failure keeps wave 2 held, even if another row passed.",
            "Do not submit any row from this batch.",
        ],
        "runner_limits": {
            "max_batch_size": WAVE1_LIMIT,
            "max_concurrent_simulations": 2,
            "reason": "Existing controlled runner refuses batches above 10 and concurrency above 2.",
        },
        "held_rows": held,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
    }
    policy = {
        "policy_status": "controlled_simulation",
        "hypothesis_id": HYPOTHESIS_ID,
        "auto_simulate_allowed": False,
        "auto_submit_allowed": False,
        "max_concurrent_simulations": 2,
        "max_batch_size": WAVE1_LIMIT,
        "stop_on_rate_limit": True,
        "stop_on_invalid_field": True,
        "stop_on_error_count": 3,
        "manual_review_required_before_submit": True,
    }
    return {"card": card, "wave1": wave1, "held": held, "policy": policy}


def screen_expression(expression: str) -> List[str]:
    """Return rejection reasons. Only the frozen 12 catalog strings pass."""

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
    if any(operator not in ALLOWED_OPERATORS for operator in operators):
        reasons.append("operator_not_in_batch_allowlist")
    if len(operators) != 2:
        reasons.append("operator_count_outside_frozen_template")
    fields = sorted(token for token in tokens if token.startswith("anl") or token.startswith("fnd") or token.startswith("mdl"))
    allowed_fields = {field.lower() for field in FIELDS}
    if not fields or any(field not in allowed_fields for field in fields):
        reasons.append("field_not_in_allowlist")
    lookbacks = _lookbacks(text)
    if lookbacks != [lookback for lookback in lookbacks if lookback in LOOKBACKS] or len(lookbacks) != 1:
        reasons.append("lookback_not_in_allowlist")
    if text not in _catalog_expressions():
        reasons.append("expression_outside_frozen_catalog")
    return _dedupe(reasons)


def judge_hypothesis_results(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Classify a finished wave. This never authorizes Submit Alpha."""

    usable = [record for record in records if isinstance(record, dict)]
    invalid_field_count = 0
    pass_ids: List[str] = []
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
        if status == "simulation_succeeded" and _passes_bar(record):
            pass_ids.append(str(record.get("queue_id") or ""))
    smoke_invalid = _smoke_invalid(usable)
    if invalid_field_count or smoke_invalid:
        verdict = "field_unavailable"
    elif failed:
        verdict = "simulation_incomplete"
    elif pass_ids:
        verdict = "continue_this_hypothesis"
    elif succeeded:
        verdict = "kill_hypothesis"
    else:
        verdict = "not_simulated"
    return {
        "verdict": verdict,
        "submit_allowed": False,
        "auto_submit_allowed": False,
        "wave2_allowed": verdict == "continue_this_hypothesis",
        "promotion_pass_count": len(pass_ids),
        "promotion_pass_ids": pass_ids,
        "invalid_field_count": invalid_field_count,
        "simulated_count": succeeded,
        "failed_count": failed,
        "dry_run_count": dry_run,
        "rows_read": len(usable),
    }


def render_markdown(bundle: Dict[str, Any]) -> str:
    card = bundle["card"]
    lines = [
        "# Hypothesis Batch 001",
        "",
        f"- hypothesis_id: {card['hypothesis_id']}",
        f"- catalog_count: {card['catalog_count']}",
        f"- wave1_count: {card['wave1_count']}",
        f"- held_count: {card['held_count']}",
        f"- auto_submit_allowed: false",
        "",
        "## Thesis",
        "",
        card["economic_thesis"],
        "",
        "## Locked settings",
        "",
    ]
    for key, value in card["settings"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Wave 1", ""])
    for row in bundle["wave1"]:
        role = row.get("role")
        lines.append(f"- {row['queue_id']} ({role}): `{row['expression']}`")
    lines.extend(["", "## Held until wave 1 passes", ""])
    for row in bundle["held"]:
        lines.append(f"- {row['queue_id']}: `{row['expression']}`")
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
    parser = argparse.ArgumentParser(description="Build the frozen hypothesis batch sidecar.")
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
    print(f"Wave-1 queue written: {args.queue}")
    print(f"Policy written: {args.policy}")
    print(f"Summary written: {args.summary}")
    print("Submit Alpha: disabled")
    return 0


def _catalog_expressions() -> set[str]:
    return {spec["expression"] for spec in _catalog()}


def _catalog() -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for operator in INNER_OPERATORS:
        for field in FIELDS:
            for lookback in LOOKBACKS:
                specs.append(
                    {
                        "field": field,
                        "operator": operator,
                        "lookback": lookback,
                        "expression": f"rank({operator}({field}, {lookback}))",
                    }
                )
    return specs


def _queue_row(spec: Dict[str, Any], index: int, created_at: str, *, wave: int, status: str) -> Dict[str, Any]:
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
        "reason": "Frozen analyst-quarterly hypothesis. Submit Alpha remains disabled.",
        "role": "smoke" if index == 1 else "probe",
        "safe_queue_id": queue_id,
        "settings": dict(LOCKED_SETTINGS),
        "source_alpha_id": HYPOTHESIS_ID,
        "status": status,
        "submitted_alpha": False,
        "wave": wave,
    }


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


def _passes_bar(record: Dict[str, Any]) -> bool:
    sharpe = _float_or_none(record.get("sharpe"))
    fitness = _float_or_none(record.get("fitness"))
    turnover = _float_or_none(record.get("turnover"))
    if sharpe is None or fitness is None or turnover is None:
        return False
    return sharpe >= SHARPE_BAR and fitness >= FITNESS_BAR and TURNOVER_MIN <= turnover <= TURNOVER_MAX


def _smoke_invalid(records: Sequence[Dict[str, Any]]) -> bool:
    for record in records:
        if str(record.get("queue_id") or "").endswith("_0001") or record.get("role") == "smoke":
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
