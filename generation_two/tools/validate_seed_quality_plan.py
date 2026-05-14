"""Validate seed quality improvement plans before any manual simulation.

This sidecar validator writes a manual-review queue only. It does not call
WorldQuant APIs, submit alphas, simulate alphas, or touch runtime generation.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "plan": ROOT / "generation_two" / "memory" / "seed_quality_improvement_plan.jsonl",
    "settings_evidence": ROOT / "generation_two" / "memory" / "settings_variant_evidence.json",
    "research_report": ROOT / "generation_two" / "reports" / "research_state_report.json",
    "policy": ROOT / "generation_two" / "memory" / "generation_policy.json",
    "out": ROOT / "generation_two" / "memory" / "seed_quality_safe_sim_queue.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "seed_quality_safety_report.md",
}

OPERATOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
PLACEHOLDER_RE = re.compile(r"(<\s*field\s*>|\{\s*field\s*\}|\b(?:A|B|x|y)\b|\b(?:OPERATOR|DATA_FIELD)[A-Za-z0-9_]*\b)")

FORBIDDEN_TERMS = {
    "bucket",
    "fnd44_cashflow_accruals",
    "power",
    "quantile",
    "self_corr",
    "signed_power",
    "trade_when",
    "ts_backfill",
}
FORBIDDEN_PREFIXES = ("group_", "reduce_", "vec_")
UNARY_OPERATORS = {"abs", "log", "rank", "sqrt", "zscore"}
BINARY_OPERATORS = {"add", "and", "divide", "greater", "less", "multiply", "or", "subtract"}
WINDOW_OPERATORS = {
    "ts_arg_max",
    "ts_arg_min",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
}

MAX_EXPRESSION_LENGTH = 180
MAX_OPERATOR_COUNT = 7
MAX_NESTING_DEPTH = 5
MAX_NEW_OPERATOR_COUNT = 2


def safe_read_json(path: str | Path) -> Tuple[Optional[Any], Dict[str, Any]]:
    path = Path(path)
    status = _base_status(path)
    if not path.exists():
        status["status"] = "missing"
        return None, status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return None, status
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        status["status"] = "malformed"
        status["error"] = str(exc)
        return None, status
    status["status"] = "ok"
    status["record_count"] = 1
    return payload, status


def safe_read_jsonl(path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = Path(path)
    status = _base_status(path)
    if not path.exists():
        status["status"] = "missing"
        return [], status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return [], status
    records: List[Dict[str, Any]] = []
    malformed = 0
    skipped = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            skipped += 1
            continue
        if not isinstance(item, dict):
            malformed += 1
            skipped += 1
            continue
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = skipped
    return records, status


def validate_seed_quality_plan(
    *,
    paths: Dict[str, str | Path],
    max_items: int = 20,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    plans, plan_status = safe_read_jsonl(paths["plan"])
    settings_payload, settings_status = safe_read_json(paths["settings_evidence"])
    research_payload, research_status = safe_read_json(paths["research_report"])
    policy_payload, policy_status = safe_read_json(paths["policy"])
    input_status = {
        "plan": plan_status,
        "settings_evidence": settings_status,
        "research_report": research_status,
        "policy": policy_status,
    }
    invalid_fields = _invalid_fields(settings_payload, research_payload, policy_payload)

    created_at = generated_at(seed)
    seen_expressions: set[str] = set()
    safe_queue: List[Dict[str, Any]] = []
    classifications: List[Dict[str, Any]] = []
    duplicate_count = 0

    for index, record in enumerate(plans, start=1):
        reasons = classify_plan_record(record, invalid_fields=invalid_fields)
        normalized = _normalize_expression(record.get("proposed_variant_expression"))
        if not reasons and normalized in seen_expressions:
            duplicate_count += 1
            reasons = ["duplicate_proposed_variant_expression"]
        if not reasons and normalized:
            seen_expressions.add(normalized)
        status = "safe_to_test_later" if not reasons else "blocked"
        classifications.append(
            {
                "record_index": index,
                "plan_id": record.get("plan_id"),
                "source_alpha_id": record.get("source_alpha_id"),
                "status": status,
                "reasons": reasons or ["passes_seed_quality_safety_checks"],
            }
        )
        if status != "safe_to_test_later" or len(safe_queue) >= max_items:
            continue
        safe_queue.append(_safe_queue_record(record, len(safe_queue) + 1, created_at))

    summary = build_summary(
        plans=plans,
        safe_queue=safe_queue,
        classifications=classifications,
        duplicate_count=duplicate_count,
        input_status=input_status,
        invalid_fields=invalid_fields,
        max_items=max_items,
        seed=seed,
    )
    return safe_queue, summary


def classify_plan_record(record: Dict[str, Any], *, invalid_fields: Sequence[str]) -> List[str]:
    reasons: List[str] = []
    expression = str(record.get("proposed_variant_expression") or "").strip()
    source_expression = str(record.get("source_expression") or "").strip()

    if not record.get("source_alpha_id"):
        reasons.append("missing_source_alpha_id")
    if not expression:
        reasons.append("missing_proposed_variant_expression")
    if record.get("planner_status") != "planned_only":
        reasons.append("planner_status_not_planned_only")
    if record.get("do_not_submit_directly") is not True:
        reasons.append("do_not_submit_directly_not_true")
    if record.get("simulation_required") is not True:
        reasons.append("simulation_required_not_true")
    if expression:
        reasons.extend(validate_expression(expression, source_expression=source_expression, invalid_fields=invalid_fields))
    return _dedupe_ordered(reasons)


def validate_expression(
    expression: str,
    *,
    source_expression: str = "",
    invalid_fields: Sequence[str] = (),
) -> List[str]:
    reasons: List[str] = []
    normalized = expression.lower()
    tokens = {token.lower() for token in TOKEN_RE.findall(expression)}
    operators = _operators(expression)
    source_operators = _operators(source_expression)

    if len(expression) > MAX_EXPRESSION_LENGTH:
        reasons.append("expression_too_long")
    if PLACEHOLDER_RE.search(expression):
        reasons.append("unreplaced_placeholder")
    if not _balanced_parentheses(expression):
        reasons.append("malformed_parentheses")
    for field in invalid_fields:
        if str(field).lower() in tokens:
            reasons.append(f"invalid_field:{field}")
    for term in FORBIDDEN_TERMS:
        if term in tokens or re.search(rf"\b{re.escape(term)}\s*\(", normalized):
            reasons.append(f"forbidden_term:{term}")
    for token in tokens:
        for prefix in FORBIDDEN_PREFIXES:
            if token.startswith(prefix):
                reasons.append(f"forbidden_prefix:{prefix}*")
    if len(operators) > MAX_OPERATOR_COUNT:
        reasons.append("operator_count_too_high")
    if _nesting_depth(expression) > MAX_NESTING_DEPTH:
        reasons.append("nesting_depth_too_high")
    if source_expression and len(operators) - len(source_operators) > MAX_NEW_OPERATOR_COUNT:
        reasons.append("too_many_new_operators")
    malformed = _malformed_call_reasons(expression)
    reasons.extend(malformed)
    return _dedupe_ordered(reasons)


def build_summary(
    *,
    plans: Sequence[Dict[str, Any]],
    safe_queue: Sequence[Dict[str, Any]],
    classifications: Sequence[Dict[str, Any]],
    duplicate_count: int,
    input_status: Dict[str, Dict[str, Any]],
    invalid_fields: Sequence[str],
    max_items: int,
    seed: Optional[int],
) -> Dict[str, Any]:
    blocked = [item for item in classifications if item.get("status") == "blocked"]
    reason_distribution = Counter(
        reason
        for item in blocked
        for reason in item.get("reasons", [])
    )
    safe_by_source: Dict[str, List[str]] = {}
    for item in safe_queue:
        safe_by_source.setdefault(str(item.get("source_alpha_id")), []).append(str(item.get("safe_queue_id")))
    return {
        "generated_at": generated_at(seed),
        "validator_version": "seed_quality_plan_safety_validator_v1",
        "input_file_status": input_status,
        "input_files_read": _input_files_read(input_status),
        "total_plans_read": len(plans),
        "safe_count": len(safe_queue),
        "blocked_count": len(blocked),
        "duplicate_count": duplicate_count,
        "blocked_reason_distribution": {key: reason_distribution[key] for key in sorted(reason_distribution)},
        "safe_candidates_by_source_alpha_id": {key: safe_by_source[key] for key in sorted(safe_by_source)},
        "invalid_fields_excluded": sorted(set(invalid_fields)),
        "forbidden_terms": sorted(FORBIDDEN_TERMS | {f"{prefix}*" for prefix in FORBIDDEN_PREFIXES}),
        "max_items": max_items,
        "manual_simulate_only": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "next_step": "build manual WQ run sheet",
        "classifications": list(classifications),
        "risk_warnings": [
            "Manual simulate only; do not submit automatically.",
            "Do not auto-simulate this queue from code.",
            "Build a manual WQ run sheet before any platform action.",
            "No API, submission, simulation, database, or runtime generation action was performed.",
        ],
    }


def render_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# Seed Quality Plan Safety Report",
        "",
        "## Summary",
        "",
        f"- total_plans_read: {summary.get('total_plans_read', 0)}",
        f"- safe_count: {summary.get('safe_count', 0)}",
        f"- blocked_count: {summary.get('blocked_count', 0)}",
        f"- duplicate_count: {summary.get('duplicate_count', 0)}",
        "- warning: manual simulate only, do not submit.",
        "- next_step: build manual WQ run sheet.",
        "",
        "## Blocked Reason Distribution",
        "",
    ]
    reasons = summary.get("blocked_reason_distribution")
    if isinstance(reasons, dict) and reasons:
        lines.extend(f"- {key}: {reasons[key]}" for key in sorted(reasons))
    else:
        lines.append("- None.")
    lines.extend(["", "## Safe Candidates By Source Alpha", ""])
    safe_by_source = summary.get("safe_candidates_by_source_alpha_id")
    if isinstance(safe_by_source, dict) and safe_by_source:
        for alpha_id in sorted(safe_by_source):
            lines.append(f"- {alpha_id}: {', '.join(safe_by_source[alpha_id])}")
    else:
        lines.append("- None.")
    lines.extend(["", "## Invalid Fields Excluded", ""])
    invalid_fields = summary.get("invalid_fields_excluded") or []
    lines.extend(f"- {field}" for field in invalid_fields) if invalid_fields else lines.append("- None.")
    lines.extend(["", "## Forbidden Terms", ""])
    forbidden = summary.get("forbidden_terms") or []
    lines.extend(f"- {term}" for term in forbidden) if forbidden else lines.append("- None.")
    lines.extend(["", "## Warnings", ""])
    for warning in summary.get("risk_warnings") or []:
        lines.append(f"- {warning}")
    lines.append("")
    return "\n".join(lines)


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    os.replace(tmp_path, out_path)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate seed quality improvement plans for manual simulation queueing.")
    parser.add_argument("--plan", default=str(DEFAULTS["plan"]))
    parser.add_argument("--settings-evidence", default=str(DEFAULTS["settings_evidence"]))
    parser.add_argument("--research-report", default=str(DEFAULTS["research_report"]))
    parser.add_argument("--policy", default=str(DEFAULTS["policy"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--max-items", type=int, default=20)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    paths = {
        "plan": args.plan,
        "settings_evidence": args.settings_evidence,
        "research_report": args.research_report,
        "policy": args.policy,
    }
    safe_queue, summary = validate_seed_quality_plan(paths=paths, max_items=args.max_items, seed=args.seed)
    write_jsonl(args.out, safe_queue)
    write_text(args.summary_out, render_markdown(summary))
    print(f"Seed quality safe simulation queue written: {args.out}")
    print(f"Seed quality safety report written: {args.summary_out}")
    print(f"Total plans read: {summary['total_plans_read']}")
    print(f"Safe count: {summary['safe_count']}")
    print(f"Blocked count: {summary['blocked_count']}")
    print(f"Duplicate count: {summary['duplicate_count']}")
    return 0


def _safe_queue_record(record: Dict[str, Any], index: int, created_at: str) -> Dict[str, Any]:
    return {
        "safe_queue_id": f"seed_quality_safe_queue_{index:04d}",
        "plan_id": record.get("plan_id"),
        "source_alpha_id": record.get("source_alpha_id"),
        "source_expression": record.get("source_expression"),
        "proposed_variant_expression": record.get("proposed_variant_expression"),
        "variant_type": record.get("variant_type"),
        "primary_field_family": record.get("primary_field_family"),
        "structure_family_key": record.get("structure_family_key"),
        "quality_score": _number(record.get("quality_score")),
        "risk_score": _number(record.get("risk_score")),
        "safety_validation_status": "safe_to_test_later",
        "safety_validation_reasons": ["passes_seed_quality_safety_checks"],
        "do_not_submit_directly": True,
        "simulation_required": True,
        "manual_review_required": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "created_at": created_at,
    }


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _invalid_fields(*payloads: Any) -> List[str]:
    fields = {"fnd44_cashflow_accruals"}
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        for item in _safe_list(payload.get("invalid_fields") or payload.get("invalid_fields_found")):
            if isinstance(item, dict) and item.get("field"):
                fields.add(str(item["field"]))
            elif item:
                fields.add(str(item))
        recs = payload.get("generation_policy_recommendations")
        if isinstance(recs, dict):
            fields.update(str(item) for item in _safe_list(recs.get("avoid_invalid_fields")) if item)
    return sorted(fields)


def _malformed_call_reasons(expression: str) -> List[str]:
    reasons: List[str] = []
    for operator, args_text in _function_calls(expression):
        args = _split_top_level_args(args_text)
        if operator in UNARY_OPERATORS and len(args) != 1:
            reasons.append(f"malformed_call:{operator}")
        if operator in BINARY_OPERATORS and len(args) < 2:
            reasons.append(f"malformed_call:{operator}")
        if operator in WINDOW_OPERATORS and len(args) != 2:
            reasons.append(f"malformed_call:{operator}")
    return reasons


def _function_calls(expression: str) -> List[Tuple[str, str]]:
    calls: List[Tuple[str, str]] = []
    for match in OPERATOR_RE.finditer(expression):
        operator = match.group(1)
        open_index = expression.find("(", match.start())
        close_index = _matching_paren_index(expression, open_index)
        if close_index is not None:
            calls.append((operator, expression[open_index + 1 : close_index]))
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


def _operators(expression: str) -> List[str]:
    return [match.group(1) for match in OPERATOR_RE.finditer(expression or "")]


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


def _nesting_depth(expression: str) -> int:
    depth = 0
    max_depth = 0
    for char in expression:
        if char == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif char == ")":
            depth -= 1
    return max_depth


def _normalize_expression(value: Any) -> Optional[str]:
    if not value:
        return None
    return re.sub(r"\s+", "", str(value).lower())


def _input_files_read(input_status: Dict[str, Dict[str, Any]]) -> List[str]:
    return [
        str(status["path"])
        for _, status in sorted(input_status.items())
        if status.get("status") in {"ok", "empty"}
    ]


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


def _safe_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _dedupe_ordered(values: Iterable[str]) -> List[str]:
    seen = set()
    output = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return output


if __name__ == "__main__":
    raise SystemExit(main())
