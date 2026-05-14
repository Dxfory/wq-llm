"""Validate planning-only settings variant records before any manual run."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "run_plan": ROOT / "generation_two" / "memory" / "settings_variant_run_plan.jsonl",
    "policy": ROOT / "generation_two" / "memory" / "generation_policy.json",
    "research_report": ROOT / "generation_two" / "reports" / "research_state_report.json",
    "safe_out": ROOT / "generation_two" / "memory" / "settings_variant_safe_run_plan.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "settings_variant_safety_report.md",
}

BLOCKED_OPERATORS = {
    "self_corr",
    "ts_backfill",
    "bucket",
    "trade_when",
    "power",
    "signed_power",
    "quantile",
}
BLOCKED_PREFIXES = ("reduce_", "vec_", "group_")
KNOWN_OPERATORS = {
    "abs",
    "add",
    "and",
    "divide",
    "inverse",
    "log",
    "multiply",
    "rank",
    "reverse",
    "scale",
    "sqrt",
    "subtract",
    "to_nan",
    "ts_corr",
    "ts_covariance",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
    "winsorize",
    "zscore",
}
UNARY_OPERATORS = {"abs", "inverse", "log", "rank", "reverse", "sqrt", "zscore"}
BINARY_OPERATORS = {"add", "divide", "multiply", "subtract"}
MODEL_TOKENS = ("mdl", "model", "qes", "sinc", "predict")
EVENT_FIELD_TOKENS = ("event", "news", "transcript", "call_", "conference")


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


def validate_settings_variant_run_plan(
    *,
    paths: Dict[str, str | Path],
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    records, run_status = safe_read_jsonl(paths["run_plan"])
    policy_payload, policy_status = safe_read_json(paths["policy"])
    research_payload, research_status = safe_read_json(paths["research_report"])
    input_status = {
        "run_plan": run_status,
        "policy": policy_status,
        "research_report": research_status,
    }
    validated_at = generated_at(seed)
    safe_records: List[Dict[str, Any]] = []
    classifications: List[Dict[str, Any]] = []

    for index, record in enumerate(records, start=1):
        status, reasons = classify_record(record)
        item = {
            "record_index": index,
            "run_plan_id": record.get("run_plan_id"),
            "alpha_id": record.get("alpha_id"),
            "status": status,
            "reasons": reasons,
        }
        classifications.append(item)
        if status == "safe_to_test_later":
            safe_records.append(
                {
                    **record,
                    "safety_validation_status": status,
                    "safety_validation_reasons": reasons,
                    "validated_at": validated_at,
                }
            )

    summary = build_summary(
        records=records,
        classifications=classifications,
        input_status=input_status,
        policy_payload=policy_payload,
        research_payload=research_payload,
        seed=seed,
    )
    return safe_records, summary


def classify_record(record: Dict[str, Any]) -> Tuple[str, List[str]]:
    blocked: List[str] = []
    review: List[str] = []
    expression = str(record.get("expression") or record.get("template") or "").strip()
    proposed_settings = record.get("proposed_settings")

    if not expression:
        blocked.append("missing_expression")
    if not isinstance(proposed_settings, dict) or not proposed_settings:
        blocked.append("missing_proposed_settings")
    if not record.get("alpha_id"):
        review.append("missing_alpha_id")
    if record.get("safety_status") != "planned_only":
        blocked.append("not_planned_only")
    if record.get("do_not_submit_directly") is not True:
        blocked.append("do_not_submit_directly_not_true")
    if record.get("quality_score") is None or record.get("risk_score") is None:
        review.append("missing_quality_or_risk_metadata")

    if expression:
        expression_blocked, expression_review = validate_expression(expression)
        blocked.extend(expression_blocked)
        review.extend(expression_review)

    blocked = _dedupe_ordered(blocked)
    review = _dedupe_ordered(review)
    if blocked:
        return "blocked", blocked
    if review:
        return "manual_review", review
    return "safe_to_test_later", ["passes_settings_variant_safety_checks"]


def validate_expression(expression: str) -> Tuple[List[str], List[str]]:
    blocked: List[str] = []
    review: List[str] = []
    normalized = expression.lower()

    if re.search(r"\b(operator|data_field)\d*\b", normalized):
        blocked.append("unreplaced_placeholder")
    if any(token in normalized for token in EVENT_FIELD_TOKENS):
        blocked.append("event_input_field_detected")

    operators = _operator_calls(expression)
    for operator in operators:
        if operator in BLOCKED_OPERATORS:
            blocked.append(f"forbidden_operator:{operator}")
        if operator.startswith(BLOCKED_PREFIXES):
            blocked.append(f"forbidden_operator_prefix:{operator}")
        if operator.startswith("ts_") and operator not in KNOWN_OPERATORS and operator not in BLOCKED_OPERATORS:
            review.append(f"uncertain_operator:{operator}")
        elif operator not in KNOWN_OPERATORS and operator not in BLOCKED_OPERATORS and not operator.startswith(BLOCKED_PREFIXES):
            review.append(f"uncertain_operator:{operator}")

    malformed = _detect_malformed_calls(expression, operators)
    blocked.extend(malformed)

    if any(token in normalized for token in MODEL_TOKENS) and not blocked:
        review.append("model_qes_heavy_expression")
    if _max_parenthesis_depth(expression) > 5:
        review.append("unusual_expression_depth")
    if expression.count("(") != expression.count(")"):
        blocked.append("malformed_parentheses")

    return _dedupe_ordered(blocked), _dedupe_ordered(review)


def render_markdown_summary(summary: Dict[str, Any]) -> str:
    lines = [
        "# Settings Variant Safety Report",
        "",
        "## Counts",
        "",
        f"- total_records_read: {summary.get('total_records_read', 0)}",
        f"- safe_to_test_later_count: {summary.get('safe_to_test_later_count', 0)}",
        f"- manual_review_count: {summary.get('manual_review_count', 0)}",
        f"- blocked_count: {summary.get('blocked_count', 0)}",
        "",
        "## Blocked Reasons Distribution",
        "",
    ]
    lines.extend(_markdown_counter(summary.get("blocked_reasons_distribution")))
    lines.extend(["", "## Manual Review Reasons", ""])
    lines.extend(_markdown_counter(summary.get("manual_review_reasons_distribution")))
    lines.extend(["", "## Risk Warnings", ""])
    lines.extend(_markdown_bullets(summary.get("risk_warnings") or []))
    lines.extend(["", "## Reminder", ""])
    lines.append("- Do not submit automatically. This validator does not call the WorldQuant API, submit, simulate, or modify runtime generation behavior.")
    lines.extend(["", "## Recommended Next Step", ""])
    lines.append("- Manually review safe_to_test_later records, then run only a tiny controlled test batch outside this validator after explicit approval.")
    lines.append("")
    return "\n".join(lines)


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8", newline="\n")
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
    parser = argparse.ArgumentParser(description="Validate planning-only settings variants before any manual run.")
    parser.add_argument("--run-plan", default=str(DEFAULTS["run_plan"]))
    parser.add_argument("--policy", default=str(DEFAULTS["policy"]))
    parser.add_argument("--research-report", default=str(DEFAULTS["research_report"]))
    parser.add_argument("--safe-out", default=str(DEFAULTS["safe_out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    paths = {
        "run_plan": args.run_plan,
        "policy": args.policy,
        "research_report": args.research_report,
    }
    safe_records, summary = validate_settings_variant_run_plan(paths=paths, seed=args.seed)
    write_jsonl(args.safe_out, safe_records)
    write_text(args.summary_out, render_markdown_summary(summary))
    print(f"Settings variant safe run plan written: {args.safe_out}")
    print(f"Settings variant safety report written: {args.summary_out}")
    print(f"Total records read: {summary['total_records_read']}")
    print(f"Safe count: {summary['safe_to_test_later_count']}")
    print(f"Manual review count: {summary['manual_review_count']}")
    print(f"Blocked count: {summary['blocked_count']}")
    return 0


def build_summary(
    *,
    records: Sequence[Dict[str, Any]],
    classifications: Sequence[Dict[str, Any]],
    input_status: Dict[str, Dict[str, Any]],
    policy_payload: Any,
    research_payload: Any,
    seed: Optional[int],
) -> Dict[str, Any]:
    status_counts = Counter(item["status"] for item in classifications)
    blocked_reasons = Counter()
    review_reasons = Counter()
    for item in classifications:
        if item["status"] == "blocked":
            blocked_reasons.update(item["reasons"])
        elif item["status"] == "manual_review":
            review_reasons.update(item["reasons"])
    warnings = _input_warnings(input_status)
    if isinstance(policy_payload, dict) and policy_payload.get("policy_status") == "blocked":
        warnings.append("Generation policy is blocked; validated safe records are still for later manual testing only.")
    if isinstance(research_payload, dict) and research_payload.get("blocking_issues"):
        warnings.append("Research state has blocking issues; do not automate a settings run.")
    warnings.append("Validator writes only safe_to_test_later records and performs no API/submission/simulation action.")
    return {
        "generated_at": generated_at(seed),
        "total_records_read": len(records),
        "safe_to_test_later_count": status_counts.get("safe_to_test_later", 0),
        "manual_review_count": status_counts.get("manual_review", 0),
        "blocked_count": status_counts.get("blocked", 0),
        "blocked_reasons_distribution": dict(sorted(blocked_reasons.items())),
        "manual_review_reasons_distribution": dict(sorted(review_reasons.items())),
        "input_file_status": input_status,
        "risk_warnings": _dedupe_sorted(warnings),
    }


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _operator_calls(expression: str) -> List[str]:
    return _dedupe_ordered(match.group(1).lower() for match in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", expression))


def _detect_malformed_calls(expression: str, operators: Sequence[str]) -> List[str]:
    reasons: List[str] = []
    for operator in operators:
        args = _first_call_args(expression, operator)
        if args is None:
            continue
        count = len(_split_top_level_args(args))
        if operator in UNARY_OPERATORS and count != 1:
            reasons.append(f"malformed_unary_call:{operator}")
        if operator in BINARY_OPERATORS and count != 2:
            reasons.append(f"malformed_binary_call:{operator}")
    return reasons


def _first_call_args(expression: str, operator: str) -> Optional[str]:
    pattern = re.compile(rf"\b{re.escape(operator)}\s*\(", re.IGNORECASE)
    match = pattern.search(expression)
    if not match:
        return None
    start = match.end()
    depth = 1
    for index in range(start, len(expression)):
        char = expression[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return expression[start:index]
    return None


def _split_top_level_args(args: str) -> List[str]:
    if not args.strip():
        return []
    parts: List[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(args):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(args[start:index].strip())
            start = index + 1
    parts.append(args[start:].strip())
    return [part for part in parts if part]


def _max_parenthesis_depth(expression: str) -> int:
    depth = 0
    max_depth = 0
    for char in expression:
        if char == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif char == ")":
            depth = max(0, depth - 1)
    return max_depth


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


def _input_warnings(input_status: Dict[str, Dict[str, Any]]) -> List[str]:
    warnings: List[str] = []
    for name, status in sorted(input_status.items()):
        if status.get("status") in {"missing", "empty", "malformed"}:
            warnings.append(f"{name} is {status['status']}")
        if status.get("malformed_lines"):
            warnings.append(f"{name} skipped {status['malformed_lines']} malformed JSONL line(s)")
    return warnings


def _dedupe_ordered(values: Sequence[Any]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        text = str(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _dedupe_sorted(values: Sequence[str]) -> List[str]:
    return sorted({str(value) for value in values if value})


def _markdown_counter(counter: Any) -> List[str]:
    if not isinstance(counter, dict) or not counter:
        return ["- None."]
    return [f"- {key}: {counter[key]}" for key in sorted(counter)]


def _markdown_bullets(items: Sequence[str]) -> List[str]:
    if not items:
        return ["- None."]
    return [f"- {item}" for item in items]


if __name__ == "__main__":
    raise SystemExit(main())
