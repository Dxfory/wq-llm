"""Build a controlled simulation queue from seed quality safe candidates.

This sidecar emits queue JSONL and a Markdown summary only. It does not call
WorldQuant APIs, submit alphas, simulate alphas, touch databases, or modify
runtime generation behavior.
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
    "safe_queue": ROOT / "generation_two" / "memory" / "seed_quality_safe_sim_queue.jsonl",
    "policy": ROOT / "generation_two" / "memory" / "controlled_simulation_policy.json",
    "out": ROOT / "generation_two" / "memory" / "controlled_simulation_queue.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "controlled_simulation_queue_summary.md",
}

DEFAULT_SETTINGS = {
    "language": "Fast Expression",
    "instrument_type": "Equity",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "neutralization": "SECTOR",
    "decay": 0,
    "pasteurization": "On",
    "truncation": 0.08,
}

TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
OPERATOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
PLACEHOLDER_RE = re.compile(r"(<\s*field\s*>|\{\s*field\s*\}|\b(?:OPERATOR|DATA_FIELD)[A-Za-z0-9_]*\b)")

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
FORBIDDEN_PREFIXES = ("group_", "vec_", "reduce_")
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


def build_controlled_simulation_queue(
    *,
    paths: Dict[str, str | Path],
    max_items: int = 10,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    source_records, queue_status = safe_read_jsonl(paths["safe_queue"])
    policy_payload, policy_status = safe_read_json(paths["policy"])
    policy = policy_payload if isinstance(policy_payload, dict) else {}
    input_status = {"safe_queue": queue_status, "policy": policy_status}

    skipped_reasons: Counter[str] = Counter()
    eligible: List[Dict[str, Any]] = []
    seen_expressions: set[str] = set()
    for index, record in enumerate(source_records, start=1):
        reasons = _record_block_reasons(record, policy)
        normalized = _normalize_expression(record.get("proposed_variant_expression") or record.get("expression"))
        if not reasons and normalized in seen_expressions:
            reasons = ["duplicate_expression"]
        if reasons:
            for reason in reasons:
                skipped_reasons[reason] += 1
            continue
        if normalized:
            seen_expressions.add(normalized)
        eligible.append({**record, "_source_index": index})

    selected = sorted(eligible, key=_sort_key)[: max(0, max_items)]
    if len(eligible) > len(selected):
        skipped_reasons["not_selected_due_to_max_items"] += len(eligible) - len(selected)

    queued_at = generated_at(seed)
    queue_records = [_queue_record(record, index, queued_at, policy) for index, record in enumerate(selected, start=1)]
    summary = _summary(
        queue_records=queue_records,
        total_records=len(source_records),
        skipped_reasons=skipped_reasons,
        input_status=input_status,
        policy=policy,
        max_items=max_items,
        seed=seed,
    )
    return queue_records, summary


def render_markdown_summary(summary: Dict[str, Any]) -> str:
    lines = [
        "# Controlled Simulation Queue",
        "",
        "## Counts",
        "",
        f"- queue_count: {summary.get('queue_count', 0)}",
        f"- skipped_count: {summary.get('skipped_count', 0)}",
        f"- total_records_read: {summary.get('total_records_read', 0)}",
        f"- max_items: {summary.get('max_items', 0)}",
        "",
        "## Policy",
        "",
        f"- policy_status: {summary.get('policy_status')}",
        f"- max_concurrent_simulations: {summary.get('max_concurrent_simulations')}",
        f"- auto_submit_allowed: {str(summary.get('auto_submit_allowed')).lower()}",
        "",
        "## Source Alpha Distribution",
        "",
    ]
    lines.extend(_markdown_counter(summary.get("source_alpha_distribution")))
    lines.extend(["", "## Skipped Reasons", ""])
    lines.extend(_markdown_counter(summary.get("skipped_reasons")))
    lines.extend(["", "## Warnings", ""])
    lines.extend(_markdown_bullets(summary.get("risk_warnings") or []))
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
    try:
        tmp_path.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp_path, out_path)
    except PermissionError:
        out_path.write_text(text, encoding="utf-8", newline="\n")
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build controlled simulation queue sidecar.")
    parser.add_argument("--safe-queue", default=str(DEFAULTS["safe_queue"]))
    parser.add_argument("--policy", default=str(DEFAULTS["policy"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--max-items", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    queue_records, summary = build_controlled_simulation_queue(
        paths={"safe_queue": args.safe_queue, "policy": args.policy},
        max_items=args.max_items,
        seed=args.seed,
    )
    write_jsonl(args.out, queue_records)
    write_text(args.summary_out, render_markdown_summary(summary))
    print(f"Controlled simulation queue written: {args.out}")
    print(f"Controlled simulation queue summary written: {args.summary_out}")
    print(f"Queue count: {summary['queue_count']}")
    print(f"Auto submit allowed: {summary['auto_submit_allowed']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _record_block_reasons(record: Dict[str, Any], policy: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    expression = str(record.get("proposed_variant_expression") or record.get("expression") or "").strip()
    if policy.get("policy_status") not in (None, "", "controlled_simulation"):
        reasons.append("policy_not_controlled_simulation")
    if policy.get("auto_submit_allowed") is True:
        reasons.append("policy_auto_submit_allowed_true")
    if record.get("safety_validation_status") != "safe_to_test_later":
        reasons.append("not_safe_to_test_later")
    if not record.get("safe_queue_id"):
        reasons.append("missing_safe_queue_id")
    if not record.get("source_alpha_id"):
        reasons.append("missing_source_alpha_id")
    if not expression:
        reasons.append("missing_expression")
    if expression:
        reasons.extend(validate_expression(expression))
    return _dedupe_ordered(reasons)


def validate_expression(expression: str) -> List[str]:
    reasons: List[str] = []
    normalized = expression.lower()
    tokens = {token.lower() for token in TOKEN_RE.findall(expression)}
    operators = _operators(expression)
    if PLACEHOLDER_RE.search(expression):
        reasons.append("unreplaced_placeholder")
    if not _balanced_parentheses(expression):
        reasons.append("malformed_parentheses")
    for term in FORBIDDEN_TERMS:
        if term in tokens or re.search(rf"\b{re.escape(term)}\s*\(", normalized):
            reasons.append(f"hard_block:{term}")
    for token in tokens:
        for prefix in FORBIDDEN_PREFIXES:
            if token.startswith(prefix):
                reasons.append(f"hard_block:{prefix}*")
    reasons.extend(_malformed_call_reasons(expression, operators))
    return _dedupe_ordered(reasons)


def _queue_record(record: Dict[str, Any], index: int, queued_at: str, policy: Dict[str, Any]) -> Dict[str, Any]:
    expression = str(record.get("proposed_variant_expression") or record.get("expression") or "").strip()
    return {
        "queue_id": f"controlled_simulation_queue_{index:04d}",
        "expression": expression,
        "settings": dict(DEFAULT_SETTINGS),
        "source_alpha_id": record.get("source_alpha_id"),
        "safe_queue_id": record.get("safe_queue_id"),
        "status": "pending_simulation",
        "auto_simulate_allowed": policy.get("auto_simulate_allowed") is True,
        "auto_submit_allowed": False,
        "manual_review_required_before_submit": True,
        "reason": "safe_to_test_later seed quality candidate queued for controlled simulation only; Submit Alpha remains disabled",
        "queued_at": queued_at,
        "plan_id": record.get("plan_id"),
        "variant_type": record.get("variant_type"),
        "quality_score": record.get("quality_score"),
        "risk_score": record.get("risk_score"),
        "primary_field_family": record.get("primary_field_family"),
        "structure_family_key": record.get("structure_family_key"),
    }


def _summary(
    *,
    queue_records: Sequence[Dict[str, Any]],
    total_records: int,
    skipped_reasons: Counter[str],
    input_status: Dict[str, Dict[str, Any]],
    policy: Dict[str, Any],
    max_items: int,
    seed: Optional[int],
) -> Dict[str, Any]:
    warnings = _input_warnings(input_status)
    warnings.append("Controlled queue only; no WorldQuant API, submission, simulation, database, or runtime generation action was performed.")
    warnings.append("Submit Alpha is disabled for every queued record.")
    if policy.get("policy_status") != "controlled_simulation":
        warnings.append("Policy is not controlled_simulation; queue records will be blocked until policy is rebuilt.")
    return {
        "generated_at": generated_at(seed),
        "queue_count": len(queue_records),
        "skipped_count": sum(skipped_reasons.values()),
        "total_records_read": total_records,
        "max_items": max_items,
        "policy_status": policy.get("policy_status"),
        "max_concurrent_simulations": policy.get("max_concurrent_simulations"),
        "auto_submit_allowed": False,
        "source_alpha_distribution": _counter(record.get("source_alpha_id") for record in queue_records),
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "input_file_status": input_status,
        "settings": dict(DEFAULT_SETTINGS),
        "risk_warnings": _dedupe_sorted(warnings),
    }


def _malformed_call_reasons(expression: str, operators: Sequence[str]) -> List[str]:
    reasons: List[str] = []
    for operator, args_text in _function_calls(expression):
        op = operator.lower()
        args = _split_top_level_args(args_text)
        if op in UNARY_OPERATORS and len(args) != 1:
            reasons.append(f"malformed_call:{op}")
        if op in BINARY_OPERATORS and len(args) < 2:
            reasons.append(f"malformed_call:{op}")
        if op in WINDOW_OPERATORS and len(args) != 2:
            reasons.append(f"malformed_call:{op}")
    if operators and not _balanced_parentheses(expression):
        reasons.append("malformed_expression")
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
    return [match.group(1).lower() for match in OPERATOR_RE.finditer(expression or "")]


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


def _sort_key(record: Dict[str, Any]) -> Tuple[str, str, int]:
    return (
        str(record.get("safe_queue_id") or ""),
        str(record.get("source_alpha_id") or ""),
        int(record.get("_source_index") or 0),
    )


def _normalize_expression(value: Any) -> Optional[str]:
    if not value:
        return None
    return re.sub(r"\s+", "", str(value).lower())


def _input_warnings(input_status: Dict[str, Dict[str, Any]]) -> List[str]:
    warnings: List[str] = []
    for name, status in sorted(input_status.items()):
        if status.get("status") in {"missing", "empty", "malformed"}:
            warnings.append(f"{name} is {status.get('status')}")
        if status.get("malformed_lines"):
            warnings.append(f"{name} skipped {status.get('malformed_lines')} malformed JSONL line(s)")
    return warnings


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


def _counter(values: Iterable[Any]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for value in values:
        if value not in (None, ""):
            counter[str(value)] += 1
    return {key: counter[key] for key in sorted(counter)}


def _dedupe_ordered(values: Sequence[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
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
