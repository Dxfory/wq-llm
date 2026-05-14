"""Build a manual-only simulation queue from safe settings variants."""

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
    "safe_plan": ROOT / "generation_two" / "memory" / "settings_variant_safe_run_plan.jsonl",
    "policy": ROOT / "generation_two" / "memory" / "generation_policy.json",
    "research_report": ROOT / "generation_two" / "reports" / "research_state_report.json",
    "out": ROOT / "generation_two" / "memory" / "settings_variant_manual_sim_queue.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "settings_variant_manual_sim_queue.md",
}

FORBIDDEN_OPERATORS = {
    "quantile",
    "trade_when",
    "self_corr",
    "ts_backfill",
    "bucket",
    "power",
    "signed_power",
}
FORBIDDEN_PREFIXES = ("group_", "vec_", "reduce_")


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


def build_manual_sim_queue(
    *,
    paths: Dict[str, str | Path],
    max_items: int = 14,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    safe_records, safe_status = safe_read_jsonl(paths["safe_plan"])
    policy_payload, policy_status = safe_read_json(paths["policy"])
    research_payload, research_status = safe_read_json(paths["research_report"])
    input_status = {
        "safe_plan": safe_status,
        "policy": policy_status,
        "research_report": research_status,
    }

    skipped_reasons: Counter[str] = Counter()
    eligible: List[Dict[str, Any]] = []
    for index, record in enumerate(safe_records, start=1):
        ok, reason = _is_queue_eligible(record)
        if not ok:
            skipped_reasons[reason] += 1
            continue
        eligible.append({**record, "_source_index": index})

    queued_at = generated_at(seed)
    selected = sorted(eligible, key=_sort_key)[: max(0, max_items)]
    if len(eligible) > len(selected):
        skipped_reasons["not_selected_due_to_max_items"] += len(eligible) - len(selected)

    queue_records = [_queue_record(record, index, queued_at) for index, record in enumerate(selected, start=1)]
    summary = _summary(
        queue_records=queue_records,
        total_records=len(safe_records),
        skipped_reasons=skipped_reasons,
        input_status=input_status,
        policy_payload=policy_payload,
        research_payload=research_payload,
        max_items=max_items,
        seed=seed,
    )
    return queue_records, summary


def render_markdown_summary(summary: Dict[str, Any]) -> str:
    lines = [
        "# Settings Variant Manual Simulation Queue",
        "",
        "## Counts",
        "",
        f"- queue_count: {summary.get('queue_count', 0)}",
        f"- skipped_count: {summary.get('skipped_count', 0)}",
        f"- total_records_read: {summary.get('total_records_read', 0)}",
        f"- max_items: {summary.get('max_items', 0)}",
        "",
        "## Alpha IDs",
        "",
    ]
    alpha_ids = summary.get("alpha_ids") or []
    lines.extend(_markdown_bullets(alpha_ids))
    lines.extend(["", "## Proposed Settings Distribution", ""])
    lines.extend(_markdown_counter(summary.get("proposed_settings_distribution")))
    lines.extend(["", "## Skipped Reasons", ""])
    lines.extend(_markdown_counter(summary.get("skipped_reasons")))
    lines.extend(["", "## Risk Warnings", ""])
    lines.extend(_markdown_bullets(summary.get("risk_warnings") or []))
    lines.extend(["", "## Manual Checklist Before Simulation", ""])
    lines.extend(
        _markdown_bullets(
            [
                "Review each queued expression and proposed_settings manually.",
                "Confirm this queue was generated from safety_validation_status=safe_to_test_later records.",
                "Confirm auto_submit_allowed=false and auto_simulate_allowed=false for every item.",
                "Run only a tiny manual batch after explicit approval; compare each variant with its original alpha.",
            ]
        )
    )
    lines.extend(["", "## Do Not Auto-Submit", ""])
    lines.append("- Do not auto-submit or auto-simulate this queue. This file is a manual review queue only.")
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
    parser = argparse.ArgumentParser(description="Build a manual simulation queue from safe settings variants.")
    parser.add_argument("--safe-plan", default=str(DEFAULTS["safe_plan"]))
    parser.add_argument("--policy", default=str(DEFAULTS["policy"]))
    parser.add_argument("--research-report", default=str(DEFAULTS["research_report"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--max-items", type=int, default=14)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    paths = {
        "safe_plan": args.safe_plan,
        "policy": args.policy,
        "research_report": args.research_report,
    }
    queue_records, summary = build_manual_sim_queue(paths=paths, max_items=args.max_items, seed=args.seed)
    write_jsonl(args.out, queue_records)
    write_text(args.summary_out, render_markdown_summary(summary))
    print(f"Settings variant manual simulation queue written: {args.out}")
    print(f"Settings variant manual simulation queue summary written: {args.summary_out}")
    print(f"Queue count: {summary['queue_count']}")
    print(f"Skipped count: {summary['skipped_count']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _is_queue_eligible(record: Dict[str, Any]) -> Tuple[bool, str]:
    expression = str(record.get("expression") or record.get("template") or "").strip()
    if record.get("safety_validation_status") != "safe_to_test_later":
        return False, "not_safe_to_test_later"
    if record.get("safety_status") != "planned_only":
        return False, "not_planned_only"
    if record.get("do_not_submit_directly") is not True:
        return False, "do_not_submit_directly_not_true"
    if not expression:
        return False, "missing_expression"
    if not isinstance(record.get("proposed_settings"), dict) or not record.get("proposed_settings"):
        return False, "missing_proposed_settings"
    if _has_unreplaced_placeholder(expression):
        return False, "unreplaced_placeholder"
    forbidden = _forbidden_operator(expression)
    if forbidden:
        return False, forbidden
    if not record.get("alpha_id"):
        return False, "missing_alpha_id"
    return True, ""


def _queue_record(record: Dict[str, Any], index: int, queued_at: str) -> Dict[str, Any]:
    expression = record.get("expression") or record.get("template")
    return {
        "queue_id": f"settings_variant_manual_queue_{index:04d}",
        "alpha_id": record.get("alpha_id"),
        "source_run_plan_id": record.get("run_plan_id"),
        "expression": expression,
        "template": record.get("template") or expression,
        "current_settings": record.get("current_settings") if isinstance(record.get("current_settings"), dict) else {},
        "proposed_settings": record.get("proposed_settings") or {},
        "quality_score": record.get("quality_score"),
        "risk_score": record.get("risk_score"),
        "feedback_labels": record.get("feedback_labels") if isinstance(record.get("feedback_labels"), list) else [],
        "expected_effect": record.get("expected_effect"),
        "manual_review_required": True,
        "ready_for_manual_simulation": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "queue_reason": "safety-validated settings variant queued for manual review only; no automatic simulation or submission allowed",
        "queued_at": queued_at,
    }


def _summary(
    *,
    queue_records: Sequence[Dict[str, Any]],
    total_records: int,
    skipped_reasons: Counter[str],
    input_status: Dict[str, Dict[str, Any]],
    policy_payload: Any,
    research_payload: Any,
    max_items: int,
    seed: Optional[int],
) -> Dict[str, Any]:
    warnings = _input_warnings(input_status)
    if isinstance(policy_payload, dict) and policy_payload.get("policy_status") == "blocked":
        warnings.append("Generation policy is blocked; this queue remains manual-only.")
    if isinstance(research_payload, dict) and research_payload.get("blocking_issues"):
        warnings.append("Research state has blocking issues; do not automate simulation from this queue.")
    warnings.append("No WorldQuant API, submission, simulation, database, or generation runtime action is performed.")
    return {
        "generated_at": generated_at(seed),
        "queue_count": len(queue_records),
        "skipped_count": sum(skipped_reasons.values()),
        "total_records_read": total_records,
        "max_items": max_items,
        "alpha_ids": sorted({str(record.get("alpha_id")) for record in queue_records if record.get("alpha_id")}),
        "proposed_settings_distribution": _settings_distribution(queue_records),
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "input_file_status": input_status,
        "risk_warnings": _dedupe_sorted(warnings),
    }


def _settings_distribution(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for record in records:
        settings = record.get("proposed_settings") or {}
        if isinstance(settings, dict):
            neutralization = settings.get("neutralization", "unknown")
            decay = settings.get("decay", "unknown")
            truncation = settings.get("truncation", "unknown")
            counter[f"neutralization={neutralization}; decay={decay}; truncation={truncation}"] += 1
    return {key: counter[key] for key in sorted(counter)}


def _sort_key(record: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        str(record.get("alpha_id") or ""),
        str(record.get("run_plan_id") or ""),
        str(record.get("source_run_plan_id") or ""),
        int(record.get("_source_index") or 0),
    )


def _has_unreplaced_placeholder(expression: str) -> bool:
    return bool(re.search(r"\b(operator|data_field)\d*\b", expression, flags=re.IGNORECASE))


def _forbidden_operator(expression: str) -> Optional[str]:
    operators = [match.group(1).lower() for match in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", expression)]
    for operator in operators:
        if operator in FORBIDDEN_OPERATORS:
            return f"forbidden_operator:{operator}"
        if operator.startswith(FORBIDDEN_PREFIXES):
            return f"forbidden_operator_prefix:{operator}"
    return None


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
