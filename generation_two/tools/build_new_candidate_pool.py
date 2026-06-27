"""Build a conservative planned-only candidate pool from semantic validation.

This sidecar tool does not submit, simulate, call APIs, or touch databases.
Only semantic ``pass`` rows are selected. ``review`` and ``blocked`` rows stay
out of the pool until a later manual or policy decision promotes them.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "semantic_results": ROOT / "generation_two" / "memory" / "semantic_alpha_validation_results.jsonl",
    "plans": ROOT / "generation_two" / "memory" / "seed_quality_improvement_plan.jsonl",
    "out": ROOT / "generation_two" / "memory" / "new_candidate_pool.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "new_candidate_pool_summary.md",
}


def safe_read_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = Path(path)
    status: dict[str, Any] = {
        "path": str(path),
        "status": "missing",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }
    if not path.exists():
        return [], status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return [], status

    records: list[dict[str, Any]] = []
    malformed = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(value, dict):
            malformed += 1
            continue
        records.append(value)

    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = malformed
    return records, status


def build_new_candidate_pool(
    *,
    semantic_results: str | Path,
    plans: str | Path,
    max_candidates: int = 30,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    semantic_rows, semantic_status = safe_read_jsonl(semantic_results)
    plan_rows, plan_status = safe_read_jsonl(plans)
    plan_by_id = {str(row.get("plan_id")): row for row in plan_rows if row.get("plan_id")}
    created_at = generated_at(seed)

    selected: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    seen_expressions: set[str] = set()

    for semantic_row in semantic_rows:
        skip_reason = _skip_reason(semantic_row)
        expression = str(semantic_row.get("expression") or "").strip()
        normalized_expression = _normalize_expression(expression)

        if not skip_reason and not normalized_expression:
            skip_reason = "missing_expression"
        if not skip_reason and normalized_expression in seen_expressions:
            skip_reason = "duplicate_expression"
        if not skip_reason and len(selected) >= max_candidates:
            skip_reason = "not_selected_due_to_max_candidates"

        if skip_reason:
            skipped[skip_reason] += 1
            continue

        plan = plan_by_id.get(str(semantic_row.get("plan_id")), {})
        selected.append(_candidate_record(semantic_row, plan, len(selected) + 1, created_at))
        seen_expressions.add(normalized_expression)

    summary = build_summary(
        records=selected,
        semantic_rows=semantic_rows,
        skipped=skipped,
        semantic_status=semantic_status,
        plan_status=plan_status,
        max_candidates=max_candidates,
        seed=seed,
    )
    return selected, summary


def build_summary(
    *,
    records: Sequence[dict[str, Any]],
    semantic_rows: Sequence[dict[str, Any]],
    skipped: Counter[str],
    semantic_status: dict[str, Any],
    plan_status: dict[str, Any],
    max_candidates: int,
    seed: int | None,
) -> dict[str, Any]:
    semantic_status_distribution = Counter(str(row.get("status") or "unknown") for row in semantic_rows)
    field_family_distribution = Counter(str(row.get("field_family") or "unknown") for row in records)
    return {
        "generated_at": generated_at(seed),
        "builder_version": "new_candidate_pool_v1",
        "input_file_status": {
            "semantic_results": semantic_status,
            "plans": plan_status,
        },
        "total_semantic_rows_read": len(semantic_rows),
        "selected_candidate_count": len(records),
        "max_candidates": max_candidates,
        "semantic_status_distribution": {
            key: semantic_status_distribution[key] for key in sorted(semantic_status_distribution)
        },
        "field_family_distribution": {
            key: field_family_distribution[key] for key in sorted(field_family_distribution)
        },
        "skipped_reason_distribution": {key: skipped[key] for key in sorted(skipped)},
        "sidecar_only": True,
        "manual_review_required": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "next_step": "Use this pool as evidence for later planned-only candidate design; do not simulate automatically.",
        "risk_warnings": [
            "Only semantic pass rows are selected; review and blocked rows remain excluded.",
            "This is not a simulation queue.",
            "No API, submission, simulation, database, or runtime generation action was performed.",
        ],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# New Candidate Pool Summary",
        "",
        "## Summary",
        "",
        f"- generated_at: {summary.get('generated_at')}",
        f"- builder_version: {summary.get('builder_version')}",
        f"- total_semantic_rows_read: {summary.get('total_semantic_rows_read', 0)}",
        f"- selected_candidate_count: {summary.get('selected_candidate_count', 0)}",
        f"- sidecar_only: {summary.get('sidecar_only')}",
        f"- auto_submit_allowed: {summary.get('auto_submit_allowed')}",
        f"- auto_simulate_allowed: {summary.get('auto_simulate_allowed')}",
        f"- next_step: {summary.get('next_step')}",
        "",
        "## Semantic Status Distribution",
        "",
    ]
    _append_distribution(lines, summary.get("semantic_status_distribution"))
    lines.extend(["", "## Field Family Distribution", ""])
    _append_distribution(lines, summary.get("field_family_distribution"))
    lines.extend(["", "## Skipped Reason Distribution", ""])
    _append_distribution(lines, summary.get("skipped_reason_distribution"))
    lines.extend(["", "## Warnings", ""])
    for warning in summary.get("risk_warnings", []):
        lines.append(f"- {warning}")
    return "\n".join(lines) + "\n"


def write_jsonl(path: str | Path, records: Sequence[dict[str, Any]]) -> Path:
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
    try:
        tmp_path.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp_path, out_path)
    except PermissionError:
        out_path.write_text(text, encoding="utf-8", newline="\n")
    return out_path


def generated_at(seed: int | None) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _candidate_record(
    semantic_row: dict[str, Any],
    plan: dict[str, Any],
    index: int,
    created_at: str,
) -> dict[str, Any]:
    expression = str(semantic_row.get("expression") or "").strip()
    return {
        "new_candidate_id": f"new_candidate_{index:04d}",
        "source_semantic_candidate_id": semantic_row.get("candidate_id"),
        "plan_id": semantic_row.get("plan_id"),
        "source_alpha_id": semantic_row.get("source_alpha_id") or plan.get("source_alpha_id"),
        "expression": expression,
        "normalized_expression": _normalize_expression(expression),
        "field_family": semantic_row.get("field_family") or plan.get("primary_field_family"),
        "semantic_status": semantic_row.get("status"),
        "semantic_reasons": list(semantic_row.get("reasons") or []),
        "semantic_warnings": list(semantic_row.get("warnings") or []),
        "source_expression": plan.get("source_expression"),
        "variant_type": plan.get("variant_type"),
        "source_action": plan.get("source_action"),
        "expected_effect": plan.get("expected_effect"),
        "structure_family_key": plan.get("structure_family_key"),
        "quality_score": _number(plan.get("quality_score")),
        "risk_score": _number(plan.get("risk_score")),
        "candidate_pool_status": "planned_only",
        "simulation_mode": "not_queued",
        "manual_review_required": True,
        "do_not_submit_directly": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "created_at": created_at,
    }


def _skip_reason(row: dict[str, Any]) -> str:
    status = str(row.get("status") or "unknown")
    if status != "pass":
        return f"semantic_status_{status}"
    if row.get("auto_submit_allowed") is True:
        return "semantic_auto_submit_allowed_true"
    if row.get("auto_simulate_allowed") is True:
        return "semantic_auto_simulate_allowed_true"
    if row.get("reasons"):
        return "semantic_reasons_present"
    return ""


def _normalize_expression(expression: str) -> str:
    return re.sub(r"\s+", "", str(expression or "").lower())


def _number(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _append_distribution(lines: list[str], distribution: Any) -> None:
    if isinstance(distribution, dict) and distribution:
        for key in sorted(distribution):
            lines.append(f"- {key}: {distribution[key]}")
    else:
        lines.append("- None.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a conservative planned-only candidate pool.")
    parser.add_argument("--semantic-results", default=str(DEFAULTS["semantic_results"]))
    parser.add_argument("--plans", default=str(DEFAULTS["plans"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--max-candidates", type=int, default=30)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    records, summary = build_new_candidate_pool(
        semantic_results=args.semantic_results,
        plans=args.plans,
        max_candidates=args.max_candidates,
        seed=args.seed,
    )
    write_jsonl(args.out, records)
    write_text(args.summary_out, render_markdown(summary))
    print(f"New candidate pool written: {args.out}")
    print(f"New candidate pool summary written: {args.summary_out}")
    print(f"Selected candidate count: {summary['selected_candidate_count']}")
    print(f"Skipped reasons: {summary['skipped_reason_distribution']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
