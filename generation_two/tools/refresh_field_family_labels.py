"""Refresh field-family labels into a sidecar audit file.

The tool reads planned-only candidate rows, extracts fields from expressions,
uses the unified sidecar classifier, and writes refreshed labels separately.
It never rewrites the input pool, submits, simulates, calls APIs, or touches DBs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[2]
CLASSIFIER_PATH = ROOT / "generation_two" / "core" / "field_family_classifier.py"
SPEC = importlib.util.spec_from_file_location("_wq_field_family_classifier", CLASSIFIER_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Could not load field family classifier from {CLASSIFIER_PATH}")
CLASSIFIER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLASSIFIER)

classify_field_family = CLASSIFIER.classify_field_family
primary_field_family = CLASSIFIER.primary_field_family
UNKNOWN = CLASSIFIER.UNKNOWN

DEFAULTS = {
    "candidates": ROOT / "generation_two" / "memory" / "new_candidate_pool.jsonl",
    "out": ROOT / "generation_two" / "memory" / "field_family_label_refresh.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "field_family_label_refresh_summary.md",
}

IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
NON_FIELD_TOKENS = {
    "abs",
    "add",
    "and",
    "divide",
    "equal",
    "greater",
    "if_else",
    "less",
    "log",
    "max",
    "min",
    "multiply",
    "nan",
    "normalize",
    "not",
    "or",
    "rank",
    "reverse",
    "scale",
    "sign",
    "sqrt",
    "subtract",
    "ts_arg_max",
    "ts_arg_min",
    "ts_corr",
    "ts_covariance",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_regression",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
    "winsorize",
    "zscore",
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


def refresh_field_family_labels(
    *,
    candidates: str | Path,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records, input_status = safe_read_jsonl(candidates)
    generated = generated_at(seed)
    rows = [_refresh_record(record, index, generated) for index, record in enumerate(records, start=1)]
    summary = build_summary(rows=rows, input_status=input_status, seed=seed)
    return rows, summary


def build_summary(
    *,
    rows: Sequence[dict[str, Any]],
    input_status: dict[str, Any],
    seed: int | None,
) -> dict[str, Any]:
    canonical_distribution = Counter(str(row.get("canonical_field_family") or UNKNOWN) for row in rows)
    old_distribution = Counter(str(row.get("old_field_family") or UNKNOWN) for row in rows)
    changed_count = sum(1 for row in rows if row.get("field_family_changed") is True)
    review_count = sum(1 for row in rows if row.get("review_reasons"))
    unknown_fields: list[str] = []
    for row in rows:
        for field in row.get("unknown_fields") or []:
            if field not in unknown_fields:
                unknown_fields.append(field)
            if len(unknown_fields) >= 10:
                break
    return {
        "generated_at": generated_at(seed),
        "refresh_version": "field_family_label_refresh_v1",
        "input_file_status": input_status,
        "total_records_read": len(rows),
        "changed_count": changed_count,
        "review_count": review_count,
        "old_field_family_distribution": {
            key: old_distribution[key] for key in sorted(old_distribution)
        },
        "canonical_field_family_distribution": {
            key: canonical_distribution[key] for key in sorted(canonical_distribution)
        },
        "unknown_field_examples": unknown_fields,
        "sidecar_only": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "classifier": {
            "module": "generation_two.core.field_family_classifier",
            "function": "primary_field_family",
        },
        "risk_warnings": [
            "This refresh report does not rewrite the candidate pool.",
            "Review unknown fields before any generation integration.",
            "No API, submission, simulation, database, or runtime generation action was performed.",
        ],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Field Family Label Refresh Summary",
        "",
        "## Summary",
        "",
        f"- generated_at: {summary.get('generated_at')}",
        f"- refresh_version: {summary.get('refresh_version')}",
        f"- total_records_read: {summary.get('total_records_read', 0)}",
        f"- changed_count: {summary.get('changed_count', 0)}",
        f"- review_count: {summary.get('review_count', 0)}",
        f"- sidecar_only: {summary.get('sidecar_only')}",
        f"- auto_submit_allowed: {summary.get('auto_submit_allowed')}",
        f"- auto_simulate_allowed: {summary.get('auto_simulate_allowed')}",
        "",
        "## Canonical Field Family Distribution",
        "",
    ]
    _append_distribution(lines, summary.get("canonical_field_family_distribution"))
    lines.extend(["", "## Old Field Family Distribution", ""])
    _append_distribution(lines, summary.get("old_field_family_distribution"))
    lines.extend(["", "## Unknown Field Examples", ""])
    unknowns = summary.get("unknown_field_examples") or []
    if unknowns:
        lines.extend(f"- {field}" for field in unknowns)
    else:
        lines.append("- None.")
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


def _refresh_record(record: dict[str, Any], index: int, generated_at_value: str) -> dict[str, Any]:
    expression = str(record.get("expression") or record.get("proposed_variant_expression") or "")
    fields = extract_fields(expression)
    canonical = primary_field_family(fields) if fields else UNKNOWN
    old_family = record.get("field_family") or record.get("primary_field_family") or UNKNOWN
    old_normalized = _normalize_family(old_family)
    old_raw = str(old_family or UNKNOWN).strip()
    unknown_fields = [field for field in fields if classify_field_family(field) == UNKNOWN]
    review_reasons: list[str] = []
    if unknown_fields:
        review_reasons.append("unknown_fields_present")
    if record.get("auto_submit_allowed") is True:
        review_reasons.append("input_auto_submit_allowed_true")
    if record.get("auto_simulate_allowed") is True:
        review_reasons.append("input_auto_simulate_allowed_true")
    return {
        "record_index": index,
        "record_id": record.get("new_candidate_id") or record.get("candidate_id") or record.get("plan_id") or record.get("queue_id"),
        "plan_id": record.get("plan_id"),
        "expression": expression,
        "fields": fields,
        "old_field_family": old_family,
        "old_field_family_normalized": old_normalized,
        "canonical_field_family": canonical,
        "field_family_changed": old_raw != canonical,
        "unknown_fields": unknown_fields,
        "review_reasons": review_reasons,
        "sidecar_only": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "generated_at": generated_at_value,
    }


def extract_fields(expression: str) -> list[str]:
    fields: list[str] = []
    for token in IDENTIFIER_RE.findall(expression or ""):
        lower = token.lower()
        if lower in NON_FIELD_TOKENS:
            continue
        if lower.isdigit():
            continue
        if token not in fields:
            fields.append(token)
    return fields


def _normalize_family(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or UNKNOWN).strip().lower()).strip("_") or UNKNOWN


def _append_distribution(lines: list[str], distribution: Any) -> None:
    if isinstance(distribution, dict) and distribution:
        for key in sorted(distribution):
            lines.append(f"- {key}: {distribution[key]}")
    else:
        lines.append("- None.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh field-family labels into sidecar outputs.")
    parser.add_argument("--candidates", default=str(DEFAULTS["candidates"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    rows, summary = refresh_field_family_labels(candidates=args.candidates, seed=args.seed)
    write_jsonl(args.out, rows)
    write_text(args.summary_out, render_markdown(summary))
    print(f"Field family label refresh written: {args.out}")
    print(f"Field family label refresh summary written: {args.summary_out}")
    print(f"Total records read: {summary['total_records_read']}")
    print(f"Changed count: {summary['changed_count']}")
    print(f"Review count: {summary['review_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
