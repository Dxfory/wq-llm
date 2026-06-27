"""Build a simulate-only batch queue from Step 17 candidate pool records."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from generation_two.tools.build_batch_simulation_candidate_pool import (
        BASE_SETTINGS,
        TARGET_FIELD,
        TARGET_FIELD_FAMILY,
        validate_expression,
    )
except ModuleNotFoundError:  # pragma: no cover - CLI execution from repo root
    from build_batch_simulation_candidate_pool import BASE_SETTINGS, TARGET_FIELD, TARGET_FIELD_FAMILY, validate_expression


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "candidates": ROOT / "generation_two" / "memory" / "batch_simulation_candidate_pool.jsonl",
    "out": ROOT / "generation_two" / "memory" / "batch_simulation_queue.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "batch_simulation_queue_summary.md",
}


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
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(item, dict):
            malformed += 1
            continue
        item["_source_line_number"] = line_number
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = malformed
    return records, status


def build_batch_simulation_queue(
    *,
    candidates_path: str | Path,
    max_items: int = 500,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    candidate_records, candidate_status = safe_read_jsonl(candidates_path)
    skipped_reasons: Counter[str] = Counter()
    seen: set[Tuple[str, str]] = set()
    eligible: List[Dict[str, Any]] = []

    for record in candidate_records:
        reasons = _candidate_block_reasons(record)
        dedupe_key = (_normalize_expression(record.get("expression")), _settings_key(record.get("settings")))
        if not reasons and dedupe_key in seen:
            reasons = ["duplicate_expression_settings"]
        if reasons:
            for reason in reasons:
                skipped_reasons[reason] += 1
            continue
        seen.add(dedupe_key)
        enriched = dict(record)
        enriched["_queue_score"] = _queue_score(seed, enriched)
        eligible.append(enriched)

    selected = sorted(eligible, key=lambda item: (item.get("candidate_rank", 999999), item["_queue_score"], str(item.get("candidate_id"))))[
        : max(0, max_items)
    ]
    if len(eligible) > len(selected):
        skipped_reasons["not_selected_due_to_max_items"] += len(eligible) - len(selected)

    queued_at = generated_at(seed)
    queue_records = [_queue_record(record, index, queued_at) for index, record in enumerate(selected, start=1)]
    summary = _queue_summary(
        queue_records=queue_records,
        total_records=len(candidate_records),
        skipped_reasons=skipped_reasons,
        input_status={"candidates": candidate_status},
        max_items=max_items,
        seed=seed,
        generated_at_value=queued_at,
    )
    return queue_records, summary


def render_markdown_summary(summary: Dict[str, Any]) -> str:
    lines = [
        "# Batch Simulation Queue",
        "",
        "## Counts",
        "",
        f"- queue_count: {summary.get('queue_count', 0)}",
        f"- skipped_count: {summary.get('skipped_count', 0)}",
        f"- total_records_read: {summary.get('total_records_read', 0)}",
        f"- max_items: {summary.get('max_items', 0)}",
        "",
        "## Safety",
        "",
        "- queue_mode: simulate_only",
        "- auto_submit_allowed: false",
        "- Submit Alpha: disabled",
        "- WorldQuant API calls: none",
        "- database writes: none",
        "",
        "## Expression Family Distribution",
        "",
    ]
    lines.extend(_markdown_counter(summary.get("expression_family_distribution")))
    lines.extend(["", "## Skipped Reasons", ""])
    lines.extend(_markdown_counter(summary.get("skipped_reasons")))
    lines.append("")
    return "\n".join(lines)


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build Step 17 simulate-only batch queue.")
    parser.add_argument("--candidates", default=str(DEFAULTS["candidates"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--max-items", type=int, default=500)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    records, summary = build_batch_simulation_queue(candidates_path=args.candidates, max_items=args.max_items, seed=args.seed)
    write_jsonl(args.out, records)
    write_text(args.summary_out, render_markdown_summary(summary))
    print(f"Batch simulation queue written: {args.out}")
    print(f"Batch simulation queue summary written: {args.summary_out}")
    print(f"Queue count: {summary['queue_count']}")
    print("WorldQuant API calls: none")
    print("Auto submit allowed: false")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _candidate_block_reasons(record: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    expression = str(record.get("expression") or "").strip()
    settings = record.get("settings")
    if not record.get("candidate_id"):
        reasons.append("missing_candidate_id")
    if not expression:
        reasons.append("missing_expression")
    if expression:
        reasons.extend(validate_expression(expression, str(record.get("expression_family") or "")))
    if not isinstance(settings, dict):
        reasons.append("missing_settings")
    else:
        reasons.extend(_settings_block_reasons(settings))
    if record.get("auto_submit_allowed") is True or record.get("submit_alpha_allowed") is True:
        reasons.append("candidate_submit_allowed_true")
    if str(record.get("simulation_mode") or "") != "simulate_only":
        reasons.append("not_simulate_only")
    return _dedupe_ordered(reasons)


def _settings_block_reasons(settings: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    required = dict(BASE_SETTINGS)
    for key, expected in required.items():
        if settings.get(key) != expected:
            reasons.append(f"settings_mismatch:{key}")
    if settings.get("decay") not in {1, 3, 5, 8, 10, 15}:
        reasons.append("settings_invalid:decay")
    if settings.get("truncation") not in {0.03, 0.05, 0.08}:
        reasons.append("settings_invalid:truncation")
    return reasons


def _queue_record(record: Dict[str, Any], index: int, queued_at: str) -> Dict[str, Any]:
    return {
        "queue_id": f"batch_simulation_queue_{index:04d}",
        "candidate_id": record.get("candidate_id"),
        "expression": record.get("expression"),
        "expression_family": record.get("expression_family"),
        "parameter_signature": record.get("parameter_signature"),
        "parameters": record.get("parameters") if isinstance(record.get("parameters"), dict) else {},
        "field": record.get("field") or TARGET_FIELD,
        "field_family": record.get("field_family") or TARGET_FIELD_FAMILY,
        "settings": dict(record.get("settings") or {}),
        "status": "pending_manual_simulation",
        "simulation_mode": "simulate_only",
        "ready_for_manual_simulation": True,
        "auto_simulate_allowed": False,
        "auto_submit_allowed": False,
        "submit_alpha_allowed": False,
        "submitted_alpha": False,
        "manual_review_required_before_submit": True,
        "queue_reason": "Step 17 large batch WorldQuant BRAIN Simulate-only candidate; Submit Alpha disabled",
        "queued_at": queued_at,
    }


def _queue_summary(
    *,
    queue_records: Sequence[Dict[str, Any]],
    total_records: int,
    skipped_reasons: Counter[str],
    input_status: Dict[str, Dict[str, Any]],
    max_items: int,
    seed: Optional[int],
    generated_at_value: str,
) -> Dict[str, Any]:
    return {
        "generated_at": generated_at_value,
        "seed": seed,
        "queue_count": len(queue_records),
        "skipped_count": sum(skipped_reasons.values()),
        "total_records_read": total_records,
        "max_items": max_items,
        "queue_mode": "simulate_only",
        "auto_submit_allowed": False,
        "submitted_alpha": False,
        "expression_family_distribution": _counter(record.get("expression_family") for record in queue_records),
        "settings_distribution": _counter(
            f"decay={record.get('settings', {}).get('decay')}; truncation={record.get('settings', {}).get('truncation')}"
            for record in queue_records
        ),
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "input_file_status": input_status,
        "warnings": [
            "Queue builder is sidecar-only.",
            "No WorldQuant API, Submit Alpha, simulation execution, database write, or runtime generation action was performed.",
        ],
    }


def _queue_score(seed: Optional[int], record: Dict[str, Any]) -> str:
    payload = {"seed": seed, "candidate_id": record.get("candidate_id")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _settings_key(value: Any) -> str:
    return json.dumps(value if isinstance(value, dict) else {}, sort_keys=True, separators=(",", ":"))


def _normalize_expression(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "").lower())


def _base_status(path: Path) -> Dict[str, Any]:
    return {"path": str(path), "status": "unknown", "record_count": 0, "malformed_lines": 0, "skipped_lines": 0}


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


def _markdown_counter(counter: Any) -> List[str]:
    if not isinstance(counter, dict) or not counter:
        return ["- None."]
    return [f"- {key}: {counter[key]}" for key in sorted(counter)]


if __name__ == "__main__":
    raise SystemExit(main())
