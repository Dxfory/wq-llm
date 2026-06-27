"""Build simulate-only queues from Alpha Factory discovery candidates."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from generation_two.alpha_factory.common import (
    RAW_CANDIDATE_POOL_PATH,
    SIMULATION_QUEUE_PATH,
    SIMULATION_QUEUE_SUMMARY_PATH,
    normalize_expression,
    read_jsonl,
    stable_hash,
    write_jsonl,
)


def build_simulation_queue(max_items: int = 500, seed: int | None = None) -> dict[str, Any]:
    generated_at = _generated_at(seed)
    candidates, malformed = read_jsonl(RAW_CANDIDATE_POOL_PATH)
    queue: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0

    ordered = sorted(candidates, key=lambda item: (int(item.get("candidate_rank") or 999999), str(item.get("candidate_id") or "")))
    for candidate in ordered:
        if len(queue) >= max_items:
            break
        if str(candidate.get("status") or "") != "pending_simulation":
            continue
        key = _candidate_key(candidate)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        queue.append(_queue_item(candidate, len(queue) + 1, generated_at))

    written = write_jsonl(SIMULATION_QUEUE_PATH, queue)
    summary = _build_summary(generated_at, max_items, written, malformed, duplicates, len(candidates), queue)
    _write_summary_markdown(summary, queue)
    return summary


def _queue_item(candidate: dict[str, Any], index: int, generated_at: str) -> dict[str, Any]:
    settings = candidate.get("settings")
    if not isinstance(settings, dict):
        settings = {}
    candidate_id = str(candidate.get("candidate_id") or "")
    queue_basis = f"simulation_queue_v1|{candidate_id}|{candidate.get('expression')}|{settings}"
    return {
        "queue_id": stable_hash(queue_basis, "simq_"),
        "queue_rank": index,
        "created_at": generated_at,
        "source": "discovery_v1",
        "source_candidate_id": candidate_id,
        "field": candidate.get("field") or "",
        "field_family": candidate.get("field_family") or "",
        "expression": candidate.get("expression") or "",
        "expression_family": candidate.get("expression_family") or "",
        "parameter_signature": candidate.get("parameter_signature") or "",
        "settings": settings,
        "status": "queued_for_simulation",
        "queue_mode": "simulate_only",
        "simulate_only": True,
        "auto_submit_allowed": False,
        "submit_ready": False,
        "manual_review_required_before_submit": True,
    }


def _build_summary(
    generated_at: str,
    max_items: int,
    written: int,
    malformed: int,
    duplicates: int,
    raw_count: int,
    queue: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "generated_at": generated_at,
        "source": "discovery_v1",
        "max_items": max_items,
        "raw_candidate_count": raw_count,
        "queue_count": written,
        "malformed_raw_candidate_lines": malformed,
        "duplicate_expression_settings_skipped": duplicates,
        "expression_family_distribution": dict(sorted(Counter(str(item["expression_family"]) for item in queue).items())),
        "n_distribution": dict(sorted(Counter(_parameter_bucket(item, "N") for item in queue).items(), key=_parameter_sort_key)),
        "m_distribution": dict(sorted(Counter(_parameter_bucket(item, "M") for item in queue).items(), key=_parameter_sort_key)),
        "top_50_n_distribution": dict(
            sorted(Counter(_parameter_bucket(item, "N") for item in queue[:50]).items(), key=_parameter_sort_key)
        ),
        "top_50_m_distribution": dict(
            sorted(Counter(_parameter_bucket(item, "M") for item in queue[:50]).items(), key=_parameter_sort_key)
        ),
        "near_manual_promising_structure_count": sum(1 for item in queue if _near_manual_promising_structure(item)),
        "top_50_near_manual_promising_structure_count": sum(
            1 for item in queue[:50] if _near_manual_promising_structure(item)
        ),
        "decay_distribution": dict(sorted(Counter(str(item["settings"].get("decay")) for item in queue).items(), key=lambda item: int(item[0]))),
        "truncation_distribution": dict(sorted(Counter(str(item["settings"].get("truncation")) for item in queue).items(), key=lambda item: float(item[0]))),
        "simulate_only": True,
        "auto_submit_allowed": False,
        "manual_review_required_before_submit": True,
        "api_calls": 0,
        "db_writes": 0,
    }


def _write_summary_markdown(summary: dict[str, Any], queue: list[dict[str, Any]]) -> None:
    lines = [
        "# Simulation Queue Summary",
        "",
        f"- Generated at: {summary['generated_at']}",
        f"- Queue items written: {summary['queue_count']}",
        f"- Raw candidates read: {summary['raw_candidate_count']}",
        f"- Malformed raw candidate lines: {summary['malformed_raw_candidate_lines']}",
        f"- Duplicate expression/settings skipped: {summary['duplicate_expression_settings_skipped']}",
        "- Queue mode: simulate_only",
        "- Auto submit allowed: false",
        "- Manual review required before submit: true",
        "- API calls: 0",
        "- DB writes: 0",
        "",
        "## Expression Family Distribution",
    ]
    lines.extend(_dict_lines(summary["expression_family_distribution"]))
    lines.extend(["", "## N Distribution"])
    lines.extend(_dict_lines(summary["n_distribution"]))
    lines.extend(["", "## M Distribution"])
    lines.extend(_dict_lines(summary["m_distribution"]))
    lines.extend(["", "## Top 50 N Distribution"])
    lines.extend(_dict_lines(summary["top_50_n_distribution"]))
    lines.extend(["", "## Top 50 M Distribution"])
    lines.extend(_dict_lines(summary["top_50_m_distribution"]))
    lines.extend(
        [
            "",
            "## Manual Promising Structure",
            f"- total_near_manual_promising_structure: {summary['near_manual_promising_structure_count']}",
            f"- top_50_near_manual_promising_structure: {summary['top_50_near_manual_promising_structure_count']}",
        ]
    )
    lines.extend(["", "## Decay Distribution"])
    lines.extend(_dict_lines(summary["decay_distribution"]))
    lines.extend(["", "## Truncation Distribution"])
    lines.extend(_dict_lines(summary["truncation_distribution"]))
    lines.extend(["", "## First 10 Queue Items"])
    for item in queue[:10]:
        settings = item["settings"]
        lines.append(
            "- "
            f"{item['queue_id']}: {item['expression']} "
            f"[decay={settings.get('decay')}, truncation={settings.get('truncation')}]"
        )
    if not queue:
        lines.append("- none")
    SIMULATION_QUEUE_SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _candidate_key(candidate: dict[str, Any]) -> str:
    settings = candidate.get("settings")
    if not isinstance(settings, dict):
        settings = {}
    ordered_settings = tuple((key, settings[key]) for key in sorted(settings))
    return f"{normalize_expression(str(candidate.get('expression') or ''))}|{ordered_settings}"


def _parameter_bucket(candidate: dict[str, Any], name: str) -> str:
    params = candidate.get("parameters")
    if not isinstance(params, dict) or name not in params:
        signature = str(candidate.get("parameter_signature") or "")
        prefix = f"{name}="
        for part in signature.split(";"):
            if part.startswith(prefix):
                return part
        return f"{name}=none"
    return f"{name}={params.get(name)}"


def _parameter_sort_key(item: tuple[str, Any]) -> tuple[int, object]:
    key = item[0]
    if "=" not in key:
        return (1, key)
    _, value = key.split("=", 1)
    if value == "none":
        return (1, value)
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


def _near_manual_promising_structure(candidate: dict[str, Any]) -> bool:
    n_value = 0
    signature = str(candidate.get("parameter_signature") or "")
    for part in signature.split(";"):
        if part.startswith("N="):
            try:
                n_value = int(part.split("=", 1)[1])
            except ValueError:
                n_value = 0
    expression = normalize_expression(str(candidate.get("expression") or ""))
    return (
        str(candidate.get("field") or "") == "anl10_cpsnormal_increase_fy1"
        and n_value in {40, 50, 60}
        and "ts_zscore" in expression
        and "rank(" in expression
    )


def _dict_lines(values: dict[str, Any]) -> list[str]:
    if not values:
        return ["- none"]
    return [f"- {key}: {value}" for key, value in values.items()]


def _generated_at(seed: int | None) -> str:
    if seed is None:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    return (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seed)).isoformat()
