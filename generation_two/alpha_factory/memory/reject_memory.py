"""Rejected-memory helpers for Alpha Factory."""

from __future__ import annotations

from typing import Any

from generation_two.alpha_factory.common import expression_hash, get_metric, is_timeout_record, normalize_expression


def reject_key(record: dict[str, Any]) -> str:
    expression = normalize_expression(str(record.get("expression") or ""))
    if expression:
        return expression_hash(expression)
    safe_queue_id = str(record.get("safe_queue_id") or "")
    queue_id = str(record.get("queue_id") or "")
    return safe_queue_id or queue_id


def build_reject_record(
    record: dict[str, Any],
    reason: str,
    category: str,
    source: str,
    created_at: str,
) -> dict[str, Any]:
    expression = str(record.get("expression") or "")
    return {
        "reject_id": reject_key(record),
        "created_at": created_at,
        "source": source,
        "alpha_id": record.get("alpha_id") or "",
        "queue_id": record.get("queue_id") or "",
        "safe_queue_id": record.get("safe_queue_id") or "",
        "expression": expression,
        "expression_hash": expression_hash(expression) if expression else "",
        "reason": reason,
        "category": category,
        "auto_submit_allowed": False,
        "is_timeout": is_timeout_record(record),
        "do_not_retry_now": category == "timeout_final",
    }


def classify_rejection(record: dict[str, Any]) -> tuple[str, str] | None:
    if record.get("expression_valid") is False:
        return "invalid_expression", "invalid_expression"
    classification = str(record.get("factor_classification") or "")
    status = str(record.get("simulation_status") or record.get("result_status") or "").lower()
    if classification == "timeout_final" or status == "timeout_final":
        return "timeout_after_retry", "timeout_final"
    if classification == "timeout_retry" or status == "pending_timeout" or is_timeout_record(record):
        return None
    sharpe = get_metric(record, "sharpe")
    fitness = get_metric(record, "fitness")
    if status == "completed" and sharpe is not None and fitness is not None and sharpe < 0 and fitness < 0:
        return "reject_completed_worse", "reject_completed_worse"
    if any(token in status for token in ("fail", "error", "reject")):
        return status or "simulation_failed", "simulation_failed"
    return None
