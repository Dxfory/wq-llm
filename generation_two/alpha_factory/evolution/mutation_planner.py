"""Build targeted Alpha Factory evolution plans."""

from __future__ import annotations

from typing import Any

from generation_two.alpha_factory.common import (
    EVOLUTION_PLAN_PATH,
    EVOLUTION_SUMMARY_PATH,
    REJECTED_MEMORY_PATH,
    VALIDATED_FACTOR_POOL_PATH,
    expression_hash,
    read_jsonl,
    utc_now,
    write_jsonl,
)
from generation_two.alpha_factory.evolution.weakness_detector import detect_weaknesses


def build_evolution_plan(generated_at: str | None = None) -> dict[str, Any]:
    generated_at = generated_at or utc_now()
    factors, factor_malformed = read_jsonl(VALIDATED_FACTOR_POOL_PATH)
    rejects, reject_malformed = read_jsonl(REJECTED_MEMORY_PATH)
    plans: list[dict[str, Any]] = []
    for record in factors:
        weaknesses = detect_weaknesses(record)
        if weaknesses:
            plans.append(_plan_from_record(record, weaknesses, "validated_factor", generated_at))
    for record in rejects:
        weaknesses = detect_weaknesses(record)
        if weaknesses:
            plans.append(_plan_from_record(record, weaknesses, "rejected_memory", generated_at))

    plans = sorted(plans, key=lambda item: (item["priority_rank"], item["plan_id"]))
    count = write_jsonl(EVOLUTION_PLAN_PATH, plans)
    summary = {
        "generated_at": generated_at,
        "validated_factor_count": len(factors),
        "rejected_memory_count": len(rejects),
        "malformed_input_lines": factor_malformed + reject_malformed,
        "evolution_plan_count": count,
        "auto_submit_allowed": False,
    }
    _write_summary(summary, plans)
    return summary


def _plan_from_record(
    record: dict[str, Any],
    weaknesses: list[str],
    source_type: str,
    generated_at: str,
) -> dict[str, Any]:
    actions: list[str] = []
    rationale: list[str] = []
    priority = "medium"
    priority_rank = 50
    if "negative_sharpe" in weaknesses:
        actions.append("reject")
        rationale.append("negative_sharpe -> reject")
        priority = "closed"
        priority_rank = 90
    if "timeout_final" in weaknesses:
        actions.append("do_not_retry_now")
        rationale.append("timeout_final -> do_not_retry_now")
        priority = "closed"
        priority_rank = 95
    if "high_turnover" in weaknesses:
        actions.extend(["smoothing", "higher_decay", "lower_truncation"])
        rationale.append("high_turnover -> smoothing, higher decay, lower truncation")
        priority = "high"
        priority_rank = 10
    if "weak_fitness" in weaknesses:
        actions.extend(["alternative_wrapper", "template_variant"])
        rationale.append("weak_fitness -> alternative wrapper or template")
        if priority != "high":
            priority = "medium"
            priority_rank = 30

    expression = str(record.get("expression") or "")
    unique_basis = f"{source_type}:{record.get('factor_id') or record.get('reject_id') or expression}"
    return {
        "plan_id": expression_hash(unique_basis),
        "created_at": generated_at,
        "source_type": source_type,
        "source_id": record.get("factor_id") or record.get("reject_id") or "",
        "expression": expression,
        "expression_hash": expression_hash(expression) if expression else "",
        "weaknesses": weaknesses,
        "recommended_actions": sorted(set(actions), key=actions.index),
        "priority": priority,
        "priority_rank": priority_rank,
        "rationale": rationale,
        "candidate_variants": _candidate_variants(record, weaknesses),
        "auto_submit_allowed": False,
        "manual_review_only": True,
    }


def _candidate_variants(record: dict[str, Any], weaknesses: list[str]) -> list[dict[str, Any]]:
    expression = str(record.get("expression") or "")
    field = str(record.get("field") or "")
    variants: list[dict[str, Any]] = []
    if "high_turnover" in weaknesses:
        variants.extend(
            [
                {
                    "variant_type": "smooth_signal",
                    "expression_hint": f"ts_mean({expression}, 5)" if expression else "",
                    "settings_hint": {"decay": "increase", "truncation": "lower"},
                },
                {
                    "variant_type": "higher_decay_settings",
                    "expression_hint": expression,
                    "settings_hint": {"decay": [4, 8, 10], "truncation": [0.01, 0.03]},
                },
            ]
        )
    if "weak_fitness" in weaknesses and field:
        variants.extend(
            [
                {"variant_type": "alternative_wrapper", "expression_hint": f"ts_rank({field}, 60)", "settings_hint": {}},
                {"variant_type": "alternative_wrapper", "expression_hint": f"rank(ts_zscore({field}, 90))", "settings_hint": {}},
            ]
        )
    return variants


def _write_summary(summary: dict[str, Any], plans: list[dict[str, Any]]) -> None:
    lines = [
        "# Evolution Plan Summary",
        "",
        f"- Generated at: {summary['generated_at']}",
        f"- Evolution plans: {summary['evolution_plan_count']}",
        "- Auto submit allowed: false",
        "- Plans are manual-review sidecar recommendations only.",
        "",
        "## Plans",
    ]
    for plan in plans:
        actions = ", ".join(plan.get("recommended_actions") or [])
        weaknesses = ", ".join(plan.get("weaknesses") or [])
        lines.append(f"- {plan['plan_id']}: {weaknesses} -> {actions} ({plan['priority']})")
    if not plans:
        lines.append("- none")
    EVOLUTION_SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
