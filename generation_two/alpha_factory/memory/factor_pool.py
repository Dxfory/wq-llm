"""Build the validated factor pool from imported Alpha Factory candidates."""

from __future__ import annotations

from collections import Counter
from typing import Any

from generation_two.alpha_factory.common import (
    RAW_CANDIDATE_POOL_PATH,
    REJECTED_MEMORY_PATH,
    VALIDATED_FACTOR_POOL_PATH,
    VALIDATED_SUMMARY_PATH,
    expression_hash,
    read_jsonl,
    utc_now,
    write_jsonl,
)
from generation_two.alpha_factory.memory.reject_memory import build_reject_record, classify_rejection, reject_key
from generation_two.alpha_factory.memory.result_store import SIMULATION_RESULTS_PATH
from generation_two.alpha_factory.scoring.factor_scorer import score_factor
from generation_two.alpha_factory.validation.expression_validator import validate_expression


def build_validated_pool(generated_at: str | None = None) -> dict[str, Any]:
    generated_at = generated_at or utc_now()
    raw_records, malformed = read_jsonl(RAW_CANDIDATE_POOL_PATH)
    result_records, malformed_results = read_jsonl(SIMULATION_RESULTS_PATH)
    existing_factors, malformed_existing_factors = read_jsonl(VALIDATED_FACTOR_POOL_PATH)
    existing_rejects, malformed_existing_rejects = read_jsonl(REJECTED_MEMORY_PATH)
    validated: dict[str, dict[str, Any]] = {}
    reject_records = {reject_key(record): record for record in existing_rejects if reject_key(record)}
    for factor in existing_factors:
        factor_id = str(factor.get("factor_id") or "")
        if factor_id:
            factor["auto_submit_allowed"] = False
            factor["submitted_alpha"] = False
            validated[factor_id] = factor

    skipped = 0
    for record in raw_records + result_records:
        rejection = classify_rejection(record)
        if rejection is not None:
            reason, category = rejection
            reject_records[reject_key(record)] = build_reject_record(
                record,
                reason,
                category,
                record.get("source") or "pool_update",
                generated_at,
            )

        candidate = _build_factor_record(record, generated_at)
        if candidate is None:
            skipped += 1
            continue
        existing = validated.get(candidate["factor_id"])
        if existing is None or candidate.get("quality_score", 0) > existing.get("quality_score", 0):
            validated[candidate["factor_id"]] = candidate

    rows = sorted(validated.values(), key=lambda item: (-float(item.get("quality_score", 0)), item["factor_id"]))
    count = write_jsonl(VALIDATED_FACTOR_POOL_PATH, rows)
    reject_count = write_jsonl(REJECTED_MEMORY_PATH, sorted(reject_records.values(), key=lambda item: item["reject_id"]))
    summary = {
        "generated_at": generated_at,
        "raw_input_records": len(raw_records),
        "simulation_result_records": len(result_records),
        "existing_factor_records": len(existing_factors),
        "malformed_raw_input_lines": malformed,
        "malformed_simulation_result_lines": malformed_results,
        "malformed_existing_factor_lines": malformed_existing_factors,
        "malformed_existing_reject_lines": malformed_existing_rejects,
        "validated_factor_count": count,
        "rejected_memory_count": reject_count,
        "skipped_count": skipped,
        "auto_submit_allowed": False,
    }
    _write_summary(summary, rows)
    return summary


def _build_factor_record(record: dict[str, Any], generated_at: str) -> dict[str, Any] | None:
    expression = str(record.get("expression") or "")
    validation = validate_expression(expression)
    if not validation.is_valid:
        return None
    classification = str(record.get("factor_classification") or "")
    if record.get("is_timeout") is True or classification in {"timeout_retry", "timeout_final", "reject", "not_completed"}:
        return None
    status = str(record.get("status") or record.get("result_status") or record.get("simulation_status") or "")
    sharpe = record.get("sharpe")
    fitness = record.get("fitness")
    try:
        sharpe_value = float(sharpe) if sharpe is not None else None
    except (TypeError, ValueError):
        sharpe_value = None
    try:
        fitness_value = float(fitness) if fitness is not None else None
    except (TypeError, ValueError):
        fitness_value = None

    is_manual_promising = status == "promising_high_turnover" or record.get("research_value") == "validated_manual_promising"
    if sharpe_value is None and not is_manual_promising:
        return None
    if sharpe_value is not None and fitness_value is not None and sharpe_value < 0 and fitness_value < 0:
        return None
    if not is_manual_promising and record.get("is_completed") is not True:
        return None
    if not classification:
        classification = "promising_high_turnover" if is_manual_promising else "weak"

    factor = {
        "factor_id": expression_hash(expression),
        "created_at": generated_at,
        "candidate_id": record.get("candidate_id") or record.get("source_candidate_id") or "",
        "source_candidate_id": record.get("source_candidate_id") or record.get("candidate_id") or "",
        "source": record.get("source") or "",
        "source_file": record.get("source_file") or "",
        "alpha_id": record.get("alpha_id") or "",
        "field": record.get("field") or "",
        "field_family": record.get("field_family") or "unknown",
        "expression": expression,
        "expression_hash": expression_hash(expression),
        "settings": record.get("settings") if isinstance(record.get("settings"), dict) else {},
        "operators": record.get("operators") or validation.operators,
        "fields": record.get("fields") or validation.fields,
        "lookbacks": record.get("lookbacks") or validation.lookbacks,
        "simulation_status": record.get("simulation_status") or "",
        "sharpe": record.get("sharpe"),
        "fitness": record.get("fitness"),
        "returns": record.get("returns"),
        "turnover": record.get("turnover"),
        "drawdown": record.get("drawdown"),
        "margin": record.get("margin"),
        "long_count": record.get("long_count"),
        "short_count": record.get("short_count"),
        "status": classification,
        "factor_classification": classification,
        "classification_reason": record.get("classification_reason") or "",
        "raw_result_summary": record.get("raw_result_summary") if isinstance(record.get("raw_result_summary"), dict) else {},
        "notes": record.get("notes") or "",
        "auto_submit_allowed": False,
        "submitted_alpha": False,
    }
    factor.update(score_factor(factor))
    return factor


def _write_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    classification_counts = Counter(str(row.get("factor_classification") or row.get("status") or "unknown") for row in rows)
    lines = [
        "# Validated Pool Summary",
        "",
        f"- Generated at: {summary['generated_at']}",
        f"- Raw input records: {summary['raw_input_records']}",
        f"- Simulation result records: {summary['simulation_result_records']}",
        f"- Existing factor records preserved: {summary['existing_factor_records']}",
        f"- Validated factors: {summary['validated_factor_count']}",
        f"- Rejected memory: {summary['rejected_memory_count']}",
        f"- Skipped input rows: {summary['skipped_count']}",
        "- Auto submit allowed: false",
        "",
        "## Classification Distribution",
    ]
    if classification_counts:
        for key, value in sorted(classification_counts.items()):
            lines.append(f"- {key}: {value}")
    else:
        lines.append("- none")
    lines.extend([
        "",
        "## Factors",
    ])
    for row in rows:
        tags = ", ".join(row.get("quality_tags") or [])
        lines.append(
            f"- {row['factor_id']}: Sharpe={row.get('sharpe')}, Fitness={row.get('fitness')}, "
            f"Turnover={row.get('turnover')}, Status={row.get('status')}, Tags={tags}"
        )
    if not rows:
        lines.append("- none")
    VALIDATED_SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
