"""Balanced Template Lab selector.

This sidecar selector balances runtime feasibility with economic rationale,
template diversity, field-family diversity, and local result evidence. It does
not call APIs, access credentials, write databases, or automate Submit Alpha.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import math
from typing import Any, Mapping, Sequence


OPERATOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_])")
FIELD_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")

RESERVED = {
    "rank",
    "zscore",
    "abs",
    "log",
    "sqrt",
    "ts_mean",
    "ts_rank",
    "ts_zscore",
    "ts_delta",
    "ts_min",
    "ts_max",
    "ts_corr",
    "ts_covariance",
    "ts_regression",
    "ts_arg_max",
    "ts_arg_min",
    "add",
    "subtract",
    "multiply",
    "divide",
    "and",
    "or",
}

ECONOMIC_THEME_WEIGHTS = {
    "analyst_revision_momentum": 72,
    "earnings_quality": 70,
    "profitability_quality": 69,
    "valuation_reversion": 67,
    "cashflow_quality": 68,
    "sector_relative_strength": 64,
    "risk_adjusted_momentum": 60,
    "accruals_quality": 66,
    "growth_stability": 65,
    "leverage_risk": 63,
    "liquidity_pressure": 58,
    "volatility_reversal": 57,
    "short_term_reversal": 46,
}

FIELD_FAMILY_WEIGHTS = {
    "analyst_quarterly_forecast": 12,
    "analyst_yearly_forecast": 11,
    "analyst_normal_forecast": 10,
    "earnings_surprise": 12,
    "quality_profitability": 12,
    "value_valuation": 10,
    "growth": 8,
    "financial_strength": 8,
    "risk_credit_score": 5,
    "innovation_score": 5,
    "annual_fundamental": 7,
    "actual_value_fundamental": 7,
    "model_qes_score": 2,
    "price_volume": -8,
    "unknown": -4,
}

EXPENSIVE_OPERATORS = {
    "ts_corr": 42,
    "ts_covariance": 42,
    "ts_regression": 55,
    "ts_arg_max": 18,
    "ts_arg_min": 18,
    "ts_min": 14,
    "ts_max": 14,
}

PRICE_VOLUME_FIELDS = {"close", "open", "high", "low", "volume", "returns", "vwap", "adv20", "adv10", "adv5"}
SIMPLE_PRICE_VOLUME_OPERATORS = {"rank", "ts_mean", "ts_delta", "ts_zscore", "ts_rank"}
LIFECYCLE_NEUTRAL_STATUSES = {
    "timeout",
    "rate_limited",
    "platform_error",
    "api_error",
    "submitted_pending_monitor",
    "still_running_with_progress_url",
    "pending_or_running_with_progress_url",
    "poll_later_pending",
    "poll_later_running",
    "poll_once_pending",
    "poll_once_running",
    "poll_once_incomplete",
    "runtime_timeout_with_progress_url",
    "submit_only_checkpointed",
    "blocked_by_retry_policy",
    "failed_without_retry_permission",
    "not_attempted_policy_blocked",
    "skipped_retry_failed_without_permission",
    "existing_success_skipped",
    "skipped_existing_success",
}


@dataclass(frozen=True)
class BalancedCandidateScore:
    queue_id: str
    economic_strength_score: float
    estimated_runtime_cost: float
    diversity_bucket: str
    evidence_penalty: float
    balanced_priority_score: float
    balanced_selector_reasons: list[str]
    balanced_selector_penalties: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_jsonl(path: str | Path | None) -> list[dict[str, Any]]:
    if not path:
        return []
    source = Path(path)
    if not source.exists():
        return []
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def estimate_economic_strength(row: Mapping[str, Any]) -> float:
    theme = _text(row.get("economic_theme"))
    field_family = _text(row.get("field_family")) or "unknown"
    expression = _text(row.get("expression"))
    rationale = _text(row.get("economic_rationale"))
    operators = _operators(expression)
    fields = _fields(expression, operators)
    score = ECONOMIC_THEME_WEIGHTS.get(theme, 48)
    score += FIELD_FAMILY_WEIGHTS.get(field_family, 0)
    if rationale and len(rationale) >= 80:
        score += 5
    if _text(row.get("generation_mode")) == "exploit":
        score += 4
    if any(operator in operators for operator in ("ts_rank", "ts_zscore", "ts_delta")) and field_family != "price_volume":
        score += 4
    if _is_simple_price_volume(row, fields, operators):
        score -= 24
    if field_family == "model_qes_score":
        score -= 7
    if _contains_heavy_model_field(fields):
        score -= 5
    return round(_clamp(score, 0, 100), 6)


def estimate_runtime_cost(row: Mapping[str, Any]) -> float:
    expression = _text(row.get("expression"))
    operators = _operators(expression)
    fields = _fields(expression, operators)
    lookbacks = [int(float(value)) for value in NUMBER_RE.findall(expression)]
    depth = _nesting_depth(expression)
    max_lookback = max(lookbacks) if lookbacks else 0
    total_lookback = sum(lookbacks)
    ts_count = sum(1 for operator in operators if operator.startswith("ts_"))
    group_count = sum(1 for operator in operators if operator.startswith("group_"))
    expensive = sum(EXPENSIVE_OPERATORS.get(operator, 0) for operator in operators)
    if _contains_heavy_model_field(fields):
        expensive += 18
    if _text(row.get("field_family")) == "model_qes_score":
        expensive += 10
    cost = (
        len(expression) * 0.10
        + len(operators) * 3.5
        + depth * 5.5
        + max_lookback * 0.14
        + total_lookback * 0.025
        + ts_count * 4.0
        + group_count * 10.0
        + expensive
    )
    return round(cost, 6)


def estimate_result_penalty(row: Mapping[str, Any], evidence: Mapping[str, Any] | None) -> float:
    evidence = evidence or {}
    template_id = _text(row.get("template_id"))
    theme = _text(row.get("economic_theme"))
    field_family = _text(row.get("field_family"))
    candidate_id = _text(row.get("candidate_id"))
    expression_key = _expression_key(row)
    penalties = 0.0
    penalties += _lookup_penalty(evidence, "template_penalties", template_id)
    penalties += _lookup_penalty(evidence, "theme_penalties", theme) * 0.8
    penalties += _lookup_penalty(evidence, "field_family_penalties", field_family) * 0.5
    penalties += _lookup_penalty(evidence, "candidate_penalties", candidate_id)
    penalties += _lookup_penalty(evidence, "expression_penalties", expression_key)
    return round(max(0.0, penalties), 6)


def compute_balanced_priority(row: Mapping[str, Any], evidence: Mapping[str, Any] | None = None) -> BalancedCandidateScore:
    economic = estimate_economic_strength(row)
    cost = estimate_runtime_cost(row)
    evidence_penalty = estimate_result_penalty(row, evidence)
    expression = _text(row.get("expression"))
    operators = _operators(expression)
    fields = _fields(expression, operators)
    reasons: list[str] = []
    penalties: list[str] = []
    score = economic
    if 2 <= len(operators) <= 5:
        score += 8
        reasons.append("moderate_complexity")
    if _text(row.get("field_family")) != "price_volume":
        score += 7
        reasons.append("non_price_volume")
    if _text(row.get("source_template_status")) in {"active", "promoted"}:
        score += 5
        reasons.append("positive_template_status")
    template_score = _number(row.get("source_template_score"))
    if template_score is not None:
        score += max(-6.0, min(8.0, (template_score - 50.0) * 0.12))
        reasons.append("template_score_adjustment")
    if cost <= 55:
        score += 5
        reasons.append("runtime_feasible")
    elif cost > 95 and economic < 72:
        score -= 25
        penalties.append("expensive_without_strong_economic_score")
    else:
        score -= min(18, max(0.0, (cost - 55) * 0.28))
        penalties.append("runtime_cost")
    if _is_simple_price_volume(row, fields, operators):
        score -= 20
        penalties.append("simple_price_volume_control")
    if _contains_heavy_model_field(fields):
        score -= 8
        penalties.append("heavy_model_or_qes_field")
    if evidence_penalty:
        score -= evidence_penalty
        penalties.append("local_result_evidence_penalty")
    warnings = row.get("warnings") if isinstance(row.get("warnings"), list) else []
    if warnings:
        score -= min(10, len(warnings) * 3)
        penalties.append("warnings")
    score += (_stable_noise(f"{row.get('queue_id')}|{row.get('candidate_id')}") - 0.5) * 0.1
    return BalancedCandidateScore(
        queue_id=_text(row.get("queue_id")),
        economic_strength_score=round(economic, 6),
        estimated_runtime_cost=round(cost, 6),
        diversity_bucket=_diversity_bucket(row, operators),
        evidence_penalty=evidence_penalty,
        balanced_priority_score=round(max(0.0, min(100.0, score)), 6),
        balanced_selector_reasons=_unique(reasons),
        balanced_selector_penalties=_unique(penalties),
    )


def select_balanced_candidates(
    rows: Sequence[Mapping[str, Any]],
    evidence: Mapping[str, Any] | None = None,
    max_items: int = 50,
    seed: int = 42,
    *,
    max_per_template: int = 3,
    max_per_theme: int = 8,
    max_per_field: int = 4,
    max_near_duplicates_per_bucket: int = 2,
    max_per_field_family: int | None = None,
    max_per_operator_pattern: int | None = None,
    min_price_volume_share: float = 0.10,
    max_price_volume_share: float = 0.25,
    min_non_price_volume_share: float = 0.50,
) -> list[dict[str, Any]]:
    scored, _duplicates = _score_and_deduplicate(rows, evidence, seed)
    target = max(0, int(max_items))
    min_price_volume = min(target, max(0, math.ceil(target * min_price_volume_share))) if target >= 5 else 0
    max_price_volume = max(0, int(target * max_price_volume_share))
    if target and max_price_volume == 0:
        max_price_volume = 1
    max_price_volume = max(max_price_volume, min_price_volume)
    min_non_price_volume = int(target * min_non_price_volume_share)
    max_per_field_family = max_per_field_family or max(3, int(target * 0.24))
    max_per_operator_pattern = max_per_operator_pattern or max(3, int(target * 0.20))
    counts_template: Counter[str] = Counter()
    counts_theme: Counter[str] = Counter()
    counts_field: Counter[str] = Counter()
    counts_concrete_field: Counter[str] = Counter()
    counts_pattern: Counter[str] = Counter()
    counts_near: Counter[str] = Counter()
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    near_skipped: list[dict[str, Any]] = []

    for row in scored:
        if len(selected) >= target:
            break
        reason = _cap_block_reason(
            row,
            selected_count=len(selected),
            target=target,
            max_per_template=max_per_template,
            max_per_theme=max_per_theme,
            max_per_field_family=max_per_field_family,
            max_per_field=max_per_field,
            max_per_operator_pattern=max_per_operator_pattern,
            max_near_duplicates_per_bucket=max_near_duplicates_per_bucket,
            min_price_volume=min_price_volume,
            max_price_volume=max_price_volume,
            min_non_price_volume=min_non_price_volume,
            counts_template=counts_template,
            counts_theme=counts_theme,
            counts_field=counts_field,
            counts_concrete_field=counts_concrete_field,
            counts_pattern=counts_pattern,
            counts_near=counts_near,
        )
        if reason:
            row.setdefault("balanced_selector_penalties", []).append(reason)
            row["diversity_cap_reason"] = reason
            if reason == "max_near_duplicate_bucket_cap":
                near_skipped.append(dict(row))
            continue
        _accept(row, selected, selected_ids, counts_template, counts_theme, counts_field, counts_concrete_field, counts_pattern, counts_near)

    if sum(1 for row in selected if _is_price_volume_row(row)) < min_price_volume:
        for row in scored:
            if sum(1 for item in selected if _is_price_volume_row(item)) >= min_price_volume:
                break
            if not _is_price_volume_row(row) or _dedup_key(row) in selected_ids:
                continue
            if len(selected) >= target:
                removable = next((item for item in reversed(selected) if not _is_price_volume_row(item)), None)
                if removable is None:
                    break
                selected.remove(removable)
                selected_ids.discard(_dedup_key(removable))
                _decrement_counts(removable, counts_template, counts_theme, counts_field, counts_concrete_field, counts_pattern, counts_near)
            _accept(row, selected, selected_ids, counts_template, counts_theme, counts_field, counts_concrete_field, counts_pattern, counts_near)

    if len(selected) < target:
        for row in scored:
            if len(selected) >= target:
                break
            key = _dedup_key(row)
            if key in selected_ids:
                continue
            reason = _cap_block_reason(
                row,
                selected_count=len(selected),
                target=target,
                max_per_template=max_per_template,
                max_per_theme=max_per_theme,
                max_per_field_family=max_per_field_family,
                max_per_field=max_per_field,
                max_per_operator_pattern=max_per_operator_pattern,
                max_near_duplicates_per_bucket=max_near_duplicates_per_bucket,
                min_price_volume=min_price_volume,
                max_price_volume=max_price_volume,
                min_non_price_volume=min_non_price_volume,
                counts_template=counts_template,
                counts_theme=counts_theme,
                counts_field=counts_field,
                counts_concrete_field=counts_concrete_field,
                counts_pattern=counts_pattern,
                counts_near=counts_near,
            )
            if reason:
                row.setdefault("balanced_selector_penalties", []).append(reason)
                row["diversity_cap_reason"] = reason
                continue
            _accept(row, selected, selected_ids, counts_template, counts_theme, counts_field, counts_concrete_field, counts_pattern, counts_near)

    selected.sort(key=lambda row: (-float(row["balanced_priority_score"]), float(row["estimated_runtime_cost"]), _text(row.get("queue_id"))))

    for index, row in enumerate(selected, start=1):
        row.pop("_balanced_tiebreak", None)
        row.setdefault("diversity_cap_reason", "")
        row["balanced_rank"] = index
        row["selected_by"] = "balanced_selector_v1"
    return selected


def build_balanced_queue(
    *,
    rows: Sequence[Mapping[str, Any]],
    evidence: Mapping[str, Any] | None,
    max_items: int = 50,
    chunk_size: int = 5,
    seed: int = 42,
    max_per_template: int = 3,
    max_per_theme: int = 8,
    max_per_field_family: int = 8,
    max_per_field: int = 4,
    max_per_operator_pattern: int = 6,
    max_near_duplicates_per_bucket: int = 2,
    min_price_volume_share: float = 0.10,
    max_price_volume_share: float = 0.25,
    min_non_price_volume_share: float = 0.50,
) -> dict[str, Any]:
    scored_unique, exact_duplicates = _score_and_deduplicate(rows, evidence, seed)
    selected = select_balanced_candidates(
        scored_unique,
        evidence,
        max_items=max_items,
        seed=seed,
        max_per_template=max_per_template,
        max_per_theme=max_per_theme,
        max_per_field_family=max_per_field_family,
        max_per_field=max_per_field,
        max_per_operator_pattern=max_per_operator_pattern,
        max_near_duplicates_per_bucket=max_near_duplicates_per_bucket,
        min_price_volume_share=min_price_volume_share,
        max_price_volume_share=max_price_volume_share,
        min_non_price_volume_share=min_non_price_volume_share,
    )
    chunks = split_chunks(selected, chunk_size=chunk_size)
    selected_keys = {_dedup_key(row) for row in selected}
    scored_excluded: list[dict[str, Any]] = []
    near_duplicate_skipped: list[dict[str, Any]] = []
    for row in scored_unique:
        clone = dict(row)
        if _dedup_key(clone) not in selected_keys:
            scored_excluded.append(clone)
            if clone.get("diversity_cap_reason") == "max_near_duplicate_bucket_cap":
                near_duplicate_skipped.append(clone)
    cheap_low_value = sorted(
        [row for row in scored_excluded if _is_simple_price_volume(row, _fields(_text(row.get("expression")), _operators(_text(row.get("expression")))), _operators(_text(row.get("expression"))))],
        key=lambda row: (float(row["balanced_priority_score"]), float(row["estimated_runtime_cost"]), _text(row.get("queue_id"))),
    )[:20]
    expensive = sorted(scored_excluded, key=lambda row: (-float(row["estimated_runtime_cost"]), _text(row.get("queue_id"))))[:20]
    preflight = build_preflight_report(
        selected,
        exact_duplicates=exact_duplicates,
        near_duplicate_skipped=near_duplicate_skipped,
        min_price_volume_share=min_price_volume_share,
        max_price_volume_share=max_price_volume_share,
        max_per_template=max_per_template,
        max_per_field=max_per_field,
        max_per_operator_pattern=max_per_operator_pattern,
    )
    for row in selected:
        row["preflight_status"] = preflight["recommended_action"]
    return {
        "selected": selected,
        "chunks": chunks,
        "cheap_low_value_excluded": cheap_low_value,
        "expensive_excluded": expensive,
        "exact_duplicates_removed": exact_duplicates,
        "near_duplicate_skipped": near_duplicate_skipped,
        "preflight": preflight,
    }


def build_evidence(
    *,
    quality_results: Sequence[Mapping[str, Any]] = (),
    state_records: Sequence[Mapping[str, Any]] = (),
    scorecard_rows: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    template_penalties: defaultdict[str, float] = defaultdict(float)
    theme_penalties: defaultdict[str, float] = defaultdict(float)
    field_penalties: defaultdict[str, float] = defaultdict(float)
    candidate_penalties: defaultdict[str, float] = defaultdict(float)
    expression_penalties: defaultdict[str, float] = defaultdict(float)
    applied: list[dict[str, Any]] = []

    for row in quality_results:
        status = _text(row.get("normalized_status") or row.get("bridge_status") or row.get("simulation_status"))
        decision = _text(row.get("gate_decision"))
        reason = _text(row.get("gate_reason") or row.get("error_type") or row.get("error_message"))
        if status in LIFECYCLE_NEUTRAL_STATUSES or decision == "retry_or_ignore":
            continue
        penalty = 0.0
        if decision == "quality_reject" and reason in {"low_sharpe", "low_fitness", "quality_score_below_min"}:
            penalty = 5.0
        elif decision == "quality_reject":
            penalty = 8.0 if bool(row.get("is_template_failure")) else 4.0
        elif decision == "submit_review":
            sharpe = _number(row.get("sharpe"))
            fitness = _number(row.get("fitness"))
            if (sharpe is not None and sharpe < 0.7) or (fitness is not None and fitness < 0.5):
                penalty = 3.0
        if penalty <= 0:
            continue
        _add_penalties(row, penalty, template_penalties, theme_penalties, field_penalties, candidate_penalties, expression_penalties)
        applied.append({"queue_id": row.get("queue_id"), "template_id": row.get("template_id"), "reason": reason, "penalty": penalty})

    for row in state_records:
        classification = _text(row.get("state_classification") or row.get("simulation_status"))
        reason = _text(row.get("reason") or row.get("error_message"))
        if classification in LIFECYCLE_NEUTRAL_STATUSES or reason in LIFECYCLE_NEUTRAL_STATUSES:
            continue

    for row in scorecard_rows:
        template_id = _text(row.get("template_id"))
        if not template_id:
            continue
        negative = _number(row.get("alpha_negative_signal_count")) or 0.0
        template_negative = _number(row.get("template_negative_signal_count")) or 0.0
        template_penalties[template_id] += min(12.0, negative * 1.5 + template_negative * 4.0)

    return {
        "template_penalties": dict(template_penalties),
        "theme_penalties": dict(theme_penalties),
        "field_family_penalties": dict(field_penalties),
        "candidate_penalties": dict(candidate_penalties),
        "expression_penalties": dict(expression_penalties),
        "applied_penalties": applied,
    }


def split_chunks(rows: Sequence[Mapping[str, Any]], chunk_size: int = 5) -> list[list[dict[str, Any]]]:
    size = max(1, int(chunk_size))
    copied = [dict(row) for row in rows]
    return [copied[index : index + size] for index in range(0, len(copied), size)]


def write_balanced_outputs(
    *,
    selected: Sequence[Mapping[str, Any]],
    chunks: Sequence[Sequence[Mapping[str, Any]]],
    out_queue: str | Path,
    out_chunks_dir: str | Path,
    summary_out: str | Path,
    summary_text: str,
    dry_run: bool = False,
) -> None:
    if dry_run:
        return
    _write_jsonl_atomic(Path(out_queue), selected)
    chunk_dir = Path(out_chunks_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for old in chunk_dir.glob("template_lab_balanced_chunk_*.jsonl"):
        old.unlink()
    for index, chunk in enumerate(chunks, start=1):
        _write_jsonl_atomic(chunk_dir / f"template_lab_balanced_chunk_{index:04d}.jsonl", chunk)
    _write_text_atomic(Path(summary_out), summary_text)


def render_balanced_summary(
    *,
    input_count: int,
    selected: Sequence[Mapping[str, Any]],
    chunks: Sequence[Sequence[Mapping[str, Any]]],
    cheap_low_value_excluded: Sequence[Mapping[str, Any]],
    expensive_excluded: Sequence[Mapping[str, Any]],
    exact_duplicates_removed: Sequence[Mapping[str, Any]] = (),
    near_duplicate_skipped: Sequence[Mapping[str, Any]] = (),
    preflight: Mapping[str, Any] | None = None,
    evidence: Mapping[str, Any],
    out_queue: str | Path,
    out_chunks_dir: str | Path,
    dry_run: bool,
) -> str:
    theme_counts = Counter(_text(row.get("economic_theme")) or "unknown" for row in selected)
    field_counts = Counter(_text(row.get("field_family")) or "unknown" for row in selected)
    concrete_field_counts = Counter(field for row in selected for field in _fields(_text(row.get("expression")), _operators(_text(row.get("expression")))))
    pattern_counts = Counter(_operator_pattern(row) for row in selected)
    template_counts = Counter(_text(row.get("template_id")) or "unknown" for row in selected)
    price_count = sum(1 for row in selected if _is_price_volume_row(row))
    selected_count = len(selected)
    price_share = price_count / selected_count if selected_count else 0.0
    non_price_share = 1.0 - price_share if selected_count else 0.0
    first_chunk = Path(out_chunks_dir) / "template_lab_balanced_chunk_0001.jsonl"
    next_command = (
        "python generation_two\\tools\\run_template_lab_batch_cycle.py "
        f"--queue {first_chunk.as_posix()} --chunk-id balanced_0001 --dry-run --verbose"
    )
    lines = [
        "# Template Lab Balanced Queue Summary",
        "",
        "No WorldQuant API call was made. Submit Alpha remains manual.",
        "",
        "## Counts",
        "",
        f"- input rows: {input_count}",
        f"- selected rows: {selected_count}",
        f"- exact duplicates removed: {len(exact_duplicates_removed)}",
        f"- near duplicates skipped: {len(near_duplicate_skipped)}",
        f"- chunk count: {len(chunks)}",
        f"- price-volume share: {price_share:.3f}",
        f"- non-price-volume share: {non_price_share:.3f}",
        f"- dry_run: {dry_run}",
        "",
        "## Economic Theme Distribution",
        "",
    ]
    _append_counter(lines, theme_counts)
    lines.extend(["", "## Field Family Distribution", ""])
    _append_counter(lines, field_counts)
    lines.extend(["", "## Field Distribution", ""])
    _append_counter(lines, concrete_field_counts)
    lines.extend(["", "## Operator Pattern Distribution", ""])
    _append_counter(lines, pattern_counts)
    lines.extend(["", "## Template Distribution", ""])
    _append_counter(lines, template_counts)
    preflight = dict(preflight or build_preflight_report(selected, exact_duplicates=exact_duplicates_removed, near_duplicate_skipped=near_duplicate_skipped))
    lines.extend(
        [
            "",
            "## Preflight Safety",
            "",
            f"- exact duplicates removed: {preflight.get('exact_duplicates_removed', 0)}",
            f"- near duplicates skipped: {preflight.get('near_duplicates_skipped', 0)}",
            f"- price-volume share: {preflight.get('price_volume_share', 0):.3f}",
            f"- non-price-volume share: {preflight.get('non_price_volume_share', 0):.3f}",
            f"- max template concentration: {preflight.get('max_template_concentration', 0)}",
            f"- max field concentration: {preflight.get('max_field_concentration', 0)}",
            f"- max operator pattern concentration: {preflight.get('max_operator_pattern_concentration', 0)}",
            f"- recommended action: {preflight.get('recommended_action')}",
            "",
            "Top repeated fields:",
            "",
        ]
    )
    _append_counter(lines, dict(preflight.get("top_repeated_fields") or {}))
    lines.extend(["", "Top repeated expressions:", ""])
    _append_counter(lines, dict(preflight.get("top_repeated_expressions") or {}))
    lines.extend(
        [
            "",
            "## Top Selected Candidates",
            "",
            "| rank | queue_id | template_id | theme | field_family | score | cost | evidence penalty | expression |",
            "|---:|---|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in selected[:20]:
        lines.append(
            f"| {row.get('balanced_rank')} | {row.get('queue_id')} | {row.get('template_id')} | "
            f"{row.get('economic_theme')} | {row.get('field_family')} | {row.get('balanced_priority_score')} | "
            f"{row.get('estimated_runtime_cost')} | {row.get('evidence_penalty')} | {_md(row.get('expression'))} |"
        )
    lines.extend(["", "## Top Excluded Cheap But Low-Value Candidates", ""])
    _append_row_examples(lines, cheap_low_value_excluded)
    lines.extend(["", "## Top Excluded Duplicates / Near Duplicates", ""])
    _append_row_examples(lines, list(exact_duplicates_removed)[:10] + list(near_duplicate_skipped)[:10])
    lines.extend(["", "## Top Excluded Expensive Candidates", ""])
    _append_row_examples(lines, expensive_excluded)
    lines.extend(["", "## Evidence Penalties Applied", ""])
    applied = evidence.get("applied_penalties") if isinstance(evidence.get("applied_penalties"), list) else []
    if not applied:
        lines.append("- None")
    for item in applied[:20]:
        lines.append(f"- template_id={item.get('template_id')} queue_id={item.get('queue_id')} reason={item.get('reason')} penalty={item.get('penalty')}")
    lines.extend(
        [
            "",
            "## Output Paths",
            "",
            f"- balanced queue: {Path(out_queue).as_posix()}",
            f"- balanced chunks: {Path(out_chunks_dir).as_posix()}",
            "",
            "## Next Recommended Dry-Run",
            "",
            f"```cmd\n{next_command}\n```",
            "",
            "## Warnings",
            "",
            "- No WorldQuant API call was made.",
            "- Submit Alpha remains manual and disabled.",
        ]
    )
    return "\n".join(lines) + "\n"


def merge_candidate_sources(queue_rows: Sequence[Mapping[str, Any]], candidate_pool_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if queue_rows:
        candidate_index: dict[str, dict[str, Any]] = {}
        for row in candidate_pool_rows:
            key = _candidate_merge_key(row)
            if key:
                candidate_index[key] = dict(row)
        merged_rows: list[dict[str, Any]] = []
        for row in queue_rows:
            key = _candidate_merge_key(row)
            base = candidate_index.get(key, {})
            merged_rows.append({**base, **dict(row)})
        return merged_rows
    merged: dict[str, dict[str, Any]] = {}
    for row in candidate_pool_rows:
        merged[_candidate_merge_key(row) or _dedup_key(row)] = dict(row)
    for row in queue_rows:
        key = _candidate_merge_key(row) or _dedup_key(row)
        merged[key] = {**merged.get(key, {}), **dict(row)}
    return list(merged.values())


def build_preflight_report(
    selected: Sequence[Mapping[str, Any]],
    *,
    exact_duplicates: Sequence[Mapping[str, Any]] = (),
    near_duplicate_skipped: Sequence[Mapping[str, Any]] = (),
    min_price_volume_share: float = 0.10,
    max_price_volume_share: float = 0.25,
    max_per_template: int = 3,
    max_per_field: int = 4,
    max_per_operator_pattern: int = 6,
) -> dict[str, Any]:
    selected_count = len(selected)
    price_count = sum(1 for row in selected if _is_price_volume_row(row))
    price_share = price_count / selected_count if selected_count else 0.0
    non_price_share = 1.0 - price_share if selected_count else 0.0
    template_counts = Counter(_text(row.get("template_id")) or "unknown" for row in selected)
    field_counts = Counter(field for row in selected for field in _fields(_text(row.get("expression")), _operators(_text(row.get("expression")))))
    expression_counts = Counter(_normalize_expression(_text(row.get("expression"))) for row in selected)
    pattern_counts = Counter(_operator_pattern(row) for row in selected)
    action = "safe_to_simulate"
    if len(exact_duplicates) > max(2, selected_count * 0.10):
        action = "too_many_duplicates"
    elif price_share > max_price_volume_share:
        action = "too_much_price_volume"
    elif selected_count and price_share < min_price_volume_share:
        action = "too_little_control_group"
    elif (template_counts and max(template_counts.values()) > max_per_template) or (field_counts and max(field_counts.values()) > max_per_field) or (pattern_counts and max(pattern_counts.values()) > max_per_operator_pattern):
        action = "needs_more_diversity"
    return {
        "exact_duplicates_removed": len(exact_duplicates),
        "near_duplicates_skipped": len(near_duplicate_skipped),
        "price_volume_share": price_share,
        "non_price_volume_share": non_price_share,
        "max_template_concentration": max(template_counts.values()) if template_counts else 0,
        "max_field_concentration": max(field_counts.values()) if field_counts else 0,
        "max_operator_pattern_concentration": max(pattern_counts.values()) if pattern_counts else 0,
        "top_repeated_fields": dict(field_counts.most_common(10)),
        "top_repeated_expressions": dict(expression_counts.most_common(10)),
        "recommended_action": action,
    }


def _score_and_deduplicate(rows: Sequence[Mapping[str, Any]], evidence: Mapping[str, Any] | None, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    buckets: dict[str, dict[str, Any]] = {}
    duplicates: list[dict[str, Any]] = []
    for row in rows:
        score = compute_balanced_priority(row, evidence)
        enriched = dict(row)
        enriched.update(score.to_dict())
        enriched["dedup_key"] = _strong_dedup_key(enriched)
        enriched["near_duplicate_bucket"] = _near_duplicate_bucket(enriched)
        enriched["control_group_tag"] = "price_volume_control" if _is_price_volume_row(enriched) else "non_price_volume_alpha"
        enriched["diversity_cap_reason"] = ""
        enriched["_balanced_tiebreak"] = rng.random() * 0.000001 + _stable_noise(_text(enriched.get("queue_id") or enriched.get("candidate_id"))) * 0.000001
        key = enriched["dedup_key"]
        current = buckets.get(key)
        if current is None:
            buckets[key] = enriched
            continue
        winner, loser = _better_duplicate(current, enriched)
        buckets[key] = winner
        duplicate = dict(loser)
        duplicate["duplicate_of_queue_id"] = winner.get("queue_id")
        duplicate["diversity_cap_reason"] = "exact_duplicate_expression_settings"
        duplicates.append(duplicate)
    scored = list(buckets.values())
    scored.sort(
        key=lambda row: (
            -float(row["balanced_priority_score"]),
            float(row["estimated_runtime_cost"]),
            float(row["_balanced_tiebreak"]),
            _text(row.get("queue_id")),
        )
    )
    return scored, duplicates


def _better_duplicate(first: Mapping[str, Any], second: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    first_key = (
        float(first.get("balanced_priority_score") or 0),
        float(first.get("economic_strength_score") or 0),
        -float(first.get("estimated_runtime_cost") or 0),
        _text(first.get("queue_id")),
    )
    second_key = (
        float(second.get("balanced_priority_score") or 0),
        float(second.get("economic_strength_score") or 0),
        -float(second.get("estimated_runtime_cost") or 0),
        _text(second.get("queue_id")),
    )
    return (dict(second), dict(first)) if second_key > first_key else (dict(first), dict(second))


def _cap_block_reason(
    row: Mapping[str, Any],
    *,
    selected_count: int,
    target: int,
    max_per_template: int,
    max_per_theme: int,
    max_per_field_family: int,
    max_per_field: int,
    max_per_operator_pattern: int,
    max_near_duplicates_per_bucket: int,
    min_price_volume: int,
    max_price_volume: int,
    min_non_price_volume: int,
    counts_template: Counter[str],
    counts_theme: Counter[str],
    counts_field: Counter[str],
    counts_concrete_field: Counter[str],
    counts_pattern: Counter[str],
    counts_near: Counter[str],
) -> str:
    template = _text(row.get("template_id")) or "unknown"
    theme = _text(row.get("economic_theme")) or "unknown"
    field = _text(row.get("field_family")) or "unknown"
    pattern = _operator_pattern(row)
    near = _text(row.get("near_duplicate_bucket"))
    concrete_fields = _fields(_text(row.get("expression")), _operators(_text(row.get("expression"))))
    if counts_template[template] >= max_per_template:
        return "max_per_template_cap"
    if counts_theme[theme] >= max_per_theme:
        return "max_per_theme_cap"
    if counts_field[field] >= max_per_field_family:
        return "max_per_field_family_cap"
    if any(counts_concrete_field[item] >= max_per_field for item in concrete_fields):
        return "max_per_field_cap"
    if counts_pattern[pattern] >= max_per_operator_pattern:
        return "max_per_operator_pattern_cap"
    if near and counts_near[near] >= max_near_duplicates_per_bucket:
        return "max_near_duplicate_bucket_cap"
    remaining_slots = target - selected_count
    non_price_selected = selected_count - counts_field["price_volume"]
    if _is_price_volume_row(row):
        if counts_field["price_volume"] >= max_price_volume:
            return "max_price_volume_share_cap"
        if non_price_selected + remaining_slots - 1 < min_non_price_volume:
            return "min_non_price_volume_reserve"
    return ""


def _accept(
    row: Mapping[str, Any],
    selected: list[dict[str, Any]],
    selected_ids: set[str],
    counts_template: Counter[str],
    counts_theme: Counter[str],
    counts_field: Counter[str],
    counts_concrete_field: Counter[str],
    counts_pattern: Counter[str],
    counts_near: Counter[str],
) -> None:
    clone = dict(row)
    selected.append(clone)
    selected_ids.add(_dedup_key(clone))
    counts_template[_text(clone.get("template_id")) or "unknown"] += 1
    counts_theme[_text(clone.get("economic_theme")) or "unknown"] += 1
    counts_field[_text(clone.get("field_family")) or "unknown"] += 1
    for field in _fields(_text(clone.get("expression")), _operators(_text(clone.get("expression")))):
        counts_concrete_field[field] += 1
    counts_pattern[_operator_pattern(clone)] += 1
    counts_near[_text(clone.get("near_duplicate_bucket"))] += 1


def _decrement_counts(
    row: Mapping[str, Any],
    counts_template: Counter[str],
    counts_theme: Counter[str],
    counts_field: Counter[str],
    counts_concrete_field: Counter[str],
    counts_pattern: Counter[str],
    counts_near: Counter[str],
) -> None:
    counts_template[_text(row.get("template_id")) or "unknown"] -= 1
    counts_theme[_text(row.get("economic_theme")) or "unknown"] -= 1
    counts_field[_text(row.get("field_family")) or "unknown"] -= 1
    for field in _fields(_text(row.get("expression")), _operators(_text(row.get("expression")))):
        counts_concrete_field[field] -= 1
    counts_pattern[_operator_pattern(row)] -= 1
    counts_near[_text(row.get("near_duplicate_bucket"))] -= 1


def _add_penalties(
    row: Mapping[str, Any],
    penalty: float,
    template_penalties: defaultdict[str, float],
    theme_penalties: defaultdict[str, float],
    field_penalties: defaultdict[str, float],
    candidate_penalties: defaultdict[str, float],
    expression_penalties: defaultdict[str, float],
) -> None:
    if _text(row.get("template_id")):
        template_penalties[_text(row.get("template_id"))] += penalty
    if _text(row.get("economic_theme")):
        theme_penalties[_text(row.get("economic_theme"))] += penalty * 0.5
    if _text(row.get("field_family")):
        field_penalties[_text(row.get("field_family"))] += penalty * 0.25
    if _text(row.get("candidate_id")):
        candidate_penalties[_text(row.get("candidate_id"))] += penalty
    if _expression_key(row):
        expression_penalties[_expression_key(row)] += penalty


def _lookup_penalty(evidence: Mapping[str, Any], bucket: str, key: str) -> float:
    if not key:
        return 0.0
    values = evidence.get(bucket)
    if not isinstance(values, Mapping):
        return 0.0
    return _number(values.get(key)) or 0.0


def _operators(expression: str) -> list[str]:
    return [operator.lower() for operator in OPERATOR_RE.findall(expression)]


def _fields(expression: str, operators: Sequence[str]) -> list[str]:
    operator_set = set(operators) | RESERVED
    fields: list[str] = []
    for token in FIELD_RE.findall(expression):
        lower = token.lower()
        if lower in operator_set:
            continue
        if re.fullmatch(r"\d+", token):
            continue
        if "_" in token or lower in PRICE_VOLUME_FIELDS or lower.startswith(("mdl", "anl", "fnd", "pv", "vol")):
            fields.append(lower)
    return _unique(fields)


def _contains_heavy_model_field(fields: Sequence[str]) -> bool:
    return any("model" in field or "qes" in field or "sinc" in field or field.startswith("mdl") for field in fields)


def _is_simple_price_volume(row: Mapping[str, Any], fields: Sequence[str], operators: Sequence[str]) -> bool:
    if _text(row.get("field_family")) != "price_volume":
        return False
    if not fields or not all(field in PRICE_VOLUME_FIELDS for field in fields):
        return False
    return set(operators).issubset(SIMPLE_PRICE_VOLUME_OPERATORS) and len(operators) <= 3


def _is_price_volume_row(row: Mapping[str, Any]) -> bool:
    return _text(row.get("field_family")) == "price_volume"


def _diversity_bucket(row: Mapping[str, Any], operators: Sequence[str]) -> str:
    return "|".join(
        [
            _text(row.get("economic_theme")) or "unknown_theme",
            _text(row.get("field_family")) or "unknown_family",
            ",".join(operators[:4]) or "no_ops",
        ]
    )


def _operator_pattern(row: Mapping[str, Any]) -> str:
    operators = _operators(_text(row.get("expression")))
    return ">".join(operators[:5]) or "no_ops"


def _main_operator_pattern(row: Mapping[str, Any]) -> str:
    operators = _operators(_text(row.get("expression")))
    return ">".join(operators[:3]) or "no_ops"


def _near_duplicate_bucket(row: Mapping[str, Any]) -> str:
    expression = _text(row.get("expression"))
    operators = _operators(expression)
    fields = _fields(expression, operators)
    field = fields[0] if fields else "unknown_field"
    lookbacks = [int(float(value)) for value in NUMBER_RE.findall(expression)]
    lookback = max(lookbacks) if lookbacks else 0
    return "|".join([_text(row.get("economic_theme")) or "unknown_theme", field, _main_operator_pattern(row), _lookback_bucket(lookback)])


def _lookback_bucket(value: int) -> str:
    if value <= 0:
        return "lb_none"
    if value <= 5:
        return "lb_1_5"
    if value <= 10:
        return "lb_6_10"
    if value <= 20:
        return "lb_11_20"
    if value <= 40:
        return "lb_21_40"
    if value <= 60:
        return "lb_41_60"
    if value <= 120:
        return "lb_61_120"
    return "lb_121_plus"


def _expression_key(row: Mapping[str, Any]) -> str:
    return _text(row.get("expression_hash") or row.get("dedup_key") or row.get("expression"))


def _dedup_key(row: Mapping[str, Any]) -> str:
    value = _text(row.get("dedup_key"))
    if value and value.startswith("expr_settings:"):
        return value
    for key in ("candidate_id", "queue_id", "dedup_key"):
        value = _text(row.get(key))
        if value:
            return f"{key}:{value}"
    return f"expression:{_text(row.get('expression'))}"


def _strong_dedup_key(row: Mapping[str, Any]) -> str:
    settings = row.get("settings") if isinstance(row.get("settings"), Mapping) else {}
    parts = [
        _normalize_expression(_text(row.get("expression"))),
        _setting(row, settings, "region"),
        _setting(row, settings, "universe"),
        _setting(row, settings, "delay"),
        _setting(row, settings, "neutralization"),
        _setting(row, settings, "decay"),
        _setting(row, settings, "truncation"),
        _setting(row, settings, "pasteurization"),
        _setting(row, settings, "nan_handling", "nanHandling"),
        _setting(row, settings, "unit_handling", "unitHandling"),
        _setting(row, settings, "language"),
    ]
    return "expr_settings:" + hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def _setting(row: Mapping[str, Any], settings: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return _text(value).lower()
        value = settings.get(key)
        if value not in (None, ""):
            return _text(value).lower()
    return ""


def _normalize_expression(expression: str) -> str:
    return re.sub(r"\s+", "", expression.lower())


def _candidate_merge_key(row: Mapping[str, Any]) -> str:
    for key in ("candidate_id", "dedup_key"):
        value = _text(row.get(key))
        if value:
            return f"{key}:{value}"
    expression = _text(row.get("expression"))
    template = _text(row.get("template_id"))
    return f"template_expr:{template}|{expression}" if expression else ""


def _nesting_depth(expression: str) -> int:
    depth = 0
    max_depth = 0
    for char in expression:
        if char == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif char == ")":
            depth = max(0, depth - 1)
    return max_depth


def _number(value: Any) -> float | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _stable_noise(value: str) -> float:
    digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:12]
    return int(digest, 16) / float(0xFFFFFFFFFFFF)


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            handle.write("\n")
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _append_counter(lines: list[str], values: Mapping[str, int] | Counter[str]) -> None:
    if not values:
        lines.append("- None")
        return
    for key, value in sorted(values.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"- {key}: {value}")


def _append_row_examples(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        lines.append("- None")
        return
    for row in rows[:20]:
        lines.append(
            f"- queue_id={row.get('queue_id')} theme={row.get('economic_theme')} "
            f"score={row.get('balanced_priority_score')} cost={row.get('estimated_runtime_cost')} "
            f"expression={row.get('expression')}"
        )


def _md(value: Any) -> str:
    return str(value).replace("|", "/").replace("\n", " ")


def _text(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    return str(value).strip()


def _unique(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
