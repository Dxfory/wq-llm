"""P10 Template Lab factor-family dedup and overfit-control sidecar.

This module filters P8B evolved candidates before a future P9 next-batch
selector. It is intentionally read-only with respect to mining/runtime state:
no LLM calls, no WorldQuant API calls, no simulation submit/poll calls, no
Submit Alpha, no credential access, no DB writes, and no GUI/Step4/Step5/Step6
or alpha_factory runtime changes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_EVOLVED_CANDIDATES = Path("generation_two/memory/template_lab_evolved_candidates.jsonl")
DEFAULT_EVOLVED_SEED_POOL = Path("generation_two/memory/template_seed_pool_evolved.jsonl")
DEFAULT_GLOBAL_RESULTS = Path("generation_two/memory/template_lab_global_results.csv")
DEFAULT_DASHBOARD_JSON = Path("generation_two/memory/template_lab_mining_dashboard.json")
DEFAULT_TEMPLATE_LEADERBOARD = Path("generation_two/memory/template_lab_template_leaderboard.csv")
DEFAULT_FIELD_LEADERBOARD = Path("generation_two/memory/template_lab_field_leaderboard.csv")
DEFAULT_TRANSFORM_LEADERBOARD = Path("generation_two/memory/template_lab_transform_leaderboard.csv")
DEFAULT_BALANCED_QUEUE = Path("generation_two/memory/template_lab_balanced_queue.jsonl")
DEFAULT_LLM_RECOMMENDATIONS = Path("generation_two/memory/template_lab_llm_recommendations.json")
DEFAULT_LLM_CONTEXT = Path("generation_two/memory/template_lab_llm_context.json")
DEFAULT_OUT_CANDIDATES = Path("generation_two/memory/template_lab_deduped_candidates.jsonl")
DEFAULT_OUT_FAMILY_INDEX = Path("generation_two/memory/template_lab_factor_family_index.json")
DEFAULT_OUT_AUDIT = Path("generation_two/memory/template_lab_similarity_audit.jsonl")
DEFAULT_OUT_STATE = Path("generation_two/memory/template_lab_dedup_state.json")
DEFAULT_OUT_REPORT = Path("generation_two/reports/template_lab_factor_dedup_report.md")

SAFE_OPERATORS = {"rank", "ts_mean", "ts_delta", "ts_zscore", "ts_rank", "ts_min", "ts_max", "decay_linear"}
UNSAFE_MARKERS = (
    ";",
    "import",
    "exec",
    "eval",
    "open(",
    "os.",
    "subprocess",
    "requests",
    "http",
    "credential",
    "token",
    "cookie",
    "submit alpha",
    "worldquant api",
)
CONFIDENCE_SCORE = {"high": 1.0, "medium": 0.65, "low": 0.35}


class FactorDedupError(ValueError):
    """Raised when P10 cannot safely process inputs."""


def build_template_lab_factor_dedup(
    *,
    evolved_candidates: str | Path = DEFAULT_EVOLVED_CANDIDATES,
    evolved_seed_pool: str | Path = DEFAULT_EVOLVED_SEED_POOL,
    global_results: str | Path = DEFAULT_GLOBAL_RESULTS,
    dashboard_json: str | Path = DEFAULT_DASHBOARD_JSON,
    template_leaderboard: str | Path = DEFAULT_TEMPLATE_LEADERBOARD,
    field_leaderboard: str | Path = DEFAULT_FIELD_LEADERBOARD,
    transform_leaderboard: str | Path = DEFAULT_TRANSFORM_LEADERBOARD,
    balanced_queue: str | Path = DEFAULT_BALANCED_QUEUE,
    llm_recommendations: str | Path = DEFAULT_LLM_RECOMMENDATIONS,
    llm_context: str | Path = DEFAULT_LLM_CONTEXT,
    max_per_field: int = 3,
    max_per_field_family: int = 5,
    max_per_template: int = 5,
    max_per_transform_signature: int = 6,
    max_per_parent_template: int = 5,
    near_duplicate_threshold: float = 0.85,
    generated_at: str | None = None,
) -> dict[str, Any]:
    generated_at = generated_at or _now()
    paths = {
        "evolved_candidates": str(evolved_candidates),
        "evolved_seed_pool": str(evolved_seed_pool),
        "global_results": str(global_results),
        "dashboard_json": str(dashboard_json),
        "template_leaderboard": str(template_leaderboard),
        "field_leaderboard": str(field_leaderboard),
        "transform_leaderboard": str(transform_leaderboard),
        "balanced_queue": str(balanced_queue),
        "llm_recommendations": str(llm_recommendations),
        "llm_context": str(llm_context),
    }
    candidates = _load_jsonl(Path(evolved_candidates))
    seed_rows = _load_jsonl(Path(evolved_seed_pool))
    global_rows = _load_csv(Path(global_results))
    dashboard = _load_json(Path(dashboard_json))
    template_rows = _load_csv(Path(template_leaderboard))
    field_rows = _load_csv(Path(field_leaderboard))
    transform_rows = _load_csv(Path(transform_leaderboard))
    balanced_rows = _load_jsonl(Path(balanced_queue))
    recommendations = _load_json(Path(llm_recommendations))
    context = _load_json(Path(llm_context))

    history = _build_history(
        seed_rows=seed_rows,
        global_rows=global_rows,
        template_rows=template_rows,
        field_rows=field_rows,
        transform_rows=transform_rows,
        balanced_rows=balanced_rows,
    )
    recommendation_source = _recommendation_source(recommendations, context)
    annotated = [
        _annotate_candidate(row, history=history, recommendation_source=recommendation_source)
        for row in candidates
    ]
    safe_candidates = [row for row in annotated if row["safe_to_simulate"] and not row["blocked_reason"]]
    unsafe_rows = [row for row in annotated if row not in safe_candidates]
    for row in unsafe_rows:
        row["dedup_status"] = "unsafe_removed"
        row["p10_score"] = 0.0
        row["p10_reasons"].append("unsafe_or_blocked_before_p10")

    duplicates_removed, exact_keep = _remove_exact_duplicates(safe_candidates)
    near_removed, near_keep = _remove_near_duplicates(exact_keep, near_duplicate_threshold)
    concentration_removed, kept_rows = _apply_concentration_caps(
        near_keep,
        max_per_field=max(1, max_per_field),
        max_per_field_family=max(1, max_per_field_family),
        max_per_template=max(1, max_per_template),
        max_per_transform_signature=max(1, max_per_transform_signature),
        max_per_parent_template=max(1, max_per_parent_template),
    )

    for row in kept_rows:
        if _is_cautious(row):
            row["dedup_status"] = "weak_family_keep_cautious"
            row["p10_reasons"].append("kept_with_history_or_evidence_risk")
        else:
            row["dedup_status"] = "keep"
        row["ready_for_p9"] = True

    removed_rows = unsafe_rows + duplicates_removed + near_removed + concentration_removed
    for row in removed_rows:
        row["ready_for_p9"] = False
    audit_rows = _audit_rows(removed_rows + [row for row in kept_rows if _is_cautious(row)])
    family_index = _build_family_index(kept_rows + removed_rows, history)
    state = _state(
        generated_at=generated_at,
        paths=paths,
        input_candidates=len(candidates),
        safe_candidates=len(safe_candidates),
        kept_candidates=len(kept_rows),
        removed_duplicates=len(duplicates_removed),
        removed_near_duplicates=len(near_removed),
        removed_concentration=len(concentration_removed),
        removed_unsafe=len(unsafe_rows),
        weak_family_keep_cautious=sum(1 for row in kept_rows if row["dedup_status"] == "weak_family_keep_cautious"),
        family_count=len(family_index.get("families", [])),
    )
    return {
        "deduped_candidates": kept_rows,
        "family_index": family_index,
        "audit_rows": audit_rows,
        "state": state,
        "report": render_factor_dedup_report(state, kept_rows, removed_rows, family_index, dashboard),
    }


def write_template_lab_factor_dedup_outputs(
    result: Mapping[str, Any],
    *,
    out_candidates: str | Path = DEFAULT_OUT_CANDIDATES,
    out_family_index: str | Path = DEFAULT_OUT_FAMILY_INDEX,
    out_audit: str | Path = DEFAULT_OUT_AUDIT,
    out_state: str | Path = DEFAULT_OUT_STATE,
    out_report: str | Path = DEFAULT_OUT_REPORT,
) -> dict[str, str]:
    candidate_path = Path(out_candidates)
    family_path = Path(out_family_index)
    audit_path = Path(out_audit)
    state_path = Path(out_state)
    report_path = Path(out_report)
    for path in (candidate_path, family_path, audit_path, state_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(candidate_path, result.get("deduped_candidates", []))
    family_path.write_text(json.dumps(result.get("family_index", {}), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_jsonl(audit_path, result.get("audit_rows", []))
    state_path.write_text(json.dumps(result.get("state", {}), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(_text(result.get("report")), encoding="utf-8")
    return {
        "deduped_candidates": str(candidate_path),
        "family_index": str(family_path),
        "similarity_audit": str(audit_path),
        "state": str(state_path),
        "report": str(report_path),
    }


def parse_expression_features(expression: str) -> dict[str, Any]:
    normalized = normalize_expression(expression)
    operators = [op for op in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", normalized) if op in SAFE_OPERATORS]
    identifiers = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", normalized)
    fields = []
    for identifier in identifiers:
        if identifier in SAFE_OPERATORS:
            continue
        if identifier not in fields:
            fields.append(identifier)
    windows = re.findall(r"(?<=,)\s*(-?\d+)\s*(?=[,)])", normalized)
    families = [field_family_for_field(field) for field in fields]
    structural = normalized
    for field in sorted(fields, key=len, reverse=True):
        structural = re.sub(rf"\b{re.escape(field)}\b", "FIELD", structural)
    structural = re.sub(r"(?<=,)-?\d+(?=[,)])", "WINDOW", structural)
    transform_signature = ">".join(operators)
    field_signature = ",".join(fields) or "none"
    field_family_signature = ",".join(families) or "unknown"
    window_signature = ",".join(windows) or "none"
    factor_basis = "|".join([structural, field_family_signature, transform_signature, window_signature])
    return {
        "expression_normalized": normalized,
        "expression_hash": _sha1(normalized),
        "operators": operators,
        "fields": fields,
        "windows": windows,
        "structural_signature": structural,
        "field_signature": field_signature,
        "field_family_signature": field_family_signature,
        "transform_signature": transform_signature or "none",
        "window_signature": window_signature,
        "factor_family_id": "family_" + _sha1(factor_basis)[:16],
    }


def normalize_expression(expression: Any) -> str:
    text = _text(expression)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*([(),])\s*", r"\1", text)
    return text.strip()


def field_family_for_field(field: str) -> str:
    name = _text(field).lower()
    if not name:
        return "unknown"
    if name.startswith("anl10_"):
        return "analyst_revision_estimate"
    if name.startswith("anl14_"):
        return "valuation_actual_value"
    if name.startswith("mdl"):
        return "model_derived"
    if name in {"adv20", "volume", "vwap"} or name.startswith("adv"):
        return "liquidity_volume"
    if name in {"close", "open", "high", "low"}:
        return "price"
    if name == "returns" or name.startswith("returns"):
        return "returns"
    return "unknown"


def similarity_score(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    if left.get("expression_hash") and left.get("expression_hash") == right.get("expression_hash"):
        return 1.0
    score = 0.0
    if left.get("structural_signature") == right.get("structural_signature"):
        score += 0.30
    if left.get("field_signature") == right.get("field_signature"):
        score += 0.25
    if left.get("field_family_signature") == right.get("field_family_signature"):
        score += 0.15
    if left.get("transform_signature") == right.get("transform_signature"):
        score += 0.15
    if left.get("window_signature") == right.get("window_signature"):
        score += 0.10
    if left.get("template_id") == right.get("template_id"):
        score += 0.10
    if left.get("parent_template_id") and left.get("parent_template_id") == right.get("parent_template_id"):
        score += 0.05
    return round(min(1.0, score), 6)


def render_factor_dedup_report(
    state: Mapping[str, Any],
    kept_rows: Sequence[Mapping[str, Any]],
    removed_rows: Sequence[Mapping[str, Any]],
    family_index: Mapping[str, Any],
    dashboard: Mapping[str, Any],
) -> str:
    removed_counts = Counter(_text(row.get("dedup_status")) for row in removed_rows)
    risk_counts = Counter(flag for row in list(kept_rows) + list(removed_rows) for flag in _list(row.get("p10_risk_flags")))
    dashboard_summary = _mapping(dashboard.get("executive_summary"))
    lines = [
        "# Template Lab Factor Dedup Report",
        "",
        "## Executive Summary",
        "",
        f"- Generated: {state.get('generated_at', '')}",
        f"- Input candidates: {state.get('input_candidates', 0)}",
        f"- Safe candidates: {state.get('safe_candidates', 0)}",
        f"- Kept candidates: {state.get('kept_candidates', 0)}",
        f"- Removed duplicates: {state.get('removed_duplicates', 0)}",
        f"- Removed near duplicates: {state.get('removed_near_duplicates', 0)}",
        f"- Removed concentration: {state.get('removed_concentration', 0)}",
        f"- Removed unsafe: {state.get('removed_unsafe', 0)}",
        f"- Weak-family cautious keeps: {state.get('weak_family_keep_cautious', 0)}",
        f"- Families indexed: {state.get('family_count', 0)}",
        f"- Dashboard best Sharpe: {_fmt(dashboard_summary.get('best_sharpe'))}",
        "",
        "## Inputs and Outputs",
        "",
        f"- Deduped candidates: {DEFAULT_OUT_CANDIDATES}",
        f"- Factor family index: {DEFAULT_OUT_FAMILY_INDEX}",
        f"- Similarity audit: {DEFAULT_OUT_AUDIT}",
        "",
        "## Candidate Counts",
        "",
    ]
    for key in (
        "input_candidates",
        "safe_candidates",
        "kept_candidates",
        "removed_duplicates",
        "removed_near_duplicates",
        "removed_concentration",
        "removed_unsafe",
        "weak_family_keep_cautious",
    ):
        lines.append(f"- {key}: {state.get(key, 0)}")
    lines.extend(["", "## Kept Candidates", ""])
    lines.extend(_table(kept_rows, ["candidate_id", "dedup_status", "p10_score", "field_family_signature", "transform_signature", "window_signature"], 30))
    lines.extend(["", "## Removed Duplicates", ""])
    lines.extend(_table([row for row in removed_rows if row.get("dedup_status") == "duplicate_removed"], ["candidate_id", "nearest_neighbor_candidate_id", "nearest_neighbor_similarity", "p10_reasons"], 30))
    lines.extend(["", "## Near-Duplicate Clusters", ""])
    lines.extend(_table([row for row in removed_rows if row.get("dedup_status") == "near_duplicate_removed"], ["candidate_id", "nearest_neighbor_candidate_id", "nearest_neighbor_similarity", "p10_reasons"], 30))
    lines.extend(["", "## Concentration Removals", ""])
    lines.extend(_table([row for row in removed_rows if row.get("dedup_status") == "concentration_removed"], ["candidate_id", "field_signature", "field_family_signature", "transform_signature", "p10_reasons"], 30))
    lines.extend(
        [
            "",
            "## Risk Flags",
            "",
            f"- Removed status counts: {', '.join(f'{key}={value}' for key, value in sorted(removed_counts.items())) or 'none'}",
            f"- Top risk flags: {', '.join(f'{key}={value}' for key, value in risk_counts.most_common(12)) or 'none'}",
            "",
            "## Factor Family Summary",
            "",
        ]
    )
    lines.extend(_table(_list(family_index.get("families")), ["family_id", "field_family", "candidate_count", "kept_count", "removed_count", "historical_sample_count", "historical_mean_sharpe", "recommendation", "risk_flags"], 30))
    lines.extend(["", "## Top Kept Candidates", ""])
    lines.extend(_table(sorted(kept_rows, key=lambda row: _number(row.get("p10_score")) or 0.0, reverse=True), ["candidate_id", "expression", "p10_score", "p10_risk_flags", "p10_reasons"], 20))
    lines.extend(
        [
            "",
            "## Safety Checklist",
            "",
            "- LLM called: false",
            "- API called: false",
            "- WorldQuant API called: false",
            "- Simulation submit/poll called: false",
            "- Submit Alpha called: false",
            "- DB modified: false",
            "- GUI/Step4/Step5/Step6 modified: false",
            "- alpha_factory runtime modified: false",
            "",
            "## Next Phase",
            "",
            "P9 Next Batch Selector",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _annotate_candidate(row: Mapping[str, Any], *, history: Mapping[str, Any], recommendation_source: str) -> dict[str, Any]:
    candidate = dict(row)
    expression = _text(candidate.get("expression"))
    features = parse_expression_features(expression)
    candidate.update(features)
    candidate["safe_to_simulate"] = bool(candidate.get("safe_to_simulate")) and _is_safe_expression(expression, features)
    candidate["blocked_reason"] = _text(candidate.get("blocked_reason"))
    candidate["p10_risk_flags"] = _p10_risk_flags(candidate, history, recommendation_source)
    candidate["p10_reasons"] = _p10_reasons(candidate)
    candidate["nearest_neighbor_candidate_id"] = ""
    candidate["nearest_neighbor_similarity"] = 0.0
    candidate["p10_score"] = _p10_score(candidate, nearest_similarity=0.0, recommendation_source=recommendation_source)
    candidate["dedup_status"] = "pending"
    candidate["ready_for_p9"] = False
    return candidate


def _is_safe_expression(expression: str, features: Mapping[str, Any]) -> bool:
    lower = _text(expression).lower()
    if not lower:
        return False
    if any(marker in lower for marker in UNSAFE_MARKERS):
        return False
    operators = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", lower)
    if any(operator not in SAFE_OPERATORS for operator in operators):
        return False
    if lower.count("(") != lower.count(")"):
        return False
    return bool(features.get("fields"))


def _remove_exact_duplicates(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_text(row.get("expression_hash"))].append(row)
    removed: list[dict[str, Any]] = []
    keep: list[dict[str, Any]] = []
    for group in groups.values():
        ranked = sorted(group, key=_candidate_sort_key, reverse=True)
        survivor = ranked[0]
        keep.append(survivor)
        for row in ranked[1:]:
            row["dedup_status"] = "duplicate_removed"
            row["nearest_neighbor_candidate_id"] = survivor.get("candidate_id", "")
            row["nearest_neighbor_similarity"] = 1.0
            row["p10_reasons"].append("exact_expression_duplicate")
            row["p10_score"] = _p10_score(row, nearest_similarity=1.0, recommendation_source="")
            removed.append(row)
    return removed, sorted(keep, key=_candidate_sort_key, reverse=True)


def _remove_near_duplicates(rows: Sequence[dict[str, Any]], threshold: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    removed: list[dict[str, Any]] = []
    keep: list[dict[str, Any]] = []
    for row in sorted(rows, key=_candidate_sort_key, reverse=True):
        nearest_id = ""
        nearest_similarity = 0.0
        for kept in keep:
            score = similarity_score(row, kept)
            if score > nearest_similarity:
                nearest_similarity = score
                nearest_id = _text(kept.get("candidate_id"))
        row["nearest_neighbor_candidate_id"] = nearest_id
        row["nearest_neighbor_similarity"] = nearest_similarity
        row["p10_score"] = _p10_score(row, nearest_similarity=nearest_similarity, recommendation_source="")
        if nearest_similarity >= threshold:
            row["dedup_status"] = "near_duplicate_removed"
            row["p10_reasons"].append("similarity_threshold_exceeded")
            removed.append(row)
        else:
            keep.append(row)
    return removed, keep


def _apply_concentration_caps(
    rows: Sequence[dict[str, Any]],
    *,
    max_per_field: int,
    max_per_field_family: int,
    max_per_template: int,
    max_per_transform_signature: int,
    max_per_parent_template: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    counters: dict[str, Counter[str]] = {
        "field": Counter(),
        "field_family": Counter(),
        "template": Counter(),
        "transform": Counter(),
        "parent": Counter(),
    }
    removed: list[dict[str, Any]] = []
    keep: list[dict[str, Any]] = []
    for row in sorted(rows, key=_candidate_sort_key, reverse=True):
        field_key = _first_csv(row.get("field_signature"))
        family_key = _text(row.get("field_family_signature"))
        template_key = _text(row.get("template_id"))
        transform_key = _text(row.get("transform_signature"))
        parent_key = _text(row.get("parent_template_id"))
        reason = ""
        if counters["field"][field_key] >= max_per_field:
            reason = "field_cap_exceeded"
        elif counters["field_family"][family_key] >= max_per_field_family:
            reason = "field_family_cap_exceeded"
        elif counters["template"][template_key] >= max_per_template:
            reason = "template_cap_exceeded"
        elif counters["transform"][transform_key] >= max_per_transform_signature:
            reason = "transform_cap_exceeded"
        elif counters["parent"][parent_key] >= max_per_parent_template:
            reason = "parent_template_cap_exceeded"
        if reason:
            row["dedup_status"] = "concentration_removed"
            row["p10_reasons"].append(reason)
            if "overrepresented_family" not in row["p10_risk_flags"]:
                row["p10_risk_flags"].append("overrepresented_family")
            row["p10_score"] = _p10_score(row, nearest_similarity=row.get("nearest_neighbor_similarity", 0.0), recommendation_source="")
            removed.append(row)
            continue
        counters["field"][field_key] += 1
        counters["field_family"][family_key] += 1
        counters["template"][template_key] += 1
        counters["transform"][transform_key] += 1
        counters["parent"][parent_key] += 1
        keep.append(row)
    return removed, keep


def _build_history(
    *,
    seed_rows: Sequence[Mapping[str, Any]],
    global_rows: Sequence[Mapping[str, Any]],
    template_rows: Sequence[Mapping[str, Any]],
    field_rows: Sequence[Mapping[str, Any]],
    transform_rows: Sequence[Mapping[str, Any]],
    balanced_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    template_index = {_text(row.get("template_id")): row for row in template_rows if _text(row.get("template_id"))}
    seed_index = {_text(row.get("template_id")): row for row in seed_rows if _text(row.get("template_id"))}
    field_index = {_text(row.get("name") or row.get("field")): row for row in field_rows if _text(row.get("name") or row.get("field"))}
    transform_index = {_text(row.get("name")): row for row in transform_rows if _text(row.get("name"))}
    existing_expressions = {_sha1(normalize_expression(row.get("expression"))) for row in list(global_rows) + list(balanced_rows) if _text(row.get("expression"))}
    family_stats: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    field_family_stats: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in global_rows:
        expression = _text(row.get("expression"))
        if not expression:
            continue
        features = parse_expression_features(expression)
        family_stats[features["factor_family_id"]].append(row)
        field_family_stats[features["field_family_signature"]].append(row)
    return {
        "template_index": template_index,
        "seed_index": seed_index,
        "field_index": field_index,
        "transform_index": transform_index,
        "existing_expression_hashes": existing_expressions,
        "family_stats": family_stats,
        "field_family_stats": field_family_stats,
    }


def _p10_risk_flags(candidate: Mapping[str, Any], history: Mapping[str, Any], recommendation_source: str) -> list[str]:
    flags = list(_list(candidate.get("risk_flags")))
    template_rows = history["template_index"]
    field_rows = history["field_index"]
    transform_rows = history["transform_index"]
    family_rows = history["family_stats"].get(candidate.get("factor_family_id"), [])
    field_family_rows = history["field_family_stats"].get(candidate.get("field_family_signature"), [])

    template_id = _text(candidate.get("template_id"))
    parent_template_id = _text(candidate.get("parent_template_id"))
    template_history = _mapping(template_rows.get(template_id) or template_rows.get(parent_template_id))
    if _is_weak_history(template_history):
        flags.append("weak_template_history")
    if _number(template_history.get("low_sharpe_rate")) and (_number(template_history.get("low_sharpe_rate")) or 0) >= 0.8:
        flags.append("repeated_low_sharpe_family")
    if not template_history:
        flags.append("missing_metrics_family")

    for field in _list(candidate.get("fields")):
        field_history = _mapping(field_rows.get(_text(field)))
        if _is_weak_history(field_history):
            flags.append("weak_field_history")
        if field_history and _sample_count(field_history) < 3:
            flags.append("low_evidence_family")
        if not field_history:
            flags.append("missing_metrics_family")

    for transform in _list(candidate.get("operators")) + [f"window_{window}" for window in _list(candidate.get("windows"))]:
        transform_history = _mapping(transform_rows.get(_text(transform)))
        if _is_weak_history(transform_history):
            flags.append("weak_transform_history")
        if transform_history and _sample_count(transform_history) < 3:
            flags.append("low_evidence_family")

    if family_rows:
        stats = _metrics_summary(family_rows)
        if (stats.get("mean_sharpe") or 0) < 0:
            flags.append("weak_field_history")
        if (stats.get("mean_turnover") or 0) > 0.7:
            flags.append("high_turnover_history")
        if (stats.get("mean_drawdown") or 0) > 0.2:
            flags.append("drawdown_risk_history")
        if stats.get("long_short_imbalance"):
            flags.append("long_short_imbalance_history")
    elif field_family_rows:
        stats = _metrics_summary(field_family_rows)
        if (stats.get("mean_sharpe") or 0) < 0:
            flags.append("weak_field_history")

    if candidate.get("expression_hash") in history["existing_expression_hashes"]:
        flags.append("existing_expression_seen")
    if recommendation_source == "rule_based_fallback":
        flags.append("rule_based_fallback_confidence_penalty")
    return sorted(set(_text(flag) for flag in flags if _text(flag)))


def _p10_reasons(candidate: Mapping[str, Any]) -> list[str]:
    reasons = ["parsed_expression_signatures"]
    if candidate.get("p10_risk_flags"):
        reasons.append("risk_flags_attached")
    if candidate.get("existing_expression_seen") in _list(candidate.get("p10_risk_flags")):
        reasons.append("seen_in_existing_results_or_queue")
    return reasons


def _p10_score(candidate: Mapping[str, Any], *, nearest_similarity: float | Any, recommendation_source: str) -> float:
    priority = int(_number(candidate.get("priority")) or 10)
    confidence = CONFIDENCE_SCORE.get(_text(candidate.get("confidence")), 0.35)
    nearest = _number(nearest_similarity) or 0.0
    risk_count = len(_list(candidate.get("p10_risk_flags")))
    score = 55.0
    score += max(0, 10 - priority) * 2.0
    score += confidence * 12.0
    score += (1.0 - min(1.0, nearest)) * 12.0
    if candidate.get("field_family_signature") not in {"unknown", ""}:
        score += 3.0
    score -= risk_count * 3.5
    if "weak_template_history" in _list(candidate.get("p10_risk_flags")):
        score -= 6.0
    if "weak_field_history" in _list(candidate.get("p10_risk_flags")):
        score -= 6.0
    if "existing_expression_seen" in _list(candidate.get("p10_risk_flags")):
        score -= 10.0
    if recommendation_source == "rule_based_fallback" or "rule_based_fallback_confidence_penalty" in _list(candidate.get("p10_risk_flags")):
        score -= 4.0
    if not candidate.get("safe_to_simulate"):
        score = 0.0
    return round(max(0.0, min(100.0, score)), 6)


def _candidate_sort_key(row: Mapping[str, Any]) -> tuple[float, float, float]:
    priority = _number(row.get("priority")) or 999.0
    confidence = CONFIDENCE_SCORE.get(_text(row.get("confidence")), 0.0)
    risk_count = len(_list(row.get("p10_risk_flags") or row.get("risk_flags")))
    score = _number(row.get("p10_score")) or 0.0
    return (score, -priority, confidence - risk_count * 0.05)


def _build_family_index(rows: Sequence[Mapping[str, Any]], history: Mapping[str, Any]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_text(row.get("factor_family_id"))].append(row)
    families = []
    for family_id, family_rows in sorted(grouped.items()):
        first = family_rows[0]
        hist_rows = history["family_stats"].get(family_id) or history["field_family_stats"].get(first.get("field_family_signature"), [])
        stats = _metrics_summary(hist_rows)
        kept_count = sum(1 for row in family_rows if row.get("ready_for_p9"))
        risk_flags = sorted(set(flag for row in family_rows for flag in _list(row.get("p10_risk_flags"))))
        families.append(
            {
                "family_id": family_id,
                "field_family": first.get("field_family_signature"),
                "transforms": first.get("transform_signature"),
                "windows": first.get("window_signature"),
                "candidate_count": len(family_rows),
                "kept_count": kept_count,
                "removed_count": len(family_rows) - kept_count,
                "historical_sample_count": stats.get("sample_count", 0),
                "historical_best_sharpe": stats.get("best_sharpe"),
                "historical_mean_sharpe": stats.get("mean_sharpe"),
                "historical_best_fitness": stats.get("best_fitness"),
                "risk_flags": risk_flags,
                "recommendation": _family_recommendation(risk_flags, stats),
            }
        )
    return {"schema_version": "p10_v1", "families": families}


def _audit_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        output.append(
            {
                "candidate_id": row.get("candidate_id", ""),
                "expression": row.get("expression", ""),
                "dedup_status": row.get("dedup_status", ""),
                "reason": ";".join(_list(row.get("p10_reasons"))),
                "nearest_neighbor_candidate_id": row.get("nearest_neighbor_candidate_id", ""),
                "nearest_neighbor_similarity": row.get("nearest_neighbor_similarity", 0.0),
                "factor_family_id": row.get("factor_family_id", ""),
                "risk_flags": _list(row.get("p10_risk_flags")),
            }
        )
    return output


def _state(
    *,
    generated_at: str,
    paths: Mapping[str, str],
    input_candidates: int,
    safe_candidates: int,
    kept_candidates: int,
    removed_duplicates: int,
    removed_near_duplicates: int,
    removed_concentration: int,
    removed_unsafe: int,
    weak_family_keep_cautious: int,
    family_count: int,
) -> dict[str, Any]:
    return {
        "generated_at": generated_at,
        "input_paths": dict(paths),
        "input_candidates": input_candidates,
        "safe_candidates": safe_candidates,
        "kept_candidates": kept_candidates,
        "removed_duplicates": removed_duplicates,
        "removed_near_duplicates": removed_near_duplicates,
        "removed_concentration": removed_concentration,
        "removed_unsafe": removed_unsafe,
        "weak_family_keep_cautious": weak_family_keep_cautious,
        "family_count": family_count,
        "next_phase": "P9_NEXT_BATCH_SELECTOR",
        "assurance": {
            "llm_called": False,
            "api_called": False,
            "worldquant_api_called": False,
            "simulation_submit_poll_called": False,
            "submit_alpha_called": False,
            "db_modified": False,
            "gui_step4_step5_step6_modified": False,
            "alpha_factory_runtime_modified": False,
        },
    }


def _family_recommendation(risk_flags: Sequence[str], stats: Mapping[str, Any]) -> str:
    if not stats.get("sample_count"):
        return "insufficient_evidence"
    if "weak_template_history" in risk_flags or "weak_field_history" in risk_flags:
        return "cautious_explore"
    if "repeated_low_sharpe_family" in risk_flags or "high_turnover_history" in risk_flags:
        return "reduce"
    if "drawdown_risk_history" in risk_flags:
        return "avoid_for_now"
    return "explore"


def _is_weak_history(row: Mapping[str, Any]) -> bool:
    if not row:
        return False
    mean_sharpe = _number(row.get("mean_sharpe"))
    max_sharpe = _number(row.get("max_sharpe"))
    recommendation = _text(row.get("recommendation"))
    if recommendation in {"cool_down", "retire_candidate", "avoid_for_now", "reduce"}:
        return True
    if mean_sharpe is not None and mean_sharpe < 0:
        return True
    return bool(max_sharpe is not None and max_sharpe < 0.2 and _sample_count(row) >= 3)


def _is_cautious(row: Mapping[str, Any]) -> bool:
    cautious_flags = {
        "weak_template_history",
        "weak_field_history",
        "weak_transform_history",
        "repeated_low_sharpe_family",
        "overrepresented_family",
        "low_evidence_family",
        "high_turnover_history",
        "drawdown_risk_history",
        "long_short_imbalance_history",
        "missing_metrics_family",
        "rule_based_fallback_confidence_penalty",
    }
    return bool(cautious_flags.intersection(set(_list(row.get("p10_risk_flags")))))


def _metrics_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    sharpes = [_number(row.get("sharpe") or row.get("mean_sharpe")) for row in rows]
    fitness = [_number(row.get("fitness") or row.get("mean_fitness")) for row in rows]
    turnovers = [_number(row.get("turnover")) for row in rows]
    drawdowns = [_number(row.get("drawdown")) for row in rows]
    long_counts = [_number(row.get("long_count")) for row in rows]
    short_counts = [_number(row.get("short_count")) for row in rows]
    sharpes = [value for value in sharpes if value is not None]
    fitness = [value for value in fitness if value is not None]
    turnovers = [value for value in turnovers if value is not None]
    drawdowns = [value for value in drawdowns if value is not None]
    imbalance = False
    for long_count, short_count in zip(long_counts, short_counts):
        if long_count is None or short_count is None or max(long_count, short_count) <= 0:
            continue
        if abs(long_count - short_count) / max(long_count, short_count) > 0.25:
            imbalance = True
    return {
        "sample_count": len(rows),
        "best_sharpe": max(sharpes) if sharpes else None,
        "mean_sharpe": round(sum(sharpes) / len(sharpes), 6) if sharpes else None,
        "best_fitness": max(fitness) if fitness else None,
        "mean_turnover": round(sum(turnovers) / len(turnovers), 6) if turnovers else None,
        "mean_drawdown": round(sum(drawdowns) / len(drawdowns), 6) if drawdowns else None,
        "long_short_imbalance": imbalance,
    }


def _sample_count(row: Mapping[str, Any]) -> int:
    for key in ("samples", "evidence_count", "simulated_success_count", "total_candidates_observed", "count"):
        value = _number(row.get(key))
        if value is not None:
            return int(value)
    return 0


def _recommendation_source(recommendations: Mapping[str, Any], context: Mapping[str, Any]) -> str:
    metadata = _mapping(recommendations.get("metadata"))
    source = _text(metadata.get("source") or metadata.get("llm_provider"))
    if source:
        return source
    context_metadata = _mapping(context.get("metadata"))
    return _text(context_metadata.get("source")) or "unknown"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FactorDedupError(f"Invalid JSON file: {path}: {exc}") from exc
    return value if isinstance(value, dict) else {}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _load_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], limit: int) -> list[str]:
    if not rows:
        return ["No rows."]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows[:limit]:
        lines.append("| " + " | ".join(_cell(row.get(column)) for column in columns) + " |")
    if len(rows) > limit:
        lines.append(f"Showing {limit} of {len(rows)} rows.")
    return lines


def _cell(value: Any) -> str:
    if isinstance(value, list):
        text = ", ".join(str(item) for item in value)
    elif isinstance(value, dict):
        text = json.dumps(value, sort_keys=True)
    else:
        text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")[:180]


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"none", "null", "nan"} else text


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = _text(value)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _first_csv(value: Any) -> str:
    text = _text(value)
    return text.split(",", 1)[0] if text else "none"


def _sha1(value: Any) -> str:
    return hashlib.sha1(_text(value).encode("utf-8")).hexdigest()


def _fmt(value: Any) -> str:
    number = _number(value)
    return "" if number is None else f"{number:.4f}"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
