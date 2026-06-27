"""Blacklist and diversity filtering for discovery candidates."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from generation_two.alpha_factory.common import CONFIG_DIR, REJECTED_MEMORY_PATH, normalize_expression, parse_simple_yaml, read_jsonl
from generation_two.alpha_factory.discovery.field_sampler import INVALID_FIELDS, KNOWN_WEAK_DIRECTION_FIELDS
from generation_two.alpha_factory.validation.expression_validator import parse_operators, validate_expression


SMOOTHING_FAMILIES = {
    "ts_mean_ts_zscore",
    "rank_ts_mean_ts_zscore",
    "ts_mean_rank_ts_zscore",
    "ts_mean_ts_rank",
    "rank_ts_mean_ts_rank",
}

SHORT_SMOOTHING_WINDOWS = {3, 5, 7}
PROMISING_SIGNAL_WINDOWS = {30, 40, 50}
RECENT_STABILITY_SIGNAL_WINDOWS = {60, 70}
MEDIUM_SIGNAL_WINDOWS = PROMISING_SIGNAL_WINDOWS | RECENT_STABILITY_SIGNAL_WINDOWS
LONG_SIGNAL_WINDOWS = {90, 120}
MANUAL_PROMISING_FIELD = "anl10_cpsnormal_increase_fy1"
TOP_WINDOW_SIZE = 50
TOP_WINDOW_MIN_PROMISING_N = 10
TOP_WINDOW_MIN_STABILITY_N = 10
TOP_WINDOW_MIN_SHORT_M = 10
TOP_WINDOW_MIN_MANUAL_NEAR = 5
TOP_WINDOW_MIN_LONG_N = 5


def load_rejected_expression_set(path: Path = REJECTED_MEMORY_PATH) -> tuple[set[str], int]:
    records, malformed = read_jsonl(path)
    rejected = {
        normalize_expression(str(record.get("expression") or ""))
        for record in records
        if str(record.get("expression") or "").strip()
    }
    rejected.discard("")
    return rejected, malformed


def filter_candidates(
    candidates: list[dict[str, Any]],
    max_candidates: int,
    seed: int | None = None,
    config_dir: Path = CONFIG_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    blacklist = parse_simple_yaml(config_dir / "blacklist.yaml")
    rejected_expressions, malformed_rejected_memory = load_rejected_expression_set()
    exclusion_counts: Counter[str] = Counter()
    dedupe_keys: set[str] = set()
    valid: list[dict[str, Any]] = []

    for candidate in candidates:
        reasons = _candidate_exclusion_reasons(candidate, blacklist, rejected_expressions, config_dir)
        if reasons:
            for reason in reasons:
                exclusion_counts[reason] += 1
            continue
        key = _candidate_key(candidate)
        if key in dedupe_keys:
            exclusion_counts["duplicate_expression_settings"] += 1
            continue
        dedupe_keys.add(key)
        valid.append(candidate)

    ordered = sorted(valid, key=lambda item: _priority_key(item, seed))
    limited = _rebalance_top_window(_apply_family_caps(ordered, max_candidates, exclusion_counts), seed)
    stats = {
        "input_candidates": len(candidates),
        "valid_before_diversity": len(valid),
        "output_candidates": len(limited),
        "blacklist_exclusions": dict(sorted(exclusion_counts.items())),
        "malformed_rejected_memory_lines": malformed_rejected_memory,
        "expression_family_distribution": dict(sorted(Counter(str(item["expression_family"]) for item in limited).items())),
        "template_intent_distribution": dict(sorted(Counter(str(item.get("template_intent") or "") for item in limited).items())),
    }
    return limited, stats


def _candidate_exclusion_reasons(
    candidate: dict[str, Any],
    blacklist: dict[str, Any],
    rejected_expressions: set[str],
    config_dir: Path,
) -> list[str]:
    reasons: list[str] = []
    field = str(candidate.get("field") or "")
    expression = str(candidate.get("expression") or "")
    if field in INVALID_FIELDS:
        reasons.append("invalid_field")
    if field in KNOWN_WEAK_DIRECTION_FIELDS:
        reasons.append("known_weak_direction_field")
    if normalize_expression(expression) in rejected_expressions:
        reasons.append("rejected_memory_exact_expression")
    if _has_boolean_misuse(expression):
        reasons.append("boolean_misuse_pattern")

    configured_operators = set(str(item) for item in blacklist.get("operators", []))
    prefixes = tuple(str(item) for item in blacklist.get("operator_prefixes", []))
    for operator in parse_operators(expression):
        if operator in configured_operators:
            reasons.append(f"blacklisted_operator:{operator}")
        if prefixes and operator.startswith(prefixes):
            reasons.append(f"blacklisted_operator_prefix:{operator}")
    validation = validate_expression(expression, config_dir=config_dir)
    if not validation.is_valid:
        reasons.extend(f"expression_validator:{reason}" for reason in validation.reasons)
    return sorted(set(reasons))


def _has_boolean_misuse(expression: str) -> bool:
    return bool(re.search(r"(&&|\|\||\band\b|\bor\b)", expression or "", flags=re.IGNORECASE))


def _candidate_key(candidate: dict[str, Any]) -> str:
    settings = candidate.get("settings")
    if not isinstance(settings, dict):
        settings = {}
    ordered_settings = tuple((key, settings[key]) for key in sorted(settings))
    return f"{normalize_expression(str(candidate.get('expression') or ''))}|{ordered_settings}"


def _priority_key(candidate: dict[str, Any], seed: int | None) -> tuple[int, int, int, int, int, int, int, str]:
    family = str(candidate.get("expression_family") or "")
    settings = candidate.get("settings")
    if not isinstance(settings, dict):
        settings = {}
    params = candidate.get("parameters")
    if not isinstance(params, dict):
        params = {}
    decay = int(settings.get("decay") or 0)
    truncation = float(settings.get("truncation") or 1.0)
    n_value = _safe_int(params.get("N"))
    m_value = _safe_int(params.get("M"))
    d_value = _safe_int(params.get("D"))
    intent = str(candidate.get("template_intent") or "")
    smoothing_rank = 0 if family in SMOOTHING_FAMILIES else 1
    decay_rank = -decay
    truncation_rank = int(round(truncation * 1000))
    n_rank = _signal_window_rank(n_value)
    m_rank = _smoothing_window_rank(m_value, family)
    d_rank = d_value
    intent_rank = 0 if intent == "turnover_reduction" else 1
    tie_basis = f"{seed}:{candidate.get('expression')}:{settings}"
    return (n_rank, m_rank, intent_rank, smoothing_rank, d_rank, decay_rank, truncation_rank, tie_basis)


def _apply_family_caps(
    ordered: list[dict[str, Any]],
    max_candidates: int,
    exclusion_counts: Counter[str],
) -> list[dict[str, Any]]:
    if max_candidates <= 0:
        return []
    families = sorted(set(str(item.get("expression_family") or "") for item in ordered))
    family_cap = max(1, math.ceil(max_candidates / max(len(families), 1)) + 4)
    family_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in ordered:
        family = str(candidate.get("expression_family") or "")
        family_groups[family].append(candidate)

    family_order = sorted(family_groups, key=lambda family: _priority_key(family_groups[family][0], None))
    capped_by_family = {family: _parameter_setting_round_robin(family_groups[family], family_cap) for family in family_order}
    selected: list[dict[str, Any]] = []
    for index in range(family_cap):
        for family in family_order:
            family_candidates = capped_by_family[family]
            if index < len(family_candidates):
                selected.append(family_candidates[index])
                if len(selected) >= max_candidates:
                    break
        if len(selected) >= max_candidates:
            break

    overflow: list[dict[str, Any]] = []
    selected_keys = {_candidate_key(candidate) for candidate in selected}
    for candidate in ordered:
        if _candidate_key(candidate) not in selected_keys:
            overflow.append(candidate)
    for candidate in overflow:
        if len(selected) >= max_candidates:
            break
        selected.append(candidate)

    excluded_by_diversity = max(0, len(ordered) - len(selected))
    if excluded_by_diversity:
        exclusion_counts["diversity_limit_over_max"] += excluded_by_diversity
    return selected


def _rebalance_top_window(candidates: list[dict[str, Any]], seed: int | None) -> list[dict[str, Any]]:
    if len(candidates) <= 1:
        return candidates

    window_size = min(TOP_WINDOW_SIZE, len(candidates))
    ordered = sorted(candidates, key=lambda item: _top_window_priority_key(item, seed))
    selected: list[dict[str, Any]] = []
    selected_keys: set[str] = set()

    def selected_count(predicate: Any) -> int:
        return sum(1 for item in selected if predicate(item))

    def add_candidate(candidate: dict[str, Any]) -> bool:
        key = _candidate_key(candidate)
        if key in selected_keys:
            return False
        selected.append(candidate)
        selected_keys.add(key)
        return True

    def add_until(predicate: Any, minimum: int) -> None:
        while len(selected) < window_size and selected_count(predicate) < minimum:
            for candidate in ordered:
                if _candidate_key(candidate) in selected_keys:
                    continue
                if predicate(candidate):
                    add_candidate(candidate)
                    break
            else:
                break

    add_until(_is_near_manual_promising_structure, TOP_WINDOW_MIN_MANUAL_NEAR)
    add_until(_has_promising_signal_window, TOP_WINDOW_MIN_PROMISING_N)
    add_until(_has_recent_stability_signal_window, TOP_WINDOW_MIN_STABILITY_N)
    add_until(_has_short_smoothing_window, TOP_WINDOW_MIN_SHORT_M)
    add_until(_has_long_signal_window, TOP_WINDOW_MIN_LONG_N)

    lanes = [
        lambda item: _param_value(item, "N") == 50,
        lambda item: _param_value(item, "N") == 60,
        lambda item: _param_value(item, "N") == 40,
        lambda item: _param_value(item, "N") == 70,
        lambda item: _param_value(item, "N") == 30,
        _has_short_smoothing_window,
        _has_long_signal_window,
        lambda item: True,
    ]
    lane_index = 0
    while len(selected) < window_size:
        predicate = lanes[lane_index % len(lanes)]
        lane_index += 1
        for candidate in ordered:
            if _candidate_key(candidate) in selected_keys:
                continue
            if predicate(candidate):
                add_candidate(candidate)
                break
        else:
            if all(_candidate_key(candidate) in selected_keys for candidate in ordered):
                break

    top_keys = {_candidate_key(candidate) for candidate in selected}
    remainder = [candidate for candidate in candidates if _candidate_key(candidate) not in top_keys]
    return selected + remainder


def _parameter_setting_round_robin(candidates: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    groups: dict[tuple[tuple[int, int, int, int, str], tuple[int, int]], list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        settings = candidate.get("settings")
        if not isinstance(settings, dict):
            settings = {}
        decay = int(settings.get("decay") or 0)
        truncation = int(round(float(settings.get("truncation") or 1.0) * 1000))
        groups[(_parameter_lane(candidate), (-decay, truncation))].append(candidate)

    for key in groups:
        groups[key] = sorted(groups[key], key=lambda item: _priority_key(item, None))

    selected: list[dict[str, Any]] = []
    group_order = _balanced_group_order(groups)
    while len(selected) < limit:
        made_progress = False
        for key in group_order:
            if groups[key]:
                selected.append(groups[key].pop(0))
                made_progress = True
                if len(selected) >= limit:
                    break
        if not made_progress:
            break
    return selected


def _balanced_group_order(
    groups: dict[tuple[tuple[int, int, int, int, str], tuple[int, int]], list[dict[str, Any]]],
) -> list[tuple[tuple[int, int, int, int, str], tuple[int, int]]]:
    lanes = sorted({key[0] for key in groups})
    settings = sorted({key[1] for key in groups})
    if not lanes or not settings:
        return sorted(groups)

    ordered: list[tuple[tuple[int, int, int, int, str], tuple[int, int]]] = []
    seen: set[tuple[tuple[int, int, int, int, str], tuple[int, int]]] = set()
    for round_index in range(len(settings)):
        for lane_index, lane in enumerate(lanes):
            setting = settings[(round_index + lane_index) % len(settings)]
            key = (lane, setting)
            if key in groups and key not in seen:
                ordered.append(key)
                seen.add(key)
    for key in sorted(groups):
        if key not in seen:
            ordered.append(key)
    return ordered


def _parameter_lane(candidate: dict[str, Any]) -> tuple[int, int, int, int, str]:
    params = candidate.get("parameters")
    if not isinstance(params, dict):
        params = {}
    family = str(candidate.get("expression_family") or "")
    n_value = _safe_int(params.get("N"))
    m_value = _safe_int(params.get("M"))
    d_value = _safe_int(params.get("D"))
    return (
        _signal_window_rank(n_value),
        _smoothing_window_rank(m_value, family),
        d_value,
        n_value,
        str(candidate.get("parameter_signature") or ""),
    )


def _signal_window_rank(value: int) -> int:
    ranks = {
        50: 0,
        60: 1,
        40: 2,
        70: 3,
        30: 4,
        90: 5,
        120: 6,
        20: 7,
        10: 8,
    }
    return ranks.get(value, 9)


def _smoothing_window_rank(value: int, family: str) -> int:
    if "ts_mean" not in family and "ts_min" not in family and "ts_max" not in family:
        return 0
    if value in SHORT_SMOOTHING_WINDOWS:
        return 0
    if value == 10:
        return 1
    if value == 15:
        return 2
    if value == 20:
        return 3
    if value > 0:
        return 4
    return 5


def _top_window_priority_key(candidate: dict[str, Any], seed: int | None) -> tuple[int, int, int, int, int, int, int, int, str]:
    settings = candidate.get("settings")
    if not isinstance(settings, dict):
        settings = {}
    n_value = _param_value(candidate, "N")
    m_value = _param_value(candidate, "M")
    decay = int(settings.get("decay") or 0)
    truncation = int(round(float(settings.get("truncation") or 1.0) * 1000))
    n_120_m_20_penalty = 1 if n_value == 120 and m_value == 20 else 0
    return (
        0 if _is_near_manual_promising_structure(candidate) else 1,
        _signal_window_rank(n_value),
        _smoothing_window_rank(m_value, str(candidate.get("expression_family") or "")),
        0 if str(candidate.get("template_intent") or "") == "turnover_reduction" else 1,
        n_120_m_20_penalty,
        _safe_int((candidate.get("parameters") or {}).get("D")),
        -decay,
        truncation,
        f"{seed}:{candidate.get('expression')}:{settings}",
    )


def _param_value(candidate: dict[str, Any], name: str) -> int:
    params = candidate.get("parameters")
    if not isinstance(params, dict):
        return 0
    return _safe_int(params.get(name))


def _has_promising_signal_window(candidate: dict[str, Any]) -> bool:
    return _param_value(candidate, "N") in PROMISING_SIGNAL_WINDOWS


def _has_recent_stability_signal_window(candidate: dict[str, Any]) -> bool:
    return _param_value(candidate, "N") in RECENT_STABILITY_SIGNAL_WINDOWS


def _has_long_signal_window(candidate: dict[str, Any]) -> bool:
    return _param_value(candidate, "N") in LONG_SIGNAL_WINDOWS


def _has_short_smoothing_window(candidate: dict[str, Any]) -> bool:
    return _param_value(candidate, "M") in SHORT_SMOOTHING_WINDOWS


def _is_near_manual_promising_structure(candidate: dict[str, Any]) -> bool:
    expression = normalize_expression(str(candidate.get("expression") or ""))
    return (
        str(candidate.get("field") or "") == MANUAL_PROMISING_FIELD
        and _param_value(candidate, "N") in {40, 50, 60}
        and "ts_zscore" in expression
        and "rank(" in expression
    )


def _safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0
