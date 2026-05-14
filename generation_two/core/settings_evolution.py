"""Planning-only settings evolution utilities for Regular Alpha records."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


NEUTRALIZATION_CANDIDATES = ("MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY", "STATISTICAL", "FAST_FACTORS")
DECAY_CANDIDATES = (0, 2, 4, 5, 8, 10)
TRUNCATION_CANDIDATES = (0.01, 0.03, 0.05, 0.08, 0.10)
PASTEURIZATION_CANDIDATES = ("On", "Off")

SEVERE_LABELS = {"malformed_expression", "unknown_operator", "submit_failed"}
CORRELATION_LABELS = {"high_self_correlation", "high_production_correlation"}
PLANNABLE_ACTIONS = {"mutate_light", "mutate_heavy", "elite_seed_candidate"}
OBSERVE_QUALITY_MIN = 0.55


def load_jsonl_records(path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = Path(path)
    stats = {"missing_file": False, "empty_file": False, "malformed_lines": 0, "records_read": 0}
    if not path.exists():
        stats["missing_file"] = True
        return [], stats
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        stats["empty_file"] = True
        return [], stats
    records: List[Dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            stats["malformed_lines"] += 1
            continue
        if not isinstance(record, dict):
            stats["malformed_lines"] += 1
            continue
        records.append(record)
    stats["records_read"] = len(records)
    return records, stats


def feedback_index(records: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], Set[str]]:
    index: Dict[Tuple[str, str], Set[str]] = {}
    for record in records:
        label = record.get("failure_label")
        if not label:
            continue
        for key in record_keys(record):
            index.setdefault(key, set()).add(str(label))
    return index


def elite_index(records: Sequence[Dict[str, Any]]) -> Set[Tuple[str, str]]:
    result: Set[Tuple[str, str]] = set()
    for record in records:
        result.update(record_keys(record))
    return result


def plan_settings_variants(
    quality_records: Sequence[Dict[str, Any]],
    *,
    feedback_records: Optional[Sequence[Dict[str, Any]]] = None,
    db_rows: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
    elite_records: Optional[Sequence[Dict[str, Any]]] = None,
    max_variants_per_alpha: int = 4,
    seed: Optional[int] = None,
    limit: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    feedback_records = feedback_records or []
    db_rows = db_rows or {}
    elite_members = elite_index(elite_records or [])
    feedback_by_key = feedback_index(feedback_records)
    created_at = created_at_for_seed(seed)
    rng = random.Random(seed)

    stats = {
        "quality_records_read": len(quality_records),
        "feedback_records_read": len(feedback_records),
        "settings_plans_written": 0,
        "skipped_reject": 0,
        "skipped_severe_feedback": 0,
        "skipped_missing_expression": 0,
        "skipped_low_quality_observe": 0,
        "priority_distribution": {},
    }
    if max_variants_per_alpha <= 0:
        return [], stats

    normalized = [normalize_quality_record(record, db_rows=db_rows, feedback_by_key=feedback_by_key) for record in quality_records]
    normalized.sort(key=_candidate_sort_key)
    if limit is not None and limit > 0:
        normalized = normalized[: int(limit)]

    plans: List[Dict[str, Any]] = []
    seen = set()
    for record in normalized:
        decision = is_plannable(record)
        if decision != "ok":
            stats[decision] += 1
            continue
        variants = settings_variants_for_record(record, max_variants=max_variants_per_alpha, rng=rng)
        for variant in variants:
            plan = make_plan_record(
                record,
                variant,
                created_at=created_at,
                elite_member=any(key in elite_members for key in record_keys(record)),
            )
            dedup_key = (
                plan["source_row_id"],
                plan["alpha_id"],
                json.dumps(plan["proposed_settings"], sort_keys=True),
            )
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            plans.append(plan)

    plans.sort(key=lambda item: item["plan_id"])
    stats["settings_plans_written"] = len(plans)
    stats["priority_distribution"] = _count_by(plans, "priority")
    return plans, stats


def normalize_quality_record(
    record: Dict[str, Any],
    *,
    db_rows: Dict[Tuple[str, str], Dict[str, Any]],
    feedback_by_key: Dict[Tuple[str, str], Set[str]],
) -> Dict[str, Any]:
    merged = dict(record)
    for key in record_keys(record):
        if key in db_rows:
            merged = {**db_rows[key], **merged}
            break
    labels = set(merged.get("feedback_labels") or [])
    for key in record_keys(merged):
        labels.update(feedback_by_key.get(key, set()))
    expression = str(merged.get("expression") or merged.get("template") or "").strip()
    merged["expression"] = expression
    merged["feedback_labels"] = sorted(labels)
    merged["quality_score"] = _to_float(merged.get("quality_score")) or 0.0
    merged["risk_score"] = _to_float(merged.get("risk_score")) or 0.0
    merged["action"] = str(merged.get("action") or "").strip()
    merged["current_settings"] = current_settings_from_record(merged)
    return merged


def is_plannable(record: Dict[str, Any]) -> str:
    labels = set(record.get("feedback_labels") or [])
    action = str(record.get("action") or "")
    if action == "reject":
        return "skipped_reject"
    if "malformed_expression" in labels or "unknown_operator" in labels or ("submit_failed" in labels and not record.get("alpha_id")):
        return "skipped_severe_feedback"
    if not record.get("expression"):
        return "skipped_missing_expression"
    if action in PLANNABLE_ACTIONS:
        return "ok"
    if action == "observe" and (_to_float(record.get("quality_score")) or 0.0) >= OBSERVE_QUALITY_MIN:
        return "ok"
    return "skipped_low_quality_observe"


def settings_variants_for_record(
    record: Dict[str, Any],
    *,
    max_variants: int,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    labels = set(record.get("feedback_labels") or [])
    current = record.get("current_settings") or {}
    action = str(record.get("action") or "")
    conservative = action == "elite_seed_candidate"
    low_priority = "runtime_timeout" in labels
    cap = min(max_variants, 2 if conservative else max_variants, 1 if low_priority else max_variants)

    neutralizations = _neutralization_preferences(labels, current)
    decays = _decay_preferences(labels, current, conservative=conservative)
    truncations = _truncation_preferences(labels, current, conservative=conservative)
    pasteurizations = _pasteurization_preferences(current, conservative=conservative)

    variants: List[Dict[str, Any]] = []
    for neutralization in neutralizations:
        for decay in decays:
            for truncation in truncations:
                for pasteurization in pasteurizations:
                    proposed = {
                        "neutralization": neutralization,
                        "decay": decay,
                        "truncation": truncation,
                        "pasteurization": pasteurization,
                    }
                    if proposed == current:
                        continue
                    variants.append(
                        {
                            "proposed_settings": proposed,
                            "reason": reason_for_settings(labels, proposed, current, action),
                            "priority": priority_for_record(record, labels),
                            "expected_effect": expected_effect(labels, proposed),
                        }
                    )
    variants.sort(key=lambda item: _variant_sort_key(record, item))
    if rng is not None and len(variants) > cap:
        top = variants[: max(cap * 2, cap)]
        rng.shuffle(top)
        variants = sorted(top[:cap], key=lambda item: _variant_sort_key(record, item))
    return variants[:cap]


def make_plan_record(
    record: Dict[str, Any],
    variant: Dict[str, Any],
    *,
    created_at: str,
    elite_member: bool,
) -> Dict[str, Any]:
    proposed = variant["proposed_settings"]
    raw_id = "|".join(
        [
            str(record.get("source_row_id") or ""),
            str(record.get("alpha_id") or ""),
            json.dumps(proposed, sort_keys=True),
        ]
    )
    priority = variant["priority"]
    if elite_member and priority == "medium":
        priority = "high"
    return {
        "plan_id": "settings_plan_" + hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:12],
        "source_row_id": record.get("source_row_id", record.get("id")),
        "alpha_id": _to_str(record.get("alpha_id")),
        "expression": record.get("expression") or record.get("template"),
        "template": _to_str(record.get("template")),
        "current_settings": record.get("current_settings") or {},
        "proposed_settings": proposed,
        "reason": variant["reason"],
        "feedback_labels": list(record.get("feedback_labels") or []),
        "quality_score": _to_float(record.get("quality_score")),
        "risk_score": _to_float(record.get("risk_score")),
        "action_source": record.get("action"),
        "priority": priority,
        "expected_effect": variant["expected_effect"],
        "safety_status": "planned_only",
        "created_at": created_at,
    }


def current_settings_from_record(record: Dict[str, Any]) -> Dict[str, Any]:
    raw = record.get("current_settings")
    if isinstance(raw, dict):
        return _normalize_settings(raw)
    settings = {}
    for key in ("neutralization", "decay", "truncation", "pasteurization"):
        if record.get(key) not in (None, ""):
            settings[key] = record.get(key)
    raw_data = _safe_json_loads(record.get("raw_data"))
    if isinstance(raw_data.get("settings"), dict):
        settings.update(raw_data["settings"])
    for key in ("neutralization", "decay", "truncation", "pasteurization"):
        if raw_data.get(key) not in (None, "") and key not in settings:
            settings[key] = raw_data.get(key)
    return _normalize_settings(settings)


def record_keys(record: Dict[str, Any]) -> List[Tuple[str, str]]:
    keys: List[Tuple[str, str]] = []
    row_id = record.get("source_row_id", record.get("id"))
    alpha_id = record.get("alpha_id")
    if row_id not in (None, ""):
        keys.append(("row", str(row_id)))
    if alpha_id not in (None, ""):
        keys.append(("alpha", str(alpha_id)))
    return keys


def created_at_for_seed(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _neutralization_preferences(labels: Set[str], current: Dict[str, Any]) -> List[str]:
    current_neut = str(current.get("neutralization") or "").upper()
    if labels & CORRELATION_LABELS:
        prefs = ["SECTOR", "INDUSTRY", "SUBINDUSTRY", "STATISTICAL", "FAST_FACTORS"]
    elif "weight_concentration" in labels or "low_subuniverse" in labels:
        prefs = ["INDUSTRY", "SUBINDUSTRY", "SECTOR", "STATISTICAL"]
    elif "low_turnover" in labels:
        prefs = ["MARKET", "SECTOR", "INDUSTRY"]
    elif "low_fitness" in labels:
        prefs = ["SECTOR", "INDUSTRY", "MARKET", "STATISTICAL"]
    else:
        prefs = ["MARKET", "SECTOR", "INDUSTRY"]
    return _ordered_unique([item for item in prefs if item != current_neut and item in NEUTRALIZATION_CANDIDATES])


def _decay_preferences(labels: Set[str], current: Dict[str, Any], *, conservative: bool) -> List[int]:
    current_decay = _to_int(current.get("decay"))
    if "high_turnover" in labels or "low_fitness" in labels:
        prefs = [5, 8, 10, 4]
    elif "low_turnover" in labels:
        prefs = [0, 2, 4]
    elif labels & CORRELATION_LABELS:
        prefs = [2, 4, 5, 8]
    else:
        prefs = [2, 4, 5]
    if conservative:
        prefs = [value for value in prefs if value in {2, 4, 5}]
    return _ordered_unique([value for value in prefs if value != current_decay and value in DECAY_CANDIDATES])


def _truncation_preferences(labels: Set[str], current: Dict[str, Any], *, conservative: bool) -> List[float]:
    current_truncation = _to_float(current.get("truncation"))
    if "weight_concentration" in labels:
        prefs = [0.01, 0.03, 0.05]
    elif labels & CORRELATION_LABELS:
        prefs = [0.03, 0.05, 0.08]
    elif "low_fitness" in labels:
        prefs = [0.03, 0.05]
    else:
        prefs = [0.03, 0.05, 0.08]
    if conservative:
        prefs = [value for value in prefs if value in {0.03, 0.05}]
    return _ordered_unique([value for value in prefs if value != current_truncation and value in TRUNCATION_CANDIDATES])


def _pasteurization_preferences(current: Dict[str, Any], *, conservative: bool) -> List[str]:
    current_value = str(current.get("pasteurization") or "").capitalize()
    prefs = ["On"] if conservative else ["On", "Off"]
    return _ordered_unique([value for value in prefs if value != current_value and value in PASTEURIZATION_CANDIDATES]) or prefs[:1]


def reason_for_settings(labels: Set[str], proposed: Dict[str, Any], current: Dict[str, Any], action: str) -> str:
    bits = ["planning-only settings variant", f"action_source={action}"]
    if "high_turnover" in labels:
        bits.append("high_turnover: prefer higher decay")
    if "low_turnover" in labels:
        bits.append("low_turnover: test lower decay and less static settings")
    if "low_fitness" in labels:
        bits.append("low_fitness: test decay/neutralization changes")
    if "weight_concentration" in labels:
        bits.append("weight_concentration: lower truncation or stronger neutralization")
    if labels & CORRELATION_LABELS:
        bits.append("correlation feedback: prioritize neutralization change")
    if "low_subuniverse" in labels:
        bits.append("low_subuniverse: test robust neutralization")
    if "runtime_timeout" in labels:
        bits.append("runtime_timeout: low priority and limited variants")
    return "; ".join(bits)


def expected_effect(labels: Set[str], proposed: Dict[str, Any]) -> str:
    if "high_turnover" in labels:
        return "Smoother turnover profile through higher decay while preserving expression."
    if "low_turnover" in labels:
        return "Less static exposure through lower decay or gentler neutralization."
    if "weight_concentration" in labels:
        return "Reduced position concentration via tighter truncation and neutralization."
    if labels & CORRELATION_LABELS:
        return "Lower self/production correlation through settings rather than formula changes."
    if "low_fitness" in labels:
        return "Improve fitness by smoothing and testing alternate neutralization."
    return "Settings robustness test without changing the expression."


def priority_for_record(record: Dict[str, Any], labels: Set[str]) -> str:
    if "runtime_timeout" in labels:
        return "low"
    action = str(record.get("action") or "")
    quality = _to_float(record.get("quality_score")) or 0.0
    risk = _to_float(record.get("risk_score")) or 0.0
    if action == "elite_seed_candidate" or quality >= 0.75:
        return "high"
    if action in {"mutate_heavy", "mutate_light"} and risk <= 0.75:
        return "medium"
    return "low"


def _variant_sort_key(record: Dict[str, Any], item: Dict[str, Any]) -> Tuple[Any, ...]:
    proposed = item["proposed_settings"]
    labels = set(record.get("feedback_labels") or [])
    score = 0
    if "high_turnover" in labels:
        score += proposed["decay"]
    if "low_turnover" in labels:
        score -= proposed["decay"]
    if "weight_concentration" in labels:
        score -= int(proposed["truncation"] * 100)
    if labels & CORRELATION_LABELS:
        score += {"MARKET": 0, "SECTOR": 1, "INDUSTRY": 2, "SUBINDUSTRY": 3, "STATISTICAL": 2, "FAST_FACTORS": 2}.get(
            proposed["neutralization"], 0
        )
    return (-score, proposed["neutralization"], proposed["decay"], proposed["truncation"], proposed["pasteurization"])


def _candidate_sort_key(record: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        str(record.get("action") or ""),
        -(_to_float(record.get("quality_score")) or 0.0),
        _to_float(record.get("risk_score")) or 0.0,
        str(record.get("alpha_id") or ""),
        str(record.get("source_row_id") or ""),
    )


def _normalize_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    result = {}
    if settings.get("neutralization") not in (None, ""):
        result["neutralization"] = str(settings["neutralization"]).upper()
    if settings.get("decay") not in (None, ""):
        result["decay"] = _to_int(settings["decay"])
    if settings.get("truncation") not in (None, ""):
        result["truncation"] = _to_float(settings["truncation"])
    if settings.get("pasteurization") not in (None, ""):
        result["pasteurization"] = str(settings["pasteurization"]).capitalize()
    return result


def _safe_json_loads(value: Any) -> Dict[str, Any]:
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _ordered_unique(values: Iterable[Any]) -> List[Any]:
    result = []
    seen = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _count_by(records: Sequence[Dict[str, Any]], key: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for record in records:
        value = str(record.get(key) or "")
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _to_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> Optional[int]:
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _to_str(value: Any) -> Optional[str]:
    if value in (None, ""):
        return None
    return str(value)
