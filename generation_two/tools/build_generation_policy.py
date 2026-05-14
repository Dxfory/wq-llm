"""Build a conservative memory-aware generation policy sidecar."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
POLICY_VERSION = "memory_aware_generation_policy_v1"

DEFAULTS = {
    "research_report": ROOT / "generation_two" / "reports" / "research_state_report.json",
    "pattern": ROOT / "generation_two" / "memory" / "pattern_diagnosis_latest.json",
    "elite_pool": ROOT / "generation_two" / "memory" / "elite_seed_pool.jsonl",
    "family_memory": ROOT / "generation_two" / "memory" / "family_memory.jsonl",
    "feedback": ROOT / "generation_two" / "memory" / "failure_feedback.jsonl",
    "quality": ROOT / "generation_two" / "memory" / "ra_quality_scores.jsonl",
    "settings_plan": ROOT / "generation_two" / "memory" / "settings_evolution_plan.jsonl",
    "combo_candidates": ROOT / "generation_two" / "memory" / "combo_candidates.jsonl",
    "out": ROOT / "generation_two" / "memory" / "generation_policy.json",
}

JSON_INPUTS = {"research_report", "pattern"}
JSONL_INPUTS = {
    "elite_pool",
    "family_memory",
    "feedback",
    "quality",
    "settings_plan",
    "combo_candidates",
}

DEFAULT_INCREASE_OPERATORS = ["ts_zscore", "ts_rank", "ts_delta", "ts_mean", "rank", "zscore"]
HEAVY_OPERATORS = {"ts_corr", "ts_covariance", "ts_regression"}
FORBIDDEN_AUTO_INCREASE = HEAVY_OPERATORS | {"trade_when"}
SEVERE_FAILURE_LABELS = {"malformed_expression", "unknown_operator", "submit_failed", "runtime_timeout"}


def safe_read_json(path: str | Path) -> Tuple[Optional[Any], Dict[str, Any]]:
    path = Path(path)
    status = _base_status(path)
    if not path.exists():
        status["status"] = "missing"
        return None, status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return None, status
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        status["status"] = "malformed"
        status["error"] = str(exc)
        return None, status
    status["status"] = "ok"
    status["record_count"] = 1
    return payload, status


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
    skipped = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            skipped += 1
            continue
        if not isinstance(item, dict):
            malformed += 1
            skipped += 1
            continue
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = skipped
    return records, status


def build_generation_policy(*, paths: Dict[str, str | Path], seed: Optional[int] = None) -> Dict[str, Any]:
    payloads: Dict[str, Any] = {}
    records: Dict[str, List[Dict[str, Any]]] = {}
    input_status: Dict[str, Dict[str, Any]] = {}
    for name in sorted(JSON_INPUTS):
        payload, status = safe_read_json(paths[name])
        payloads[name] = payload
        input_status[name] = status
    for name in sorted(JSONL_INPUTS):
        parsed, status = safe_read_jsonl(paths[name])
        records[name] = parsed
        input_status[name] = status

    report = payloads.get("research_report") if isinstance(payloads.get("research_report"), dict) else {}
    metrics = _derive_metrics(report, records)
    recommendations = _derive_recommendations(report, records, metrics)
    source_report_status = _source_report_status(input_status["research_report"])
    input_warnings = _input_warnings(input_status)

    delay = bool(recommendations["delay_generation_integration"]) or source_report_status.get("status") != "ok"
    blocking_issues = _dedupe_sorted([*recommendations["blocking_issues"], *source_report_status.get("blocking_issues", [])])
    risk_warnings = _dedupe_sorted([*input_warnings, *recommendations["risk_warnings"]])
    reasons = _dedupe_sorted([*recommendations["reasons"], *source_report_status.get("reasons", [])])
    policy_status = _policy_status(source_report_status, delay, blocking_issues, metrics)

    if policy_status == "blocked":
        mutation_share = min(recommendations["mutation_share_recommendation"], 0.03)
        ab_hybrid_share = min(recommendations["ab_hybrid_share_recommendation"], 0.02)
        settings_share = min(recommendations["settings_variant_share_recommendation"], 0.02)
    else:
        mutation_share = recommendations["mutation_share_recommendation"]
        ab_hybrid_share = recommendations["ab_hybrid_share_recommendation"]
        settings_share = recommendations["settings_variant_share_recommendation"]

    return {
        "generated_at": generated_at(seed),
        "policy_version": POLICY_VERSION,
        "source_report_status": source_report_status,
        "policy_status": policy_status,
        "delay_generation_integration": delay,
        "increase_operators": recommendations["increase_operators"],
        "reduce_operators": recommendations["reduce_operators"],
        "increase_field_families": recommendations["increase_field_families"],
        "reduce_field_families": recommendations["reduce_field_families"],
        "preferred_seed_families": recommendations["preferred_seed_families"],
        "blocked_seed_families": recommendations["blocked_seed_families"],
        "max_heavy_operator_share": recommendations["max_heavy_operator_share"],
        "mutation_share_recommendation": round(mutation_share, 3),
        "ab_hybrid_share_recommendation": round(ab_hybrid_share, 3),
        "settings_variant_share_recommendation": round(settings_share, 3),
        "safe_random_share_minimum": max(0.05, recommendations["safe_random_share_minimum"]),
        "quality_gate_recommendation": recommendations["quality_gate_recommendation"],
        "risk_warnings": risk_warnings,
        "blocking_issues": blocking_issues,
        "reasons": reasons,
        "next_actions": _next_actions(policy_status, delay, recommendations["next_actions"]),
    }


def _derive_metrics(report: Dict[str, Any], records: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    feedback_summary = _safe_dict(report.get("failure_feedback_summary"))
    quality_summary = _safe_dict(report.get("ra_quality_summary"))
    elite_summary = _safe_dict(report.get("elite_seed_summary"))
    combo_summary = _safe_dict(report.get("combo_candidate_summary"))
    settings_summary = _safe_dict(report.get("settings_evolution_summary"))
    hybrid_summary = _safe_dict(report.get("ab_hybrid_summary"))
    key_metrics = _safe_dict(report.get("key_summary_metrics"))

    feedback_count = _number(feedback_summary.get("feedback_count"))
    if feedback_count is None:
        feedback_count = float(len(records.get("feedback", [])))
    severe_count = _number(feedback_summary.get("severe_labels_count"))
    if severe_count is None:
        severe_count = float(sum(1 for record in records.get("feedback", []) if record.get("failure_label") in SEVERE_FAILURE_LABELS))

    total_scored = _number(quality_summary.get("total_scored"))
    if total_scored is None:
        total_scored = float(len(records.get("quality", [])))
    reject_count = _number(quality_summary.get("reject_count"))
    if reject_count is None:
        reject_count = float(sum(1 for record in records.get("quality", []) if record.get("action") == "reject"))

    elite_count = _number(elite_summary.get("seed_count"))
    if elite_count is None:
        elite_count = _number(key_metrics.get("elite_seed_count"))
    if elite_count is None:
        elite_count = float(len(records.get("elite_pool", [])))

    settings_count = _number(settings_summary.get("settings_plan_count"))
    if settings_count is None:
        settings_count = float(len(records.get("settings_plan", [])))

    combo_count = _number(combo_summary.get("combo_candidate_count"))
    if combo_count is None:
        combo_count = float(len(records.get("combo_candidates", [])))

    return {
        "feedback_count": feedback_count or 0.0,
        "severe_count": severe_count or 0.0,
        "severe_ratio": (severe_count or 0.0) / feedback_count if feedback_count else 0.0,
        "total_scored": total_scored or 0.0,
        "reject_count": reject_count or 0.0,
        "reject_ratio": (reject_count or 0.0) / total_scored if total_scored else 0.0,
        "elite_count": elite_count or 0.0,
        "settings_count": settings_count or 0.0,
        "combo_count": combo_count or 0.0,
        "unknown_family_count": _unknown_family_count(report, records),
        "hybrid_count": _number(hybrid_summary.get("hybrid_candidate_count")) or 0.0,
        "resolved_hybrid_count": _number(hybrid_summary.get("resolved_expression_not_null_count")) or 0.0,
        "report_delay": bool(_safe_dict(report.get("generation_policy_hints")).get("delay_generation_integration")),
        "report_blocking_count": len(_safe_list(report.get("blocking_issues"))),
    }


def _derive_recommendations(
    report: Dict[str, Any],
    records: Dict[str, List[Dict[str, Any]]],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    reasons: List[str] = []
    risk_warnings: List[str] = _string_list(report.get("risk_warnings"))
    blocking_issues: List[str] = _string_list(report.get("blocking_issues"))
    next_actions: List[str] = _string_list(report.get("next_actions"))
    hints = _safe_dict(report.get("generation_policy_hints"))

    delay = bool(hints.get("delay_generation_integration")) or bool(blocking_issues)
    mutation_share = _bounded_float(hints.get("suggested_mutation_share"), default=0.08, low=0.0, high=0.1)
    ab_hybrid_share = _bounded_float(hints.get("suggested_ab_hybrid_share"), default=0.04, low=0.0, high=0.05)
    settings_share = 0.02
    heavy_cap = _bounded_float(hints.get("suggested_heavy_operator_cap"), default=0.05, low=0.0, high=0.1)

    if metrics["severe_ratio"] >= 0.08:
        mutation_share = min(mutation_share, 0.03)
        ab_hybrid_share = min(ab_hybrid_share, 0.02)
        settings_share = min(settings_share, 0.02)
        heavy_cap = min(heavy_cap, 0.05)
        reasons.append("severe failure labels are frequent; reduce mutation and hybrid shares")
        risk_warnings.append("Severe failure labels are frequent; fix safety issues before scaling")
    if metrics["reject_ratio"] >= 0.20:
        delay = True
        mutation_share = min(mutation_share, 0.03)
        reasons.append("reject ratio is high; delay generation integration")
        blocking_issues.append("reject ratio is high; delay generation integration")
    if metrics["elite_count"] < 20:
        mutation_share = min(mutation_share, 0.10)
        reasons.append("elite seeds are fewer than 20; keep mutation share conservative")
    if metrics["hybrid_count"] and metrics["resolved_hybrid_count"] == 0:
        ab_hybrid_share = min(ab_hybrid_share, 0.05)
        reasons.append("A-B hybrids are planned-only with null resolved expressions")
        risk_warnings.append("Do not submit A-B hybrid plans directly")
    if metrics["settings_count"]:
        settings_share = min(settings_share, 0.03)
        reasons.append("settings plans exist; recommend a small settings variant experiment only")
        risk_warnings.append("Do not run all settings variants at once")
    if metrics["unknown_family_count"] > 0:
        reasons.append("unknown field family appears in seed or combo memory")
        risk_warnings.append("Reduce unknown field family until classifier coverage improves")

    if delay:
        reasons.append("research state report indicates generation integration should remain delayed")

    increase_operators = _increase_operators(report)
    reduce_operators = _reduce_operators(report)
    increase_families = _increase_field_families(report, records)
    reduce_families = _reduce_field_families(report)
    preferred_seed_families = _preferred_seed_families(report, records)
    blocked_seed_families = _blocked_seed_families(report, reduce_families)

    if "unknown" in reduce_families and "unknown" not in blocked_seed_families:
        blocked_seed_families.append("unknown")

    return {
        "delay_generation_integration": delay,
        "increase_operators": increase_operators,
        "reduce_operators": reduce_operators,
        "increase_field_families": increase_families,
        "reduce_field_families": reduce_families,
        "preferred_seed_families": _dedupe_ordered(preferred_seed_families),
        "blocked_seed_families": _dedupe_ordered(blocked_seed_families),
        "max_heavy_operator_share": round(min(heavy_cap, 0.10), 3),
        "mutation_share_recommendation": round(min(mutation_share, 0.10), 3),
        "ab_hybrid_share_recommendation": round(min(ab_hybrid_share, 0.05), 3),
        "settings_variant_share_recommendation": round(min(settings_share, 0.03), 3),
        "safe_random_share_minimum": 0.05,
        "quality_gate_recommendation": _quality_gate_recommendation(delay, metrics),
        "risk_warnings": risk_warnings,
        "blocking_issues": blocking_issues,
        "reasons": reasons,
        "next_actions": next_actions,
    }


def _increase_operators(report: Dict[str, Any]) -> List[str]:
    candidates = _operator_names(_safe_dict(report.get("operator_recommendations")).get("increase"))
    candidates.extend(_string_list(_safe_dict(report.get("generation_policy_hints")).get("increase_operators")))
    filtered = [operator for operator in candidates if _operator_can_increase(operator)]
    if not filtered:
        filtered = DEFAULT_INCREASE_OPERATORS
    return _dedupe_ordered(filtered)


def _reduce_operators(report: Dict[str, Any]) -> List[str]:
    candidates = _operator_names(_safe_dict(report.get("operator_recommendations")).get("reduce"))
    candidates.extend(_string_list(_safe_dict(report.get("generation_policy_hints")).get("reduce_operators")))
    for operator in sorted(HEAVY_OPERATORS):
        if not _heavy_operator_has_strong_evidence(report, operator):
            candidates.append(operator)
    return _dedupe_ordered(candidates)


def _increase_field_families(report: Dict[str, Any], records: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    candidates = _family_names(_safe_dict(report.get("field_family_recommendations")).get("increase"))
    candidates.extend(_string_list(_safe_dict(report.get("generation_policy_hints")).get("increase_field_families")))
    if not candidates:
        candidates.extend(_families_from_records(records.get("elite_pool", [])))
        candidates.extend(_families_from_records(records.get("combo_candidates", [])))
    return [family for family in _dedupe_ordered(candidates) if family not in {"unknown", "malformed"}]


def _reduce_field_families(report: Dict[str, Any]) -> List[str]:
    candidates = ["unknown"]
    candidates.extend(_family_names(_safe_dict(report.get("field_family_recommendations")).get("reduce")))
    candidates.extend(_string_list(_safe_dict(report.get("generation_policy_hints")).get("reduce_field_families")))
    candidates.extend(_weak_pattern_field_families(report))
    return _dedupe_ordered(candidates)


def _preferred_seed_families(report: Dict[str, Any], records: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    families: List[str] = []
    for record in _safe_list(_safe_dict(report.get("family_memory_summary")).get("best_families")):
        if isinstance(record, dict):
            family = record.get("structure_family_key")
            if family:
                families.append(str(family))
    if not families:
        for record in sorted(records.get("family_memory", []), key=lambda item: str(item.get("structure_family_key") or item.get("family_key") or "")):
            recommendation = str(record.get("recommendation") or "").lower()
            if "promote" in recommendation or "keep" in recommendation:
                key = record.get("structure_family_key") or record.get("family_key")
                if key:
                    families.append(str(key))
    return families[:20]


def _blocked_seed_families(report: Dict[str, Any], reduce_families: Sequence[str]) -> List[str]:
    blocked: List[str] = []
    for record in _safe_list(_safe_dict(report.get("family_memory_summary")).get("repeated_bad_families")):
        if isinstance(record, dict):
            key = record.get("structure_family_key") or record.get("family_key")
            if key:
                blocked.append(str(key))
    blocked.extend(reduce_families)
    return blocked[:50]


def _quality_gate_recommendation(delay: bool, metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "require_quality_gate_before_generation_integration": True,
        "minimum_quality_score_for_mutation": 0.45 if not delay else 0.55,
        "maximum_risk_score_for_mutation": 0.55 if not delay else 0.45,
        "reject_unknown_operator": True,
        "reject_malformed_expression": True,
        "reject_severe_submit_failed": True,
        "observed_reject_ratio": round(metrics["reject_ratio"], 6),
        "observed_severe_failure_ratio": round(metrics["severe_ratio"], 6),
    }


def _policy_status(
    source_report_status: Dict[str, Any],
    delay: bool,
    blocking_issues: Sequence[str],
    metrics: Dict[str, Any],
) -> str:
    if source_report_status.get("status") != "ok":
        return "blocked"
    if blocking_issues or metrics["reject_ratio"] >= 0.20:
        return "blocked"
    if delay or metrics["severe_ratio"] >= 0.08 or metrics["elite_count"] < 20:
        return "conservative_candidate"
    return "active_candidate"


def _source_report_status(status: Dict[str, Any]) -> Dict[str, Any]:
    result = {
        "path": status.get("path"),
        "status": status.get("status", "unknown"),
        "record_count": status.get("record_count", 0),
        "malformed_lines": status.get("malformed_lines", 0),
        "skipped_lines": status.get("skipped_lines", 0),
        "blocking_issues": [],
        "reasons": [],
    }
    if status.get("status") != "ok":
        result["blocking_issues"].append(f"research_report is {status.get('status', 'unknown')}")
        result["reasons"].append("research report is unavailable or invalid; policy cannot be active")
    if status.get("error"):
        result["error"] = status["error"]
    return result


def _next_actions(policy_status: str, delay: bool, report_actions: Sequence[str]) -> List[str]:
    actions = list(report_actions)
    if policy_status == "blocked":
        actions.append("Do not connect generation_policy.json to Step4 until blocking issues are resolved.")
    elif delay:
        actions.append("Keep this policy sidecar-only and rerun after quality/risk improves.")
    else:
        actions.append("Review policy manually before any future feature-flagged integration.")
    actions.append("Do not turn on feature flags from the policy builder.")
    return _dedupe_sorted(actions)


def write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build conservative memory-aware generation policy sidecar.")
    parser.add_argument("--research-report", default=str(DEFAULTS["research_report"]))
    parser.add_argument("--pattern", default=str(DEFAULTS["pattern"]))
    parser.add_argument("--elite-pool", default=str(DEFAULTS["elite_pool"]))
    parser.add_argument("--family-memory", default=str(DEFAULTS["family_memory"]))
    parser.add_argument("--feedback", default=str(DEFAULTS["feedback"]))
    parser.add_argument("--quality", default=str(DEFAULTS["quality"]))
    parser.add_argument("--settings-plan", default=str(DEFAULTS["settings_plan"]))
    parser.add_argument("--combo-candidates", default=str(DEFAULTS["combo_candidates"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    paths = {
        "research_report": args.research_report,
        "pattern": args.pattern,
        "elite_pool": args.elite_pool,
        "family_memory": args.family_memory,
        "feedback": args.feedback,
        "quality": args.quality,
        "settings_plan": args.settings_plan,
        "combo_candidates": args.combo_candidates,
    }
    policy = build_generation_policy(paths=paths, seed=args.seed)
    write_json(args.out, policy)
    print(f"Generation policy written: {args.out}")
    print(f"Policy status: {policy['policy_status']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


def _input_warnings(input_status: Dict[str, Dict[str, Any]]) -> List[str]:
    warnings: List[str] = []
    for name, status in sorted(input_status.items()):
        if status.get("status") in {"missing", "empty", "malformed"}:
            warnings.append(f"{name} is {status['status']}")
        if status.get("malformed_lines"):
            warnings.append(f"{name} skipped {status['malformed_lines']} malformed JSONL line(s)")
    return warnings


def _operator_names(value: Any) -> List[str]:
    names: List[str] = []
    for item in _safe_list(value):
        if isinstance(item, dict):
            raw = item.get("operator") or item.get("name") or item.get("value")
        else:
            raw = item
        if raw:
            names.append(str(raw))
    return names


def _family_names(value: Any) -> List[str]:
    names: List[str] = []
    for item in _safe_list(value):
        if isinstance(item, dict):
            raw = item.get("field_family") or item.get("family") or item.get("value")
        else:
            raw = item
        if raw:
            names.append(str(raw))
    return names


def _families_from_records(records: Sequence[Dict[str, Any]]) -> List[str]:
    return [str(record["primary_field_family"]) for record in records if record.get("primary_field_family")]


def _weak_pattern_field_families(report: Dict[str, Any]) -> List[str]:
    weak: List[str] = []
    pattern = _safe_dict(report.get("pattern_diagnosis_summary"))
    stats = pattern.get("field_family_stats")
    for item in _safe_list(stats):
        if not isinstance(item, dict):
            continue
        avg = _number(item.get("avg_sharpe"))
        positive = _number(item.get("positive_ratio"))
        family = item.get("value") or item.get("field_family")
        if family and ((avg is not None and avg < 0) or (positive is not None and positive < 0.4)):
            weak.append(str(family))
    return weak


def _unknown_family_count(report: Dict[str, Any], records: Dict[str, List[Dict[str, Any]]]) -> int:
    count = 0
    for summary_name, key in [
        ("elite_seed_summary", "primary_field_family_distribution"),
        ("combo_candidate_summary", "field_family_distribution"),
    ]:
        distribution = _safe_dict(_safe_dict(report.get(summary_name)).get(key))
        count += int(_number(distribution.get("unknown")) or 0)
    if count:
        return count
    for input_name in ("elite_pool", "combo_candidates"):
        count += sum(1 for record in records.get(input_name, []) if str(record.get("primary_field_family") or "").lower() == "unknown")
    return count


def _heavy_operator_has_strong_evidence(report: Dict[str, Any], operator: str) -> bool:
    pattern = _safe_dict(report.get("pattern_diagnosis_summary"))
    stats = pattern.get("operator_stats")
    for item in _safe_list(stats):
        if not isinstance(item, dict):
            continue
        if str(item.get("value") or item.get("operator") or "") != operator:
            continue
        avg = _number(item.get("avg_sharpe"))
        positive_count = _number(item.get("positive_count")) or 0.0
        count = _number(item.get("count")) or 0.0
        return bool(avg is not None and avg > 0.15 and count >= 5 and positive_count / count >= 0.55)
    return False


def _operator_can_increase(operator: str) -> bool:
    if operator in FORBIDDEN_AUTO_INCREASE:
        return False
    return not (operator.startswith("group_") or operator.startswith("vec_") or operator.startswith("reduce_"))


def _safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _string_list(value: Any) -> List[str]:
    return [str(item) for item in _safe_list(value) if item not in (None, "")]


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bounded_float(value: Any, *, default: float, low: float, high: float) -> float:
    number = _number(value)
    if number is None:
        number = default
    return min(max(number, low), high)


def _dedupe_ordered(values: Sequence[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        text = str(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _dedupe_sorted(values: Sequence[str]) -> List[str]:
    return sorted({str(value) for value in values if value})


def _counter(values: Sequence[str]) -> Dict[str, int]:
    counter = Counter(str(value) for value in values if value not in (None, ""))
    return {key: counter[key] for key in sorted(counter)}


if __name__ == "__main__":
    raise SystemExit(main())
