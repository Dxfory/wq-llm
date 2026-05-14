"""Select a small planning-only settings variant run batch."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "settings_plan": ROOT / "generation_two" / "memory" / "settings_evolution_plan.jsonl",
    "quality": ROOT / "generation_two" / "memory" / "ra_quality_scores.jsonl",
    "feedback": ROOT / "generation_two" / "memory" / "failure_feedback.jsonl",
    "policy": ROOT / "generation_two" / "memory" / "generation_policy.json",
    "research_report": ROOT / "generation_two" / "reports" / "research_state_report.json",
    "out": ROOT / "generation_two" / "memory" / "settings_variant_run_plan.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "settings_variant_run_plan_summary.md",
}

ALLOWED_PRIORITIES = {"high", "medium"}
ALLOWED_ACTIONS = {"mutate_light", "mutate_heavy", "elite_seed_candidate", "observe"}
GOOD_OBSERVE_MIN_QUALITY = 0.20
MIN_QUALITY_SCORE = 0.05
MAX_RISK_SCORE = 0.80
SEVERE_LABELS = {"malformed_expression", "unknown_operator", "submit_failed"}
AVOID_LABELS = {"runtime_timeout"}
SETTINGS_FIXABLE_LABELS = {
    "low_fitness",
    "high_turnover",
    "low_turnover",
    "weight_concentration",
    "low_subuniverse",
}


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


def build_settings_variant_run_plan(
    *,
    paths: Dict[str, str | Path],
    max_variants: int = 20,
    max_per_alpha: int = 2,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    settings_records, settings_status = safe_read_jsonl(paths["settings_plan"])
    quality_records, quality_status = safe_read_jsonl(paths["quality"])
    feedback_records, feedback_status = safe_read_jsonl(paths["feedback"])
    policy_payload, policy_status = safe_read_json(paths["policy"])
    research_payload, research_status = safe_read_json(paths["research_report"])
    input_status = {
        "settings_plan": settings_status,
        "quality": quality_status,
        "feedback": feedback_status,
        "policy": policy_status,
        "research_report": research_status,
    }
    quality_index = _index_quality_records(quality_records)
    feedback_index = _index_feedback_records(feedback_records)
    candidates: List[Dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()

    for index, record in enumerate(settings_records, start=1):
        candidate, reason = _candidate_from_record(record, index, quality_index, feedback_index)
        if candidate is None:
            skip_reasons[reason] += 1
            continue
        candidates.append(candidate)

    selected = _select_candidates(candidates, max_variants=max(0, max_variants), max_per_alpha=max(1, max_per_alpha))
    created_at = generated_at(seed)
    plan_records = [_run_plan_record(candidate, i, created_at) for i, candidate in enumerate(selected, start=1)]
    selected_ids = {candidate["candidate_key"] for candidate in selected}
    skip_reasons["not_selected_due_to_batch_limits"] += sum(1 for candidate in candidates if candidate["candidate_key"] not in selected_ids)

    summary = _summary(
        plan_records=plan_records,
        candidates=candidates,
        skip_reasons=skip_reasons,
        input_status=input_status,
        policy_payload=policy_payload,
        research_payload=research_payload,
        max_variants=max_variants,
        max_per_alpha=max_per_alpha,
        seed=seed,
    )
    return plan_records, summary


def render_markdown_summary(summary: Dict[str, Any]) -> str:
    lines = [
        "# Settings Variant Run Plan Summary",
        "",
        "## Counts",
        "",
        f"- selected_variant_count: {summary.get('selected_variant_count', 0)}",
        f"- skipped_count: {summary.get('skipped_count', 0)}",
        f"- eligible_candidate_count: {summary.get('eligible_candidate_count', 0)}",
        f"- max_variants: {summary.get('max_variants', 0)}",
        f"- max_per_alpha: {summary.get('max_per_alpha', 0)}",
        "",
        "## Priority Distribution",
        "",
    ]
    lines.extend(_markdown_counter(summary.get("priority_distribution")))
    lines.extend(["", "## Top Selection Reasons", ""])
    lines.extend(_markdown_counter(summary.get("top_selection_reasons")))
    lines.extend(["", "## Skipped Reasons", ""])
    lines.extend(_markdown_counter(summary.get("skipped_reasons")))
    lines.extend(["", "## Risk Warnings", ""])
    lines.extend(_markdown_bullets(summary.get("risk_warnings") or []))
    lines.extend(["", "## Planning Only", ""])
    lines.append("- This file is a manual experiment plan only; it does not call the WorldQuant API, submit alphas, or simulate variants.")
    lines.append("- Each selected record has safety_status=planned_only and do_not_submit_directly=true.")
    lines.extend(["", "## Next Manual Validation Steps", ""])
    lines.extend(
        _markdown_bullets(
            summary.get("next_manual_validation_steps")
            or [
                "Review selected expressions and proposed settings manually.",
                "Run only a small controlled experiment after safety review.",
            ]
        )
    )
    lines.append("")
    return "\n".join(lines)


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    text = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Plan a small settings-variant run batch without submitting anything.")
    parser.add_argument("--settings-plan", default=str(DEFAULTS["settings_plan"]))
    parser.add_argument("--quality", default=str(DEFAULTS["quality"]))
    parser.add_argument("--feedback", default=str(DEFAULTS["feedback"]))
    parser.add_argument("--policy", default=str(DEFAULTS["policy"]))
    parser.add_argument("--research-report", default=str(DEFAULTS["research_report"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--max-variants", type=int, default=20)
    parser.add_argument("--max-per-alpha", type=int, default=2)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    paths = {
        "settings_plan": args.settings_plan,
        "quality": args.quality,
        "feedback": args.feedback,
        "policy": args.policy,
        "research_report": args.research_report,
    }
    records, summary = build_settings_variant_run_plan(
        paths=paths,
        max_variants=args.max_variants,
        max_per_alpha=args.max_per_alpha,
        seed=args.seed,
    )
    write_jsonl(args.out, records)
    write_text(args.summary_out, render_markdown_summary(summary))
    print(f"Settings variant run plan written: {args.out}")
    print(f"Settings variant summary written: {args.summary_out}")
    print(f"Selected variant count: {summary['selected_variant_count']}")
    print(f"Skipped count: {summary['skipped_count']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _candidate_from_record(
    record: Dict[str, Any],
    record_index: int,
    quality_index: Dict[str, Dict[str, Any]],
    feedback_index: Dict[str, List[Dict[str, Any]]],
) -> Tuple[Optional[Dict[str, Any]], str]:
    alpha_id = _text(record.get("alpha_id"))
    source_row_id = record.get("source_row_id")
    key = alpha_id or (str(source_row_id) if source_row_id not in (None, "") else "")
    quality_record = quality_index.get(alpha_id) or quality_index.get(str(source_row_id)) or {}
    merged = {**quality_record, **record}
    expression = _text(merged.get("expression") or merged.get("template"))
    proposed_settings = merged.get("proposed_settings")
    priority = _text(merged.get("priority")).lower()
    action = _text(merged.get("action_source") or merged.get("action")).lower()
    quality_score = _number(merged.get("quality_score"))
    risk_score = _number(merged.get("risk_score"))
    feedback_labels = _dedupe_ordered(
        [
            *_string_list(quality_record.get("feedback_labels")),
            *_string_list(record.get("feedback_labels")),
            *[item.get("failure_label") for item in feedback_index.get(alpha_id, []) if item.get("failure_label")],
        ]
    )

    if priority not in ALLOWED_PRIORITIES:
        return None, "priority_not_high_or_medium"
    if action not in ALLOWED_ACTIONS:
        return None, "action_not_allowed"
    if action == "reject":
        return None, "reject_action"
    if action == "observe" and (quality_score is None or quality_score < GOOD_OBSERVE_MIN_QUALITY):
        return None, "observe_not_good_enough"
    if not expression:
        return None, "missing_expression"
    if not isinstance(proposed_settings, dict) or not proposed_settings:
        return None, "missing_proposed_settings"
    if quality_score is None or quality_score < MIN_QUALITY_SCORE:
        return None, "quality_score_extremely_low"
    if risk_score is None or risk_score > MAX_RISK_SCORE:
        return None, "risk_score_not_manageable"
    if any(label in SEVERE_LABELS for label in feedback_labels):
        return None, "severe_feedback_label"
    if any(label in AVOID_LABELS for label in feedback_labels):
        return None, "runtime_timeout_or_heavy_feedback"

    fixable = [label for label in feedback_labels if label in SETTINGS_FIXABLE_LABELS]
    if not fixable:
        return None, "no_settings_fixable_feedback"

    settings_type_key = _settings_type_key(merged.get("current_settings"), proposed_settings)
    field_family = _text(merged.get("primary_field_family") or merged.get("field_family"))
    structure_family = _text(merged.get("structure_family_key") or merged.get("family_key"))
    score = _selection_score(
        priority=priority,
        action=action,
        quality_score=quality_score,
        risk_score=risk_score,
        fixable_count=len(fixable),
    )
    return {
        "candidate_key": f"{record_index}:{_text(record.get('plan_id')) or key or expression}",
        "record": merged,
        "source_plan_id": record.get("plan_id") or record.get("settings_plan_id"),
        "source_row_id": source_row_id,
        "alpha_id": alpha_id,
        "expression": expression,
        "current_settings": merged.get("current_settings") if isinstance(merged.get("current_settings"), dict) else {},
        "proposed_settings": proposed_settings,
        "quality_score": quality_score,
        "risk_score": risk_score,
        "priority": priority,
        "action": action,
        "feedback_labels": feedback_labels,
        "fixable_labels": fixable,
        "field_family": field_family,
        "structure_family": structure_family,
        "settings_type_key": settings_type_key,
        "expected_effect": _text(merged.get("expected_effect")) or _expected_effect(fixable),
        "selection_score": score,
        "record_index": record_index,
    }, ""


def _select_candidates(candidates: Sequence[Dict[str, Any]], *, max_variants: int, max_per_alpha: int) -> List[Dict[str, Any]]:
    ranked = sorted(candidates, key=_candidate_sort_key)
    selected: List[Dict[str, Any]] = []
    per_alpha: Counter[str] = Counter()
    used_families: Counter[str] = Counter()
    used_structures: Counter[str] = Counter()
    used_settings: Counter[str] = Counter()

    while ranked and len(selected) < max_variants:
        best_index = 0
        best_key = None
        for index, candidate in enumerate(ranked):
            alpha_key = candidate.get("alpha_id") or f"row:{candidate.get('source_row_id')}" or f"candidate:{candidate['record_index']}"
            if per_alpha[alpha_key] >= max_per_alpha:
                continue
            diversity_penalty = (
                used_families[candidate.get("field_family") or ""] * 0.02
                + used_structures[candidate.get("structure_family") or ""] * 0.02
                + used_settings[candidate.get("settings_type_key") or ""] * 0.01
            )
            key = (-candidate["selection_score"] + diversity_penalty, _candidate_sort_key(candidate))
            if best_key is None or key < best_key:
                best_key = key
                best_index = index
        if best_key is None:
            break
        candidate = ranked.pop(best_index)
        alpha_key = candidate.get("alpha_id") or f"row:{candidate.get('source_row_id')}" or f"candidate:{candidate['record_index']}"
        selected.append(candidate)
        per_alpha[alpha_key] += 1
        used_families[candidate.get("field_family") or ""] += 1
        used_structures[candidate.get("structure_family") or ""] += 1
        used_settings[candidate.get("settings_type_key") or ""] += 1

    return sorted(selected, key=_candidate_sort_key)


def _run_plan_record(candidate: Dict[str, Any], index: int, created_at: str) -> Dict[str, Any]:
    return {
        "run_plan_id": f"settings_variant_run_{index:04d}",
        "source_plan_id": candidate.get("source_plan_id"),
        "source_row_id": candidate.get("source_row_id"),
        "alpha_id": candidate.get("alpha_id"),
        "expression": candidate.get("expression"),
        "template": candidate.get("record", {}).get("template") or candidate.get("expression"),
        "current_settings": candidate.get("current_settings") or {},
        "proposed_settings": candidate.get("proposed_settings") or {},
        "quality_score": _round(candidate.get("quality_score")),
        "risk_score": _round(candidate.get("risk_score")),
        "priority": candidate.get("priority"),
        "feedback_labels": candidate.get("feedback_labels") or [],
        "selection_reason": _selection_reason(candidate),
        "expected_effect": candidate.get("expected_effect"),
        "safety_status": "planned_only",
        "do_not_submit_directly": True,
        "created_at": created_at,
    }


def _summary(
    *,
    plan_records: Sequence[Dict[str, Any]],
    candidates: Sequence[Dict[str, Any]],
    skip_reasons: Counter[str],
    input_status: Dict[str, Dict[str, Any]],
    policy_payload: Any,
    research_payload: Any,
    max_variants: int,
    max_per_alpha: int,
    seed: Optional[int],
) -> Dict[str, Any]:
    risk_warnings = _input_warnings(input_status)
    if isinstance(policy_payload, dict):
        if policy_payload.get("policy_status") == "blocked":
            risk_warnings.append("Generation policy is blocked; keep this as a planning-only settings experiment.")
        risk_warnings.extend(_string_list(policy_payload.get("risk_warnings")))
    if isinstance(research_payload, dict) and research_payload.get("blocking_issues"):
        risk_warnings.append("Research state has blocking issues; do not scale beyond a small manual settings experiment.")
    risk_warnings.append("No WorldQuant API, submission, simulation, database, or generation runtime action is performed.")
    return {
        "generated_at": generated_at(seed),
        "selected_variant_count": len(plan_records),
        "skipped_count": sum(skip_reasons.values()),
        "eligible_candidate_count": len(candidates),
        "max_variants": max_variants,
        "max_per_alpha": max_per_alpha,
        "input_file_status": input_status,
        "priority_distribution": _counter(record.get("priority") for record in plan_records),
        "top_selection_reasons": _top_counter(_flatten(record.get("feedback_labels") for record in plan_records)),
        "skipped_reasons": dict(sorted(skip_reasons.items())),
        "risk_warnings": _dedupe_sorted(risk_warnings),
        "next_manual_validation_steps": [
            "Review each selected expression and proposed_settings before any manual run.",
            "Confirm no selected record has severe feedback or malformed expression warnings.",
            "Run only the selected small batch; do not run the full settings_evolution_plan.jsonl.",
            "Compare each settings variant against its original alpha before promotion.",
        ],
    }


def _index_quality_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for record in records:
        for key in (_text(record.get("alpha_id")), _text(record.get("source_row_id"))):
            if key and key not in index:
                index[key] = record
    return index


def _index_feedback_records(records: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    index: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        alpha_id = _text(record.get("alpha_id"))
        if alpha_id:
            index[alpha_id].append(record)
    return dict(index)


def _selection_score(*, priority: str, action: str, quality_score: float, risk_score: float, fixable_count: int) -> float:
    score = 0.0
    score += 2.0 if priority == "high" else 1.0
    score += {"elite_seed_candidate": 0.5, "mutate_light": 0.4, "mutate_heavy": 0.3, "observe": 0.1}.get(action, 0.0)
    score += quality_score
    score += max(0.0, 1.0 - risk_score) * 0.5
    score += min(fixable_count, 3) * 0.1
    return round(score, 6)


def _candidate_sort_key(candidate: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        -candidate.get("selection_score", 0),
        candidate.get("priority") != "high",
        -(candidate.get("quality_score") or 0),
        candidate.get("risk_score") or 0,
        str(candidate.get("alpha_id") or ""),
        str(candidate.get("source_plan_id") or ""),
        int(candidate.get("record_index") or 0),
    )


def _selection_reason(candidate: Dict[str, Any]) -> str:
    labels = ", ".join(candidate.get("fixable_labels") or [])
    return (
        f"priority={candidate.get('priority')}; action={candidate.get('action')}; "
        f"quality_score={_round(candidate.get('quality_score'))}; risk_score={_round(candidate.get('risk_score'))}; "
        f"settings-fixable feedback: {labels}"
    )


def _settings_type_key(current: Any, proposed: Dict[str, Any]) -> str:
    if not isinstance(current, dict):
        current = {}
    changed = []
    for key in sorted(proposed):
        if current.get(key) != proposed.get(key):
            changed.append(key)
    return "+".join(changed) or "no_change"


def _expected_effect(labels: Sequence[str]) -> str:
    if "high_turnover" in labels:
        return "Smoother turnover profile through decay and truncation changes."
    if "weight_concentration" in labels:
        return "Reduced position concentration through truncation and neutralization changes."
    if "low_subuniverse" in labels:
        return "Improved subuniverse robustness through alternate neutralization."
    return "Improve fitness through a conservative settings-only variant."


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


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _round(value: Any) -> Optional[float]:
    number = _number(value)
    if number is None:
        return None
    return round(number, 6)


def _text(value: Any) -> str:
    if value in (None, ""):
        return ""
    return str(value)


def _string_list(value: Any) -> List[str]:
    if value in (None, ""):
        return []
    if isinstance(value, list):
        return [str(item) for item in value if item not in (None, "")]
    return [str(value)]


def _dedupe_ordered(values: Sequence[Any]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        text = _text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _dedupe_sorted(values: Sequence[str]) -> List[str]:
    return sorted({str(value) for value in values if value})


def _counter(values: Any) -> Dict[str, int]:
    counter = Counter(str(value) for value in values if value not in (None, ""))
    return {key: counter[key] for key in sorted(counter)}


def _top_counter(values: Any, limit: int = 10) -> Dict[str, int]:
    counts = _counter(values)
    return {key: value for key, value in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]}


def _flatten(values: Any) -> List[Any]:
    flattened: List[Any] = []
    for value in values:
        if isinstance(value, list):
            flattened.extend(value)
        elif value not in (None, ""):
            flattened.append(value)
    return flattened


def _markdown_counter(counter: Any) -> List[str]:
    if not isinstance(counter, dict) or not counter:
        return ["- None."]
    return [f"- {key}: {counter[key]}" for key in sorted(counter)]


def _markdown_bullets(items: Sequence[str]) -> List[str]:
    if not items:
        return ["- None."]
    return [f"- {item}" for item in items]


if __name__ == "__main__":
    raise SystemExit(main())
