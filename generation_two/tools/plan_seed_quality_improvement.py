"""Plan conservative seed quality improvements from mutate-light candidates.

This tool is sidecar-only. It writes planned-only expression variants for
human review and later safety validation; it does not call APIs, submit,
simulate, or modify runtime generation behavior.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
PLAN_VERSION = "seed_quality_improvement_plan_v1"

DEFAULTS = {
    "recommendations": ROOT / "generation_two" / "memory" / "seed_diversity_recommendations.jsonl",
    "elite_pool": ROOT / "generation_two" / "memory" / "elite_seed_pool.jsonl",
    "family_memory": ROOT / "generation_two" / "memory" / "family_memory.jsonl",
    "quality": ROOT / "generation_two" / "memory" / "ra_quality_scores.jsonl",
    "feedback": ROOT / "generation_two" / "memory" / "failure_feedback.jsonl",
    "settings_evidence": ROOT / "generation_two" / "memory" / "settings_variant_evidence.json",
    "research_report": ROOT / "generation_two" / "reports" / "research_state_report.json",
    "policy": ROOT / "generation_two" / "memory" / "generation_policy.json",
    "out": ROOT / "generation_two" / "memory" / "seed_quality_improvement_plan.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "seed_quality_improvement_plan_summary.md",
}

OPERATOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
PLACEHOLDER_RE = re.compile(r"\b(?:OPERATOR|DATA_FIELD)[A-Za-z0-9_]*\b", re.IGNORECASE)

FORBIDDEN_OPERATOR_EXACT = {
    "bucket",
    "power",
    "quantile",
    "self_corr",
    "signed_power",
    "trade_when",
    "ts_backfill",
}
FORBIDDEN_OPERATOR_PREFIXES = ("group_", "reduce_", "vec_")
FORBIDDEN_FIELD_DEFAULTS = {"fnd44_cashflow_accruals"}
SEVERE_FEEDBACK_LABELS = {"malformed_expression", "runtime_timeout", "submit_failed", "unknown_operator"}
UNARY_OPERATORS = {"abs", "log", "rank", "sqrt", "zscore"}
BINARY_OPERATORS = {"add", "and", "divide", "greater", "less", "multiply", "or", "subtract"}
WINDOW_OPERATORS = {
    "ts_arg_max",
    "ts_arg_min",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
}
BUILTIN_TOKENS = (
    FORBIDDEN_OPERATOR_EXACT
    | set(UNARY_OPERATORS)
    | set(BINARY_OPERATORS)
    | set(WINDOW_OPERATORS)
    | {
        "if_else",
        "max",
        "min",
        "normalize",
        "scale",
        "ts_corr",
        "ts_covariance",
        "ts_regression",
        "winsorize",
    }
)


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


def build_seed_quality_improvement_plan(
    *,
    paths: Dict[str, str | Path],
    max_plans: int = 24,
    max_per_seed: int = 4,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    recommendations, rec_status = safe_read_jsonl(paths["recommendations"])
    elite_pool, elite_status = safe_read_jsonl(paths["elite_pool"])
    family_memory, family_status = safe_read_jsonl(paths["family_memory"])
    quality_records, quality_status = safe_read_jsonl(paths["quality"])
    feedback_records, feedback_status = safe_read_jsonl(paths["feedback"])
    settings_payload, settings_status = safe_read_json(paths["settings_evidence"])
    research_payload, research_status = safe_read_json(paths["research_report"])
    policy_payload, policy_status = safe_read_json(paths["policy"])

    input_status = {
        "recommendations": rec_status,
        "elite_pool": elite_status,
        "family_memory": family_status,
        "quality": quality_status,
        "feedback": feedback_status,
        "settings_evidence": settings_status,
        "research_report": research_status,
        "policy": policy_status,
    }
    settings_evidence = settings_payload if isinstance(settings_payload, dict) else {}
    research_report = research_payload if isinstance(research_payload, dict) else {}
    policy = policy_payload if isinstance(policy_payload, dict) else {}
    invalid_fields = _invalid_fields(settings_evidence, research_report, policy)
    settings_rejected_alpha_ids = _settings_rejected_alpha_ids(settings_evidence)
    quality_index = _index_by_alpha(quality_records)
    feedback_index = _feedback_index(feedback_records)
    family_rarity = _rarity_counts(elite_pool, "primary_field_family")
    operator_rarity = _operator_rarity(elite_pool)
    elite_index = _index_by_alpha(elite_pool)
    family_memory_index = _family_memory_index(family_memory)

    raw_mutate_light = [record for record in recommendations if record.get("recommendation") == "mutate_light"]
    candidates: List[Dict[str, Any]] = []
    exclusion_reasons: List[Dict[str, Any]] = []
    for recommendation in raw_mutate_light:
        candidate = _merge_candidate(
            recommendation,
            elite_index=elite_index,
            quality_index=quality_index,
            feedback_index=feedback_index,
            family_memory=family_memory_index,
        )
        reason = _candidate_exclusion_reason(candidate, invalid_fields)
        if reason:
            exclusion_reasons.append(
                {
                    "alpha_id": candidate.get("alpha_id") or recommendation.get("alpha_id"),
                    "reason": reason,
                }
            )
            continue
        candidates.append(candidate)

    candidates = sorted(
        candidates,
        key=lambda item: (
            -_candidate_score(item, family_rarity=family_rarity, operator_rarity=operator_rarity, rejected_alpha_ids=settings_rejected_alpha_ids),
            str(item.get("alpha_id") or ""),
        ),
    )

    created_at = generated_at(seed)
    plans: List[Dict[str, Any]] = []
    per_seed_counts: Counter[str] = Counter()
    seen_variants: set[str] = set()
    for candidate in candidates:
        if len(plans) >= max_plans:
            break
        variants = _proposed_variants(candidate)
        for variant in variants:
            if len(plans) >= max_plans:
                break
            alpha_id = str(candidate.get("alpha_id") or "")
            if per_seed_counts[alpha_id] >= max_per_seed:
                break
            expression = variant["expression"]
            if expression in seen_variants:
                continue
            safety_reason = _unsafe_expression_reason(expression, invalid_fields)
            if safety_reason:
                continue
            source_ops = _operators(str(candidate.get("source_expression") or ""))
            variant_ops = _operators(expression)
            if len(variant_ops) > len(source_ops) + 2:
                continue
            seen_variants.add(expression)
            per_seed_counts[alpha_id] += 1
            plans.append(
                {
                    "plan_id": f"seed_quality_plan_{len(plans) + 1:04d}",
                    "source_alpha_id": alpha_id,
                    "source_expression": candidate.get("source_expression"),
                    "source_action": candidate.get("source_action"),
                    "primary_field_family": candidate.get("primary_field_family"),
                    "structure_family_key": candidate.get("structure_family_key"),
                    "quality_score": _number(candidate.get("quality_score")),
                    "risk_score": _number(candidate.get("risk_score")),
                    "proposed_variant_expression": expression,
                    "variant_type": variant["variant_type"],
                    "expected_effect": variant["expected_effect"],
                    "risk_warning": _variant_risk_warning(candidate, variant, policy, settings_rejected_alpha_ids),
                    "do_not_submit_directly": True,
                    "simulation_required": True,
                    "planner_status": "planned_only",
                    "created_at": created_at,
                }
            )

    summary = _summary(
        plans=plans,
        input_status=input_status,
        raw_mutate_light=raw_mutate_light,
        selected_candidates=candidates,
        exclusion_reasons=exclusion_reasons,
        invalid_fields=invalid_fields,
        policy=policy,
        seed=seed,
        max_plans=max_plans,
        max_per_seed=max_per_seed,
    )
    return plans, summary


def render_markdown(summary: Dict[str, Any], plans: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "# Seed Quality Improvement Plan",
        "",
        "## Executive Summary",
        "",
        f"- planner_status: {summary.get('planner_status')}",
        f"- raw_mutate_light_candidates: {summary.get('raw_mutate_light_candidate_count', 0)}",
        f"- selected_mutate_light_seed_count: {summary.get('selected_mutate_light_seed_count', 0)}",
        f"- generated_plan_count: {summary.get('generated_plan_count', 0)}",
        "- This is planning-only evidence; do not submit directly.",
        "- Do not recommend Step 12 from this plan alone.",
        "- next_step: validate plan safety before any simulation.",
        "",
        "## Plans Per Seed",
        "",
    ]
    plans_per_seed = summary.get("plans_per_seed") if isinstance(summary.get("plans_per_seed"), dict) else {}
    if plans_per_seed:
        lines.extend(f"- {alpha_id}: {plans_per_seed[alpha_id]}" for alpha_id in sorted(plans_per_seed))
    else:
        lines.append("- None.")
    lines.extend(["", "## Invalid Fields Excluded", ""])
    invalid_fields = summary.get("invalid_fields_excluded") or []
    lines.extend(f"- {field}" for field in invalid_fields) if invalid_fields else lines.append("- None.")
    lines.extend(["", "## Forbidden Operators Excluded", ""])
    forbidden = summary.get("forbidden_operators_excluded") or []
    lines.extend(f"- {operator}" for operator in forbidden) if forbidden else lines.append("- None.")
    observed = summary.get("observed_forbidden_operator_exclusions") or {}
    if observed:
        lines.extend(["", "### Observed Forbidden Operator Exclusions", ""])
        lines.extend(f"- {operator}: {observed[operator]}" for operator in sorted(observed))
    lines.extend(["", "## Top Proposed Variants", ""])
    if plans:
        for plan in plans[:10]:
            lines.append(
                f"- {plan['plan_id']} {plan['source_alpha_id']}: "
                f"{plan['variant_type']} -> {plan['proposed_variant_expression']}"
            )
    else:
        lines.append("- None.")
    lines.extend(["", "## Excluded Candidates", ""])
    exclusions = summary.get("excluded_candidates") or []
    if exclusions:
        for item in exclusions:
            lines.append(f"- {item.get('alpha_id')}: {item.get('reason')}")
    else:
        lines.append("- None.")
    lines.extend(["", "## Risk Warnings", ""])
    risk_warnings = summary.get("risk_warnings") or []
    lines.extend(f"- {warning}" for warning in risk_warnings) if risk_warnings else lines.append("- None.")
    lines.append("")
    return "\n".join(lines)


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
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
    parser = argparse.ArgumentParser(description="Plan conservative seed quality improvements.")
    parser.add_argument("--recommendations", default=str(DEFAULTS["recommendations"]))
    parser.add_argument("--elite-pool", default=str(DEFAULTS["elite_pool"]))
    parser.add_argument("--family-memory", default=str(DEFAULTS["family_memory"]))
    parser.add_argument("--quality", default=str(DEFAULTS["quality"]))
    parser.add_argument("--feedback", default=str(DEFAULTS["feedback"]))
    parser.add_argument("--settings-evidence", default=str(DEFAULTS["settings_evidence"]))
    parser.add_argument("--research-report", default=str(DEFAULTS["research_report"]))
    parser.add_argument("--policy", default=str(DEFAULTS["policy"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--max-plans", type=int, default=24)
    parser.add_argument("--max-per-seed", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    paths = {
        "recommendations": args.recommendations,
        "elite_pool": args.elite_pool,
        "family_memory": args.family_memory,
        "quality": args.quality,
        "feedback": args.feedback,
        "settings_evidence": args.settings_evidence,
        "research_report": args.research_report,
        "policy": args.policy,
    }
    plans, summary = build_seed_quality_improvement_plan(
        paths=paths,
        max_plans=args.max_plans,
        max_per_seed=args.max_per_seed,
        seed=args.seed,
    )
    write_jsonl(args.out, plans)
    write_text(args.summary_out, render_markdown(summary, plans))
    print(f"Seed quality improvement plans written: {args.out}")
    print(f"Seed quality improvement summary written: {args.summary_out}")
    print(f"Selected mutate-light seeds: {summary['selected_mutate_light_seed_count']}")
    print(f"Generated plans: {summary['generated_plan_count']}")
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


def _summary(
    *,
    plans: Sequence[Dict[str, Any]],
    input_status: Dict[str, Dict[str, Any]],
    raw_mutate_light: Sequence[Dict[str, Any]],
    selected_candidates: Sequence[Dict[str, Any]],
    exclusion_reasons: Sequence[Dict[str, Any]],
    invalid_fields: Sequence[str],
    policy: Dict[str, Any],
    seed: Optional[int],
    max_plans: int,
    max_per_seed: int,
) -> Dict[str, Any]:
    plans_per_seed = _counter(plan.get("source_alpha_id") for plan in plans)
    observed_forbidden = Counter()
    for item in exclusion_reasons:
        reason = str(item.get("reason") or "")
        if reason.startswith("forbidden_operator:"):
            observed_forbidden[reason.split(":", 1)[1]] += 1
    return {
        "generated_at": generated_at(seed),
        "plan_version": PLAN_VERSION,
        "planner_status": "planned_only",
        "input_file_status": input_status,
        "input_files_read": _input_files_read(input_status),
        "raw_mutate_light_candidate_count": len(raw_mutate_light),
        "selected_mutate_light_seed_count": len(selected_candidates),
        "generated_plan_count": len(plans),
        "plans_per_seed": plans_per_seed,
        "max_plans": max_plans,
        "max_per_seed": max_per_seed,
        "invalid_fields_excluded": sorted(set(invalid_fields)),
        "forbidden_operators_excluded": sorted(FORBIDDEN_OPERATOR_EXACT | {f"{prefix}*" for prefix in FORBIDDEN_OPERATOR_PREFIXES}),
        "observed_forbidden_operator_exclusions": {key: observed_forbidden[key] for key in sorted(observed_forbidden)},
        "excluded_candidates": list(exclusion_reasons),
        "top_proposed_variants": [
            {
                "plan_id": plan["plan_id"],
                "source_alpha_id": plan["source_alpha_id"],
                "variant_type": plan["variant_type"],
                "proposed_variant_expression": plan["proposed_variant_expression"],
            }
            for plan in plans[:10]
        ],
        "risk_warnings": _summary_risk_warnings(input_status, selected_candidates, policy),
        "recommended_next_action": "validate plan safety before any simulation",
        "do_not_recommend_step12": True,
        "notes": [
            "No API, submission, simulation, database, or runtime generation action was performed.",
            "Plans are expression ideas for later safety validation and controlled simulation only.",
        ],
    }


def _merge_candidate(
    recommendation: Dict[str, Any],
    *,
    elite_index: Dict[str, Dict[str, Any]],
    quality_index: Dict[str, Dict[str, Any]],
    feedback_index: Dict[str, List[str]],
    family_memory: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    alpha_id = str(recommendation.get("alpha_id") or recommendation.get("seed_key") or "")
    elite = elite_index.get(alpha_id, {})
    quality = quality_index.get(alpha_id, {})
    structure = recommendation.get("structure_family_key") or elite.get("structure_family_key")
    family_record = family_memory.get(str(structure or ""), {})
    expression = (
        elite.get("expression")
        or elite.get("template")
        or recommendation.get("expression")
        or recommendation.get("template")
    )
    return {
        **elite,
        **recommendation,
        "alpha_id": alpha_id,
        "source_expression": expression,
        "source_action": recommendation.get("recommendation"),
        "quality_score": _first_number(recommendation, quality, elite, "quality_score"),
        "risk_score": _first_number(recommendation, quality, elite, "risk_score"),
        "sharpe": _first_number(recommendation, quality, elite, "sharpe"),
        "fitness": _first_number(recommendation, quality, elite, "fitness"),
        "primary_field_family": recommendation.get("primary_field_family") or elite.get("primary_field_family"),
        "structure_family_key": structure,
        "fields": _safe_list(elite.get("fields") or recommendation.get("fields")),
        "operators": _safe_list(elite.get("operators") or recommendation.get("operators")),
        "feedback_labels": _dedupe_sorted(_safe_list(recommendation.get("feedback_labels")) + feedback_index.get(alpha_id, [])),
        "family_memory_recommendation": family_record.get("recommendation"),
    }


def _candidate_exclusion_reason(candidate: Dict[str, Any], invalid_fields: Sequence[str]) -> Optional[str]:
    expression = str(candidate.get("source_expression") or "")
    if not candidate.get("alpha_id"):
        return "missing_alpha_id"
    if not expression.strip():
        return "missing_expression"
    return _unsafe_expression_reason(expression, invalid_fields)


def _unsafe_expression_reason(expression: str, invalid_fields: Sequence[str]) -> Optional[str]:
    if not expression or not str(expression).strip():
        return "missing_expression"
    if PLACEHOLDER_RE.search(expression):
        return "placeholder"
    if not _balanced_parentheses(expression):
        return "malformed_expression"
    lowered_tokens = {token.lower() for token in TOKEN_RE.findall(expression)}
    for field in invalid_fields:
        if str(field).lower() in lowered_tokens:
            return f"invalid_field:{field}"
    for operator in _operators(expression):
        forbidden = _forbidden_operator_name(operator)
        if forbidden:
            return f"forbidden_operator:{forbidden}"
    malformed = _malformed_call_reason(expression)
    if malformed:
        return malformed
    return None


def _candidate_score(
    candidate: Dict[str, Any],
    *,
    family_rarity: Dict[str, int],
    operator_rarity: Dict[str, int],
    rejected_alpha_ids: set[str],
) -> float:
    quality = _number(candidate.get("quality_score")) or 0.0
    risk = _number(candidate.get("risk_score")) or 0.0
    family = str(candidate.get("primary_field_family") or "unknown")
    operators = _operators(str(candidate.get("source_expression") or ""))
    severe_count = len(SEVERE_FEEDBACK_LABELS.intersection(set(candidate.get("feedback_labels") or [])))
    rarity_bonus = 0.0
    if family:
        rarity_bonus += 0.04 / max(1, family_rarity.get(family, 1))
    if operators:
        rarity_bonus += sum(0.02 / max(1, operator_rarity.get(operator, 1)) for operator in operators) / len(operators)
    penalty = risk * 0.25 + severe_count * 0.08
    if candidate.get("alpha_id") in rejected_alpha_ids:
        penalty += 0.10
    return round(quality + rarity_bonus - penalty, 6)


def _proposed_variants(candidate: Dict[str, Any]) -> List[Dict[str, str]]:
    expression = _clean_expression(str(candidate.get("source_expression") or ""))
    fields = [str(field) for field in _safe_list(candidate.get("fields")) if field]
    main_field = fields[0] if fields else _main_field_token(expression)
    variants: List[Dict[str, str]] = []
    inner = _strip_single_wrapper(expression, "abs")
    if inner and _balanced_parentheses(inner):
        variants.append(
            _variant(
                inner,
                "remove_abs_wrapper",
                "Reduce absolute-value distortion while preserving the same inner signal.",
            )
        )
        variants.append(
            _variant(
                f"rank({inner})",
                "rank_normalization_after_abs_removal",
                "Normalize the de-absorbed signal to reduce scale and concentration risk.",
            )
        )
        variants.append(
            _variant(
                f"zscore({inner})",
                "zscore_normalization_after_abs_removal",
                "Standardize the de-absorbed signal without changing the field family.",
            )
        )
        variants.append(
            _variant(
                f"ts_mean({inner}, 5)",
                "short_smoothing_after_abs_removal",
                "Smooth the de-absorbed signal over a short window.",
            )
        )
    for adjusted, label in _lookback_adjustments(expression):
        variants.append(
            _variant(
                adjusted,
                label,
                "Test a small lookback adjustment while preserving operator structure.",
            )
        )
    if main_field:
        first_window = _first_lookback(expression) or 20
        if "ts_rank" in _operators(expression):
            variants.append(
                _variant(
                    f"ts_zscore({main_field}, {first_window})",
                    "ts_zscore_rank_alternative",
                    "Compare rank-style signal with a nearby time-series z-score normalization.",
                )
            )
        if "ts_min" in _operators(expression):
            variants.append(
                _variant(
                    f"ts_mean({main_field}, 10)",
                    "mean_smoothing_min_alternative",
                    "Replace extremum sensitivity with simple level smoothing.",
                )
            )
        if "ts_zscore" in _operators(expression):
            variants.append(
                _variant(
                    f"rank(ts_zscore({main_field}, {first_window}))",
                    "rank_wrapper_on_ts_zscore",
                    "Add cross-sectional ranking to reduce raw z-score scale risk.",
                )
            )
    if not expression.startswith("rank("):
        variants.append(
            _variant(
                f"rank({expression})",
                "rank_wrapper",
                "Normalize output cross-sectionally to reduce concentration and scale risk.",
            )
        )
    if not expression.startswith("zscore(") and "ts_zscore" not in _operators(expression):
        variants.append(
            _variant(
                f"zscore({expression})",
                "zscore_wrapper",
                "Standardize output while preserving the main signal.",
            )
        )
    variants.append(
        _variant(
            f"ts_mean({expression}, 5)",
            "short_smoothing",
            "Apply short smoothing to reduce noisy turnover and weak fitness.",
        )
    )
    variants.append(
        _variant(
            f"ts_mean({expression}, 10)",
            "medium_smoothing",
            "Apply moderate smoothing to improve stability before simulation review.",
        )
    )
    deduped: List[Dict[str, str]] = []
    seen: set[str] = set()
    for item in variants:
        if item["expression"] == expression or item["expression"] in seen:
            continue
        seen.add(item["expression"])
        deduped.append(item)
    return deduped


def _variant(expression: str, variant_type: str, expected_effect: str) -> Dict[str, str]:
    return {
        "expression": _clean_expression(expression),
        "variant_type": variant_type,
        "expected_effect": expected_effect,
    }


def _variant_risk_warning(
    candidate: Dict[str, Any],
    variant: Dict[str, str],
    policy: Dict[str, Any],
    rejected_alpha_ids: set[str],
) -> str:
    warnings: List[str] = ["planned_only; validate syntax and safety before any simulation"]
    risk_score = _number(candidate.get("risk_score"))
    policy_gate = policy.get("quality_gate_recommendation") if isinstance(policy.get("quality_gate_recommendation"), dict) else {}
    max_risk = _number(policy_gate.get("maximum_risk_score_for_mutation"))
    if risk_score is not None and max_risk is not None and risk_score > max_risk:
        warnings.append("source risk_score exceeds policy preferred mutation threshold")
    labels = set(candidate.get("feedback_labels") or [])
    if labels:
        warnings.append(f"source feedback labels: {', '.join(sorted(labels))}")
    if candidate.get("alpha_id") in rejected_alpha_ids:
        warnings.append("source alpha had rejected settings evidence; do not settings-scale")
    if variant["variant_type"] in {"short_smoothing", "medium_smoothing", "short_smoothing_after_abs_removal"}:
        warnings.append("smoothing may reduce responsiveness and should be checked for turnover/activity")
    return "; ".join(warnings)


def _summary_risk_warnings(
    input_status: Dict[str, Dict[str, Any]],
    selected_candidates: Sequence[Dict[str, Any]],
    policy: Dict[str, Any],
) -> List[str]:
    warnings: List[str] = [
        "No API, submission, simulation, database, or runtime generation action was performed.",
        "Do not submit these planned variants directly.",
        "Simulation is required after independent syntax and safety validation.",
        "Do not recommend Step 12 from this plan alone.",
    ]
    for name, status in sorted(input_status.items()):
        if status.get("status") in {"missing", "empty", "malformed"}:
            warnings.append(f"{name} input is {status.get('status')}")
        if status.get("malformed_lines"):
            warnings.append(f"{name} skipped {status.get('malformed_lines')} malformed line(s)")
    if policy.get("delay_generation_integration"):
        warnings.append("Generation integration remains delayed by current policy.")
    high_risk = [str(item.get("alpha_id")) for item in selected_candidates if (_number(item.get("risk_score")) or 0.0) > 0.6]
    if high_risk:
        warnings.append(f"High-risk mutate-light seeds require extra review: {', '.join(sorted(high_risk))}")
    return _dedupe_sorted(warnings)


def _lookback_adjustments(expression: str) -> List[Tuple[str, str]]:
    adjustments = []
    for old, new_values in ((5, [10]), (10, [20]), (20, [10, 30])):
        for new in new_values:
            adjusted = _replace_first_window(expression, old, new)
            if adjusted != expression:
                adjustments.append((adjusted, f"lookback_{old}_to_{new}"))
    return adjustments


def _replace_first_window(expression: str, old: int, new: int) -> str:
    pattern = re.compile(rf",\s*{old}\s*\)")
    return pattern.sub(f", {new})", expression, count=1)


def _malformed_call_reason(expression: str) -> Optional[str]:
    for operator, args_text in _function_calls(expression):
        args = _split_top_level_args(args_text)
        if operator in UNARY_OPERATORS and len(args) != 1:
            return f"malformed_expression:{operator}"
        if operator in BINARY_OPERATORS and len(args) < 2:
            return f"malformed_expression:{operator}"
        if operator in WINDOW_OPERATORS and len(args) != 2:
            return f"malformed_expression:{operator}"
    return None


def _function_calls(expression: str) -> List[Tuple[str, str]]:
    calls: List[Tuple[str, str]] = []
    for match in OPERATOR_RE.finditer(expression):
        operator = match.group(1)
        open_index = expression.find("(", match.start())
        close_index = _matching_paren_index(expression, open_index)
        if close_index is None:
            continue
        calls.append((operator, expression[open_index + 1 : close_index]))
    return calls


def _split_top_level_args(args_text: str) -> List[str]:
    args: List[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(args_text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            args.append(args_text[start:index].strip())
            start = index + 1
    tail = args_text[start:].strip()
    if tail:
        args.append(tail)
    return args


def _matching_paren_index(text: str, open_index: int) -> Optional[int]:
    if open_index < 0 or open_index >= len(text) or text[open_index] != "(":
        return None
    depth = 0
    for index in range(open_index, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _strip_single_wrapper(expression: str, wrapper: str) -> Optional[str]:
    prefix = f"{wrapper}("
    if not expression.startswith(prefix) or not expression.endswith(")"):
        return None
    close_index = _matching_paren_index(expression, len(wrapper))
    if close_index != len(expression) - 1:
        return None
    return expression[len(prefix) : -1].strip()


def _balanced_parentheses(expression: str) -> bool:
    depth = 0
    for char in expression:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _operators(expression: str) -> List[str]:
    return [match.group(1) for match in OPERATOR_RE.finditer(expression)]


def _forbidden_operator_name(operator: str) -> Optional[str]:
    lowered = operator.lower()
    if lowered in FORBIDDEN_OPERATOR_EXACT:
        return lowered
    for prefix in FORBIDDEN_OPERATOR_PREFIXES:
        if lowered.startswith(prefix):
            return f"{prefix}*"
    return None


def _main_field_token(expression: str) -> Optional[str]:
    for token in TOKEN_RE.findall(expression):
        lowered = token.lower()
        if lowered in BUILTIN_TOKENS:
            continue
        if re.fullmatch(r"\d+", token):
            continue
        return token
    return None


def _first_lookback(expression: str) -> Optional[int]:
    match = re.search(r",\s*(\d+)\s*\)", expression)
    if not match:
        return None
    return int(match.group(1))


def _clean_expression(expression: str) -> str:
    return re.sub(r"\s+", " ", expression.strip())


def _invalid_fields(*payloads: Any) -> List[str]:
    fields = set(FORBIDDEN_FIELD_DEFAULTS)
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        for item in _safe_list(payload.get("invalid_fields") or payload.get("invalid_fields_found")):
            if isinstance(item, dict) and item.get("field"):
                fields.add(str(item["field"]))
            elif item:
                fields.add(str(item))
        recs = payload.get("generation_policy_recommendations")
        if isinstance(recs, dict):
            fields.update(str(item) for item in _safe_list(recs.get("avoid_invalid_fields")) if item)
        quality_gate = payload.get("quality_gate_recommendation")
        if isinstance(quality_gate, dict):
            fields.update(str(item) for item in _safe_list(quality_gate.get("avoid_invalid_fields")) if item)
    return sorted(fields)


def _settings_rejected_alpha_ids(settings_evidence: Dict[str, Any]) -> set[str]:
    rejected: set[str] = set()
    for key in ("variants_to_reject", "rejected_variants", "reject_candidates"):
        for item in _safe_list(settings_evidence.get(key)):
            if isinstance(item, dict) and item.get("alpha_id"):
                rejected.add(str(item["alpha_id"]))
    return rejected


def _index_by_alpha(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for record in records:
        alpha_id = record.get("alpha_id") or record.get("seed_key")
        if alpha_id:
            index[str(alpha_id)] = record
    return index


def _feedback_index(records: Sequence[Dict[str, Any]]) -> Dict[str, List[str]]:
    index: Dict[str, List[str]] = defaultdict(list)
    for record in records:
        alpha_id = record.get("alpha_id") or record.get("seed_key")
        label = record.get("failure_label") or record.get("feedback_label")
        if alpha_id and label:
            index[str(alpha_id)].append(str(label))
    return {key: _dedupe_sorted(value) for key, value in index.items()}


def _family_memory_index(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for record in records:
        key = record.get("structure_family_key") or record.get("family_key")
        if key:
            index[str(key)] = record
    return index


def _rarity_counts(records: Sequence[Dict[str, Any]], key: str) -> Dict[str, int]:
    return _counter(record.get(key) for record in records)


def _operator_rarity(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for record in records:
        operators = record.get("operators")
        if not isinstance(operators, list):
            operators = _operators(str(record.get("expression") or record.get("template") or ""))
        for operator in operators:
            if operator:
                counter[str(operator)] += 1
    return {key: counter[key] for key in sorted(counter)}


def _input_files_read(input_status: Dict[str, Dict[str, Any]]) -> List[str]:
    return [
        str(status["path"])
        for _, status in sorted(input_status.items())
        if status.get("status") in {"ok", "empty"}
    ]


def _first_number(*records_and_key: Any) -> Optional[float]:
    *records, key = records_and_key
    for record in records:
        if not isinstance(record, dict):
            continue
        value = _number(record.get(key))
        if value is not None:
            return value
    return None


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _counter(values: Iterable[Any]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for value in values:
        if value in (None, ""):
            continue
        counter[str(value)] += 1
    return {key: counter[key] for key in sorted(counter)}


def _safe_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _dedupe_sorted(values: Iterable[Any]) -> List[str]:
    return sorted({str(value) for value in values if value not in (None, "")})


if __name__ == "__main__":
    raise SystemExit(main())
