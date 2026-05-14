"""Build sidecar correlation proxy and seed diversity recommendations.

This report uses structural heuristics only. It does not use real alpha return
series and must not be treated as true self-correlation.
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
REPORT_VERSION = "correlation_proxy_seed_diversity_v1"

DEFAULTS = {
    "elite_pool": ROOT / "generation_two" / "memory" / "elite_seed_pool.jsonl",
    "family_memory": ROOT / "generation_two" / "memory" / "family_memory.jsonl",
    "quality": ROOT / "generation_two" / "memory" / "ra_quality_scores.jsonl",
    "feedback": ROOT / "generation_two" / "memory" / "failure_feedback.jsonl",
    "settings_evidence": ROOT / "generation_two" / "memory" / "settings_variant_evidence.json",
    "research_report": ROOT / "generation_two" / "reports" / "research_state_report.json",
    "out_json": ROOT / "generation_two" / "reports" / "correlation_proxy_report.json",
    "out_md": ROOT / "generation_two" / "reports" / "correlation_proxy_summary.md",
    "recommendations_out": ROOT / "generation_two" / "memory" / "seed_diversity_recommendations.jsonl",
}

OPERATOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
BUILTIN_TOKENS = {
    "abs",
    "add",
    "and",
    "divide",
    "greater",
    "if_else",
    "less",
    "log",
    "max",
    "min",
    "multiply",
    "normalize",
    "or",
    "rank",
    "scale",
    "sqrt",
    "subtract",
    "ts_arg_max",
    "ts_arg_min",
    "ts_corr",
    "ts_covariance",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_regression",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
    "winsorize",
    "zscore",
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


def build_correlation_proxy_report(
    *,
    paths: Dict[str, str | Path],
    seed: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    elite_records, elite_status = safe_read_jsonl(paths["elite_pool"])
    family_records, family_status = safe_read_jsonl(paths["family_memory"])
    quality_records, quality_status = safe_read_jsonl(paths["quality"])
    feedback_records, feedback_status = safe_read_jsonl(paths["feedback"])
    settings_payload, settings_status = safe_read_json(paths["settings_evidence"])
    research_payload, research_status = safe_read_json(paths["research_report"])

    input_status = {
        "elite_pool": elite_status,
        "family_memory": family_status,
        "quality": quality_status,
        "feedback": feedback_status,
        "settings_evidence": settings_status,
        "research_report": research_status,
    }
    settings_evidence = settings_payload if isinstance(settings_payload, dict) else {}
    research_report = research_payload if isinstance(research_payload, dict) else {}
    quality_index = _quality_index(quality_records)
    feedback_index = _feedback_index(feedback_records)
    family_memory = _family_memory_index(family_records)
    invalid_fields = _invalid_fields(settings_evidence, research_report)
    rejected_alpha_ids = _settings_rejected_alpha_ids(settings_evidence)
    rejected_patterns = _settings_rejected_patterns(settings_evidence)

    seeds = [
        _build_seed_record(
            record,
            quality_index=quality_index,
            feedback_index=feedback_index,
            family_memory=family_memory,
            invalid_fields=invalid_fields,
            rejected_alpha_ids=rejected_alpha_ids,
        )
        for record in sorted(elite_records, key=_source_sort_key)
    ]
    seeds = [seed_record for seed_record in seeds if seed_record["seed_key"]]

    pairs = _pairwise_similarities(seeds, rejected_alpha_ids)
    duplicate_pairs = [pair for pair in pairs if pair["classification"] == "exact_duplicate"]
    near_pairs = [pair for pair in pairs if pair["classification"] == "near_duplicate"]
    duplicate_losers = _duplicate_losers(duplicate_pairs)
    near_losers = _near_duplicate_losers(near_pairs)

    recommendations = _build_recommendations(
        seeds,
        duplicate_losers=duplicate_losers,
        near_losers=near_losers,
        rejected_alpha_ids=rejected_alpha_ids,
    )
    clusters = _build_clusters(seeds, duplicate_pairs, near_pairs, recommendations)
    diversity = _diversity_summary(seeds, clusters)
    keep_candidates = [item for item in recommendations if item["recommendation"] == "keep_core_seed"]
    reject_candidates = [item for item in recommendations if item["recommendation"].startswith("reject_")]
    diversity_sufficient = _diversity_sufficient(seeds, diversity, near_pairs)

    report = {
        "generated_at": generated_at(seed),
        "report_version": REPORT_VERSION,
        "input_file_status": input_status,
        "input_files_read": _input_files_read(input_status),
        "total_seeds_analyzed": len(seeds),
        "duplicate_count": len(duplicate_pairs),
        "near_duplicate_count": len(near_pairs),
        "cluster_summaries": clusters,
        "top_keep_core_seed_candidates": _top_recommendations(keep_candidates),
        "reject_candidates": _top_recommendations(reject_candidates),
        "invalid_fields_found": sorted(invalid_fields),
        "family_diversity_distribution": _counter(seed_record["primary_field_family"] for seed_record in seeds),
        "operator_diversity_distribution": _operator_distribution(seeds),
        "settings_evidence_summary": {
            "experiment_status": settings_evidence.get("experiment_status"),
            "overall_verdict": settings_evidence.get("overall_verdict"),
            "improved_ratio": _number(settings_evidence.get("improved_ratio_completed")),
            "rejected_patterns_count": len(rejected_patterns),
            "rejected_alpha_ids": sorted(rejected_alpha_ids),
            "scale_settings_variants": bool(
                _safe_dict(settings_evidence.get("generation_policy_recommendations")).get("scale_settings_variants")
            ),
        },
        "seed_records": seeds,
        "similarity_pairs": pairs,
        "seed_diversity_recommendations": recommendations,
        "diversity_sufficient": diversity_sufficient,
        "risk_warnings": _risk_warnings(input_status, settings_evidence, invalid_fields),
        "recommended_next_action": _recommended_next_action(diversity_sufficient, keep_candidates, near_pairs),
        "notes": [
            "Correlation proxy uses structural similarity only; it is not real self-correlation.",
            "No API, submission, simulation, database, or runtime generation action was performed.",
            "Do not recommend Step 12 from this report alone.",
        ],
    }
    return report, recommendations


def render_markdown(report: Dict[str, Any]) -> str:
    keep = report.get("top_keep_core_seed_candidates") or []
    reject = report.get("reject_candidates") or []
    invalid_fields = report.get("invalid_fields_found") or []
    verdict = "diverse_enough_for_analysis" if report.get("diversity_sufficient") else "seed_pool_needs_diversity_improvement"
    lines = [
        "# Correlation Proxy and Seed Diversity Summary",
        "",
        "## Executive Verdict",
        "",
        f"- verdict: {verdict}",
        f"- total_seeds_analyzed: {report.get('total_seeds_analyzed', 0)}",
        f"- duplicate_count: {report.get('duplicate_count', 0)}",
        f"- near_duplicate_count: {report.get('near_duplicate_count', 0)}",
        f"- current_seed_pool_diverse_enough: {'yes' if report.get('diversity_sufficient') else 'no'}",
        f"- recommended_next_action: {report.get('recommended_next_action')}",
        "- This is a structural proxy, not real self-correlation.",
        "",
        "## Duplicated / Near-Duplicated Seed Problem",
        "",
        f"- exact_duplicate_pairs: {report.get('duplicate_count', 0)}",
        f"- near_duplicate_pairs: {report.get('near_duplicate_count', 0)}",
        "",
        "## Best Seeds To Keep",
        "",
    ]
    lines.extend(_recommendation_lines(keep))
    lines.extend(["", "## Seeds To Reject", ""])
    lines.extend(_recommendation_lines(reject))
    lines.extend(["", "## Invalid Fields", ""])
    if invalid_fields:
        lines.extend(f"- {field}" for field in invalid_fields)
    else:
        lines.append("- None.")
    lines.extend(["", "## Family Diversity Distribution", ""])
    lines.extend(_counter_lines(report.get("family_diversity_distribution")))
    lines.extend(["", "## Operator Diversity Distribution", ""])
    lines.extend(_counter_lines(report.get("operator_diversity_distribution")))
    lines.extend(["", "## Risk Warnings", ""])
    lines.extend(f"- {warning}" for warning in report.get("risk_warnings", []))
    lines.append("")
    return "\n".join(lines)


def write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    lines = [json.dumps(record, sort_keys=True) for record in records]
    tmp_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build structural correlation proxy and seed diversity report.")
    parser.add_argument("--elite-pool", default=str(DEFAULTS["elite_pool"]))
    parser.add_argument("--family-memory", default=str(DEFAULTS["family_memory"]))
    parser.add_argument("--quality", default=str(DEFAULTS["quality"]))
    parser.add_argument("--feedback", default=str(DEFAULTS["feedback"]))
    parser.add_argument("--settings-evidence", default=str(DEFAULTS["settings_evidence"]))
    parser.add_argument("--research-report", default=str(DEFAULTS["research_report"]))
    parser.add_argument("--out-json", default=str(DEFAULTS["out_json"]))
    parser.add_argument("--out-md", default=str(DEFAULTS["out_md"]))
    parser.add_argument("--recommendations-out", default=str(DEFAULTS["recommendations_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    paths = {
        "elite_pool": args.elite_pool,
        "family_memory": args.family_memory,
        "quality": args.quality,
        "feedback": args.feedback,
        "settings_evidence": args.settings_evidence,
        "research_report": args.research_report,
    }
    report, recommendations = build_correlation_proxy_report(paths=paths, seed=args.seed)
    write_json(args.out_json, report)
    write_text(args.out_md, render_markdown(report))
    write_jsonl(args.recommendations_out, recommendations)
    print(f"Correlation proxy report written: {args.out_json}")
    print(f"Correlation proxy summary written: {args.out_md}")
    print(f"Seed diversity recommendations written: {args.recommendations_out}")
    print(f"Total seeds analyzed: {report['total_seeds_analyzed']}")
    print(f"Duplicate pairs: {report['duplicate_count']}")
    print(f"Near duplicate pairs: {report['near_duplicate_count']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _build_seed_record(
    record: Dict[str, Any],
    *,
    quality_index: Dict[str, Dict[str, Any]],
    feedback_index: Dict[str, List[str]],
    family_memory: Dict[str, Dict[str, Any]],
    invalid_fields: set[str],
    rejected_alpha_ids: set[str],
) -> Dict[str, Any]:
    expression = str(record.get("expression") or record.get("template") or "").strip()
    alpha_id = str(record.get("alpha_id") or "")
    normalized = _normalize_expression(expression)
    quality_record = _lookup_quality(record, normalized, quality_index)
    fields = _field_tokens(record, expression)
    operators = _operator_tokens(record, expression)
    structure_family_key = str(record.get("structure_family_key") or "")
    primary_family = str(record.get("primary_field_family") or record.get("field_family") or "unknown")
    settings = _settings_fingerprint(record)
    feedback_labels = _feedback_labels(record, quality_record, feedback_index, alpha_id, normalized)
    family_record = family_memory.get(structure_family_key, {})
    quality_score = _first_number("quality_score", record, quality_record)
    risk_score = _first_number("risk_score", record, quality_record)
    sharpe = _first_number("sharpe", record, quality_record)
    fitness = _first_number("fitness", record, quality_record)
    return {
        "seed_key": alpha_id or normalized or str(record.get("source_row_id") or ""),
        "source_row_id": record.get("source_row_id") or quality_record.get("source_row_id"),
        "alpha_id": alpha_id or None,
        "expression": expression or None,
        "normalized_expression": normalized,
        "structure_family_key": structure_family_key or None,
        "primary_field_family": primary_family,
        "operator_fingerprint": operators,
        "field_tokens": fields,
        "main_field_token": fields[0] if fields else None,
        "settings_fingerprint": settings,
        "quality_score": quality_score,
        "risk_score": risk_score,
        "sharpe": sharpe,
        "fitness": fitness,
        "feedback_labels": feedback_labels,
        "family_memory_recommendation": family_record.get("recommendation"),
        "family_memory_avg_sharpe": _number(family_record.get("avg_sharpe")),
        "contains_invalid_field": any(field in invalid_fields for field in fields),
        "invalid_fields": sorted(field for field in fields if field in invalid_fields),
        "has_rejected_settings_evidence": alpha_id in rejected_alpha_ids if alpha_id else False,
    }


def _pairwise_similarities(seeds: Sequence[Dict[str, Any]], rejected_alpha_ids: set[str]) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    for i, left in enumerate(seeds):
        for right in seeds[i + 1 :]:
            pair = _similarity_pair(left, right, rejected_alpha_ids)
            if pair["classification"] != "low_similarity":
                pairs.append(pair)
    return sorted(pairs, key=lambda item: (-item["similarity_score"], item["left_seed_key"], item["right_seed_key"]))


def _similarity_pair(left: Dict[str, Any], right: Dict[str, Any], rejected_alpha_ids: set[str]) -> Dict[str, Any]:
    reasons: List[str] = []
    score = 0.0
    if left.get("normalized_expression") and left.get("normalized_expression") == right.get("normalized_expression"):
        score = 1.0
        reasons.append("same_normalized_expression")
    else:
        if left.get("structure_family_key") and left.get("structure_family_key") == right.get("structure_family_key"):
            score += 0.45
            reasons.append("same_structure_family_key")
        if _known_family(left.get("primary_field_family")) and left.get("primary_field_family") == right.get("primary_field_family"):
            score += 0.18
            reasons.append("same_primary_field_family")
        if left.get("main_field_token") and left.get("main_field_token") == right.get("main_field_token"):
            score += 0.25
            reasons.append("same_main_field_token")
        op_overlap = _jaccard(left.get("operator_fingerprint") or [], right.get("operator_fingerprint") or [])
        if op_overlap:
            score += 0.20 * op_overlap
            reasons.append(f"operator_overlap={round(op_overlap, 3)}")
        if left.get("settings_fingerprint") and left.get("settings_fingerprint") == right.get("settings_fingerprint"):
            score += 0.05
            reasons.append("same_settings_fingerprint")
        left_rejected = bool(left.get("alpha_id") and left["alpha_id"] in rejected_alpha_ids)
        right_rejected = bool(right.get("alpha_id") and right["alpha_id"] in rejected_alpha_ids)
        if left_rejected and right_rejected:
            score += 0.05
            reasons.append("both_from_rejected_settings_evidence")
    score = round(min(score, 1.0), 6)
    classification = "low_similarity"
    if score >= 1.0:
        classification = "exact_duplicate"
    elif score >= 0.55:
        classification = "near_duplicate"
    return {
        "left_seed_key": left["seed_key"],
        "right_seed_key": right["seed_key"],
        "left_alpha_id": left.get("alpha_id"),
        "right_alpha_id": right.get("alpha_id"),
        "similarity_score": score,
        "classification": classification,
        "reasons": reasons,
        "left_selection_score": _selection_score(left),
        "right_selection_score": _selection_score(right),
    }


def _build_recommendations(
    seeds: Sequence[Dict[str, Any]],
    *,
    duplicate_losers: set[str],
    near_losers: set[str],
    rejected_alpha_ids: set[str],
) -> List[Dict[str, Any]]:
    recommendations = []
    for seed in sorted(seeds, key=lambda item: item["seed_key"]):
        action = _recommendation_for_seed(seed, duplicate_losers, near_losers, rejected_alpha_ids)
        recommendations.append(
            {
                "seed_key": seed["seed_key"],
                "alpha_id": seed.get("alpha_id"),
                "source_row_id": seed.get("source_row_id"),
                "recommendation": action,
                "quality_score": seed.get("quality_score"),
                "risk_score": seed.get("risk_score"),
                "sharpe": seed.get("sharpe"),
                "fitness": seed.get("fitness"),
                "primary_field_family": seed.get("primary_field_family"),
                "structure_family_key": seed.get("structure_family_key"),
                "invalid_fields": seed.get("invalid_fields") or [],
                "feedback_labels": seed.get("feedback_labels") or [],
                "settings_scale_allowed": False if action == "avoid_settings_scale" or seed.get("has_rejected_settings_evidence") else None,
                "reasons": _recommendation_reasons(seed, action),
            }
        )
    return recommendations


def _recommendation_for_seed(
    seed: Dict[str, Any],
    duplicate_losers: set[str],
    near_losers: set[str],
    rejected_alpha_ids: set[str],
) -> str:
    seed_key = str(seed["seed_key"])
    if seed.get("contains_invalid_field"):
        return "reject_invalid_field"
    if seed_key in duplicate_losers or seed_key in near_losers:
        return "reject_duplicate"
    if _weak_seed(seed):
        return "reject_weak"
    if seed.get("alpha_id") in rejected_alpha_ids:
        return "avoid_settings_scale"
    quality = _number(seed.get("quality_score")) or 0.0
    sharpe = _number(seed.get("sharpe")) or 0.0
    risk = _number(seed.get("risk_score")) or 0.0
    if quality >= 0.55 and sharpe >= 0.5 and risk <= 0.75:
        return "keep_core_seed"
    if quality >= 0.40 or sharpe >= 0.40:
        return "mutate_light"
    return "observe_only"


def _build_clusters(
    seeds: Sequence[Dict[str, Any]],
    duplicate_pairs: Sequence[Dict[str, Any]],
    near_pairs: Sequence[Dict[str, Any]],
    recommendations: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    recommendation_by_seed = {item["seed_key"]: item["recommendation"] for item in recommendations}
    return {
        "exact_duplicates": _pair_clusters(duplicate_pairs),
        "near_duplicates": _pair_clusters(near_pairs),
        "same_family_clusters": _group_clusters(seeds, "structure_family_key"),
        "field_family_clusters": _group_clusters(seeds, "primary_field_family"),
        "operator_similarity_clusters": _group_clusters(seeds, "operator_fingerprint"),
        "weak_or_rejected_clusters": _weak_or_rejected_clusters(seeds, recommendation_by_seed),
    }


def _diversity_summary(seeds: Sequence[Dict[str, Any]], clusters: Dict[str, Any]) -> Dict[str, Any]:
    structure_count = len({seed.get("structure_family_key") for seed in seeds if seed.get("structure_family_key")})
    field_family_count = len({seed.get("primary_field_family") for seed in seeds if seed.get("primary_field_family")})
    operator_fingerprint_count = len({tuple(seed.get("operator_fingerprint") or []) for seed in seeds})
    return {
        "structure_family_count": structure_count,
        "field_family_count": field_family_count,
        "operator_fingerprint_count": operator_fingerprint_count,
        "same_family_cluster_count": len(clusters.get("same_family_clusters") or []),
        "field_family_cluster_count": len(clusters.get("field_family_clusters") or []),
    }


def _diversity_sufficient(seeds: Sequence[Dict[str, Any]], diversity: Dict[str, Any], near_pairs: Sequence[Dict[str, Any]]) -> bool:
    total = len(seeds)
    if total < 10:
        return False
    if diversity["structure_family_count"] < max(5, total * 0.5):
        return False
    if diversity["field_family_count"] < 4:
        return False
    if len(near_pairs) > total:
        return False
    return True


def _recommended_next_action(
    diversity_sufficient: bool,
    keep_candidates: Sequence[Dict[str, Any]],
    near_pairs: Sequence[Dict[str, Any]],
) -> str:
    if not keep_candidates:
        return "seed_quality_improvement"
    if not diversity_sufficient:
        return "seed_quality_improvement"
    if near_pairs:
        return "ab_pair_redesign_with_diversity_constraints"
    return "correlation_proxy_review_then_seed_quality_improvement"


def _duplicate_losers(pairs: Sequence[Dict[str, Any]]) -> set[str]:
    return _losers_from_pairs(pairs)


def _near_duplicate_losers(pairs: Sequence[Dict[str, Any]]) -> set[str]:
    return _losers_from_pairs([pair for pair in pairs if pair.get("similarity_score", 0) >= 0.80])


def _losers_from_pairs(pairs: Sequence[Dict[str, Any]]) -> set[str]:
    losers: set[str] = set()
    for pair in pairs:
        left = str(pair["left_seed_key"])
        right = str(pair["right_seed_key"])
        winner = min(left, right)
        if pair.get("left_selection_score") is not None and pair.get("right_selection_score") is not None:
            winner = left if tuple(pair["left_selection_score"]) >= tuple(pair["right_selection_score"]) else right
        losers.add(right if winner == left else left)
    return losers


def _top_recommendations(items: Sequence[Dict[str, Any]], limit: int = 20) -> List[Dict[str, Any]]:
    ranked = sorted(
        items,
        key=lambda item: (
            -(_number(item.get("quality_score")) or 0.0),
            -(_number(item.get("sharpe")) or 0.0),
            str(item.get("alpha_id") or item.get("seed_key") or ""),
        ),
    )
    return list(ranked[:limit])


def _quality_index(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for record in records:
        keys = [
            str(record.get("alpha_id") or ""),
            _normalize_expression(str(record.get("expression") or record.get("template") or "")),
            str(record.get("source_row_id") or ""),
        ]
        for key in keys:
            if key and key not in index:
                index[key] = record
    return index


def _feedback_index(records: Sequence[Dict[str, Any]]) -> Dict[str, List[str]]:
    index: Dict[str, set[str]] = defaultdict(set)
    for record in records:
        label = record.get("failure_label") or record.get("label")
        if not label:
            continue
        keys = [
            str(record.get("alpha_id") or ""),
            _normalize_expression(str(record.get("expression") or record.get("template") or "")),
            str(record.get("source_row_id") or ""),
        ]
        for key in keys:
            if key:
                index[key].add(str(label))
    return {key: sorted(values) for key, values in index.items()}


def _family_memory_index(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(record.get("structure_family_key") or record.get("family_key")): record for record in records if record.get("structure_family_key") or record.get("family_key")}


def _lookup_quality(record: Dict[str, Any], normalized: str, quality_index: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    for key in [str(record.get("alpha_id") or ""), normalized, str(record.get("source_row_id") or "")]:
        if key and key in quality_index:
            return quality_index[key]
    return {}


def _feedback_labels(
    record: Dict[str, Any],
    quality_record: Dict[str, Any],
    feedback_index: Dict[str, List[str]],
    alpha_id: str,
    normalized: str,
) -> List[str]:
    labels: List[str] = []
    labels.extend(str(label) for label in _safe_list(record.get("feedback_labels")) if label)
    labels.extend(str(label) for label in _safe_list(quality_record.get("feedback_labels")) if label)
    for key in [alpha_id, normalized, str(record.get("source_row_id") or ""), str(quality_record.get("source_row_id") or "")]:
        labels.extend(feedback_index.get(key, []))
    return sorted(set(labels))


def _invalid_fields(settings_evidence: Dict[str, Any], research_report: Dict[str, Any]) -> set[str]:
    fields: set[str] = set()
    sources = [
        settings_evidence.get("invalid_fields"),
        _safe_dict(settings_evidence.get("generation_policy_recommendations")).get("avoid_invalid_fields"),
        _safe_dict(research_report.get("settings_variant_evidence_summary")).get("invalid_fields"),
    ]
    for source in sources:
        for item in _safe_list(source):
            if isinstance(item, dict) and item.get("field"):
                fields.add(str(item["field"]))
            elif item:
                fields.add(str(item))
    return fields


def _settings_rejected_alpha_ids(settings_evidence: Dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for item in _safe_list(settings_evidence.get("variants_to_reject")):
        if isinstance(item, dict) and item.get("alpha_id"):
            ids.add(str(item["alpha_id"]))
    return ids


def _settings_rejected_patterns(settings_evidence: Dict[str, Any]) -> List[str]:
    patterns = []
    for item in _safe_list(settings_evidence.get("reject_patterns") or settings_evidence.get("harmful_settings_patterns")):
        if isinstance(item, dict) and item.get("settings_pattern"):
            patterns.append(str(item["settings_pattern"]))
    return sorted(set(patterns))


def _field_tokens(record: Dict[str, Any], expression: str) -> List[str]:
    raw_fields = record.get("fields")
    if isinstance(raw_fields, list):
        return sorted({str(field).strip().lower() for field in raw_fields if field})
    tokens = []
    operators = set(_operator_tokens(record, expression))
    for token in TOKEN_RE.findall(expression):
        lowered = token.lower()
        if lowered in operators or lowered in BUILTIN_TOKENS:
            continue
        if "_" in lowered or lowered in {"close", "open", "high", "low", "volume", "vwap", "returns"}:
            tokens.append(lowered)
    return sorted(set(tokens))


def _operator_tokens(record: Dict[str, Any], expression: str) -> List[str]:
    raw_ops = record.get("operators")
    if isinstance(raw_ops, list):
        return sorted({str(operator).strip() for operator in raw_ops if operator})
    return sorted(set(OPERATOR_RE.findall(expression)))


def _settings_fingerprint(record: Dict[str, Any]) -> Optional[str]:
    settings = record.get("settings") or record.get("current_settings") or record.get("proposed_settings")
    if isinstance(settings, dict) and settings:
        return ";".join(f"{key}={settings[key]}" for key in sorted(settings))
    parts = []
    for key in ("region", "universe", "neutralization", "decay", "truncation", "pasteurization"):
        if record.get(key) not in (None, ""):
            parts.append(f"{key}={record[key]}")
    return ";".join(parts) if parts else None


def _recommendation_reasons(seed: Dict[str, Any], action: str) -> List[str]:
    reasons = []
    if seed.get("invalid_fields"):
        reasons.append(f"contains invalid field(s): {', '.join(seed['invalid_fields'])}")
    if seed.get("has_rejected_settings_evidence"):
        reasons.append("settings variant evidence rejected or mixed this alpha; do not settings-scale")
    if seed.get("feedback_labels"):
        reasons.append(f"feedback labels: {', '.join(seed['feedback_labels'])}")
    family_recommendation = seed.get("family_memory_recommendation")
    if family_recommendation:
        reasons.append(f"family memory: {family_recommendation}")
    if action == "keep_core_seed":
        reasons.append("highest-quality structurally useful seed")
    elif action == "reject_duplicate":
        reasons.append("duplicate or near-duplicate loser by quality/Sharpe ranking")
    elif action == "reject_weak":
        reasons.append("weak quality, Sharpe, or family-memory evidence")
    elif action == "mutate_light":
        reasons.append("usable seed but not strong enough for core-only promotion")
    elif action == "observe_only":
        reasons.append("limited evidence; observe before mutation")
    return sorted(set(reasons))


def _weak_seed(seed: Dict[str, Any]) -> bool:
    quality = _number(seed.get("quality_score"))
    sharpe = _number(seed.get("sharpe"))
    avg_family_sharpe = _number(seed.get("family_memory_avg_sharpe"))
    family_recommendation = str(seed.get("family_memory_recommendation") or "").lower()
    if "reject" in family_recommendation:
        return True
    if avg_family_sharpe is not None and avg_family_sharpe < 0:
        return True
    if quality is not None and quality < 0.20:
        return True
    if sharpe is not None and sharpe < 0:
        return True
    return False


def _group_clusters(seeds: Sequence[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for seed in seeds:
        raw = seed.get(key)
        if isinstance(raw, list):
            value = ",".join(raw)
        else:
            value = str(raw or "")
        if value and value != "unknown":
            groups[value].append(seed)
    clusters = []
    for value, items in sorted(groups.items()):
        if len(items) < 2:
            continue
        clusters.append(
            {
                "cluster_key": value,
                "seed_count": len(items),
                "alpha_ids": sorted(str(item.get("alpha_id") or item["seed_key"]) for item in items),
                "best_seed": _best_seed(items)["seed_key"],
            }
        )
    return clusters


def _pair_clusters(pairs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "left_seed_key": pair["left_seed_key"],
            "right_seed_key": pair["right_seed_key"],
            "left_alpha_id": pair.get("left_alpha_id"),
            "right_alpha_id": pair.get("right_alpha_id"),
            "similarity_score": pair["similarity_score"],
            "reasons": pair["reasons"],
        }
        for pair in pairs
    ]


def _weak_or_rejected_clusters(seeds: Sequence[Dict[str, Any]], recommendation_by_seed: Dict[str, str]) -> List[Dict[str, Any]]:
    groups: Dict[str, List[str]] = defaultdict(list)
    for seed in seeds:
        action = recommendation_by_seed.get(seed["seed_key"], "")
        if action.startswith("reject_") or action == "avoid_settings_scale":
            groups[action].append(str(seed.get("alpha_id") or seed["seed_key"]))
    return [{"cluster_key": key, "seed_count": len(values), "alpha_ids": sorted(values)} for key, values in sorted(groups.items())]


def _best_seed(seeds: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return sorted(
        seeds,
        key=lambda item: (
            -(_number(item.get("quality_score")) or 0.0),
            -(_number(item.get("sharpe")) or 0.0),
            str(item.get("alpha_id") or item["seed_key"]),
        ),
    )[0]


def _risk_warnings(input_status: Dict[str, Dict[str, Any]], settings_evidence: Dict[str, Any], invalid_fields: set[str]) -> List[str]:
    warnings: List[str] = []
    for name, status in sorted(input_status.items()):
        if status.get("status") in {"missing", "empty", "malformed"}:
            warnings.append(f"{name} is {status['status']}")
        if status.get("malformed_lines"):
            warnings.append(f"{name} skipped {status['malformed_lines']} malformed JSONL line(s)")
    if invalid_fields:
        warnings.append(f"Invalid fields found in settings evidence: {', '.join(sorted(invalid_fields))}")
    if settings_evidence.get("experiment_status") == "weak":
        warnings.append("Settings variant experiment was weak; do not scale settings variants")
    warnings.append("Do not recommend Step 12 from this proxy report alone")
    warnings.append("Correlation proxy is structural only, not real PnL correlation")
    return sorted(set(warnings))


def _input_files_read(input_status: Dict[str, Dict[str, Any]]) -> List[str]:
    return [str(status["path"]) for _, status in sorted(input_status.items()) if status.get("status") in {"ok", "empty"}]


def _operator_distribution(seeds: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    values = []
    for seed in seeds:
        values.extend(seed.get("operator_fingerprint") or [])
    return _counter(values)


def _source_sort_key(record: Dict[str, Any]) -> Tuple[str, str, str]:
    return (str(record.get("alpha_id") or ""), str(record.get("source_row_id") or ""), str(record.get("expression") or record.get("template") or ""))


def _normalize_expression(expression: str) -> str:
    return re.sub(r"\s+", "", str(expression or "").lower())


def _known_family(value: Any) -> bool:
    text = str(value or "").strip().lower()
    return bool(text and text not in {"unknown", "none", "null"})


def _jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def _selection_score(seed: Dict[str, Any]) -> Tuple[float, float, float]:
    return (
        _number(seed.get("quality_score")) or 0.0,
        _number(seed.get("sharpe")) or 0.0,
        _number(seed.get("fitness")) or 0.0,
    )


def _first_number(key: str, *records: Dict[str, Any]) -> Optional[float]:
    for record in records:
        if key in record:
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


def _safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _counter(values: Iterable[Any]) -> Dict[str, int]:
    counter: Counter[str] = Counter(str(value) for value in values if value not in (None, ""))
    return {key: counter[key] for key in sorted(counter)}


def _recommendation_lines(items: Sequence[Dict[str, Any]]) -> List[str]:
    if not items:
        return ["- None."]
    return [
        f"- {item.get('alpha_id') or item.get('seed_key')}: action={item.get('recommendation')}, quality={item.get('quality_score')}, sharpe={item.get('sharpe')}"
        for item in items[:10]
    ]


def _counter_lines(counter: Any) -> List[str]:
    if not isinstance(counter, dict) or not counter:
        return ["- None."]
    return [f"- {key}: {counter[key]}" for key in sorted(counter)]


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


if __name__ == "__main__":
    raise SystemExit(main())
