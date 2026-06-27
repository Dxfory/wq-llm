"""P13 unified local field-family classifier for Template Lab artifacts."""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = "p13_v1"

DEFAULT_GLOBAL_RESULTS = Path("generation_two/memory/template_lab_global_results.csv")
DEFAULT_FIELD_LEADERBOARD = Path("generation_two/memory/template_lab_field_leaderboard.csv")
DEFAULT_TEMPLATE_LEADERBOARD = Path("generation_two/memory/template_lab_template_leaderboard.csv")
DEFAULT_TRANSFORM_LEADERBOARD = Path("generation_two/memory/template_lab_transform_leaderboard.csv")
DEFAULT_LLM_CONTEXT = Path("generation_two/memory/template_lab_llm_context.json")
DEFAULT_LLM_RECOMMENDATIONS = Path("generation_two/memory/template_lab_llm_recommendations.json")
DEFAULT_EVOLUTION_STATE = Path("generation_two/memory/template_lab_evolution_state.json")
DEFAULT_DEDUP_STATE = Path("generation_two/memory/template_lab_dedup_state.json")
DEFAULT_NEXT_BATCH_STATE = Path("generation_two/memory/template_lab_next_batch_state.json")
DEFAULT_RESEARCH_STATE = Path("generation_two/memory/template_lab_research_state.json")
DEFAULT_TRUSTED_INDEX = Path("generation_two/memory/template_lab_trusted_result_index.json")
DEFAULT_COLLISION_QUARANTINE = Path("generation_two/memory/template_lab_collision_quarantine.json")
DEFAULT_PROVENANCE_AUDIT = Path("generation_two/memory/template_lab_result_provenance_audit.jsonl")
DEFAULT_DEDUPED_CANDIDATES = Path("generation_two/memory/template_lab_deduped_candidates.jsonl")
DEFAULT_NEXT_BATCH_QUEUE_GLOB = "generation_two/memory/template_lab_next_batch_queue_next_batch_*.jsonl"
DEFAULT_NEXT_BATCH_CHUNKS_GLOB = "generation_two/memory/template_lab_next_batch_chunks/**/*.jsonl"
DEFAULT_OUT_INDEX = Path("generation_two/memory/template_lab_field_family_index.json")
DEFAULT_OUT_AUDIT = Path("generation_two/memory/template_lab_field_family_audit.jsonl")
DEFAULT_OUT_SUMMARY = Path("generation_two/memory/template_lab_field_family_summary.json")
DEFAULT_OUT_REPORT = Path("generation_two/reports/template_lab_field_family_report.md")

FAMILIES = {
    "analyst_estimate",
    "earnings_quality",
    "fundamental_accounting",
    "price_volume",
    "volatility_risk",
    "liquidity",
    "model_signal",
    "sentiment_news",
    "macro",
    "options_derivative",
    "technical_momentum",
    "valuation",
    "growth",
    "balance_sheet",
    "cashflow",
    "profitability",
    "unknown_or_other",
}

IGNORED_TOKENS = {
    "abs",
    "add",
    "and",
    "arc_cos",
    "arc_sin",
    "arc_tan",
    "bucket",
    "cos",
    "days_from_last_change",
    "decay_linear",
    "densify",
    "divide",
    "exp",
    "group_backfill",
    "group_mean",
    "group_neutralize",
    "group_rank",
    "group_zscore",
    "if_else",
    "inverse",
    "is_nan",
    "log",
    "max",
    "min",
    "multiply",
    "normalize",
    "not",
    "or",
    "power",
    "rank",
    "scale",
    "signed_power",
    "sin",
    "sqrt",
    "subtract",
    "sum",
    "tan",
    "trade_when",
    "ts_arg_max",
    "ts_arg_min",
    "ts_backfill",
    "ts_corr",
    "ts_count_nans",
    "ts_covariance",
    "ts_decay_linear",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_product",
    "ts_rank",
    "ts_regression",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
    "vec_avg",
    "vec_sum",
    "winsorize",
    "zscore",
    "market",
    "sector",
    "industry",
    "subindustry",
    "true",
    "false",
    "nan",
    "none",
}


def classify_field(field_name: str) -> dict[str, Any]:
    normalized = normalize_field_name(field_name)
    matches: list[str] = []
    family = "unknown_or_other"
    subfamily = "generic"
    confidence = 0.35
    explanation = "No high-confidence deterministic rule matched."

    def has(*parts: str) -> bool:
        return any(part in normalized for part in parts)

    if normalized.startswith("anl") or has("analyst", "estimate", "smart_ests", "consensus", "cpsfy", "cpsfq", "cps", "fy", "fq"):
        family, subfamily, confidence = "analyst_estimate", "forecast_revision", 0.9
        matches.append("analyst_or_estimate_token")
        explanation = "Analyst/estimate/forecast token indicates analyst estimate family."
    elif has("earnings", "surprise", "eps"):
        family, subfamily, confidence = "earnings_quality", "earnings_surprise", 0.82
        matches.append("earnings_quality_token")
        explanation = "Earnings or surprise token indicates earnings quality family."
    elif normalized in {"close", "open", "high", "low", "vwap", "returns", "return"} or has("price", "volume"):
        family, subfamily, confidence = "price_volume", "ohlcv", 0.92
        matches.append("price_volume_token")
        explanation = "OHLCV or returns token indicates price/volume family."
    elif re.fullmatch(r"adv\d+", normalized) or has("liquidity", "turnover", "dollar_volume"):
        family, subfamily, confidence = "liquidity", "trading_liquidity", 0.88
        matches.append("liquidity_token")
        explanation = "ADV/liquidity/turnover token indicates liquidity family."
    elif has("volatility", "vol", "beta", "risk", "drawdown"):
        family, subfamily, confidence = "volatility_risk", "risk_or_volatility", 0.84
        matches.append("volatility_risk_token")
        explanation = "Volatility, beta, or risk token indicates volatility/risk family."
    elif has("cashflow", "cash_flow", "cfps", "fcf", "free_cash"):
        family, subfamily, confidence = "cashflow", "cashflow_statement", 0.88
        matches.append("cashflow_token")
        explanation = "Cash-flow token indicates cashflow family."
    elif has("sales", "revenue", "growth", "revgr", "salesgr"):
        family, subfamily, confidence = "growth", "sales_or_revenue_growth", 0.82
        matches.append("growth_token")
        explanation = "Sales/revenue/growth token indicates growth family."
    elif has("book", "asset", "assets", "liabilities", "liability", "debt", "equity", "bvps"):
        family, subfamily, confidence = "balance_sheet", "balance_sheet_item", 0.84
        matches.append("balance_sheet_token")
        explanation = "Book/assets/liabilities/debt token indicates balance-sheet family."
    elif has("pe", "pb", "ev", "valuation", "value", "yield"):
        family, subfamily, confidence = "valuation", "valuation_multiple", 0.78
        matches.append("valuation_token")
        explanation = "Valuation multiple or value token indicates valuation family."
    elif has("roe", "roa", "profit", "margin", "ebit", "ebitda", "income"):
        family, subfamily, confidence = "profitability", "profitability_metric", 0.82
        matches.append("profitability_token")
        explanation = "Profitability token indicates profitability family."
    elif has("mdl", "model", "qes", "score", "predict", "sinc"):
        family, subfamily, confidence = "model_signal", "model_derived", 0.8
        matches.append("model_signal_token")
        explanation = "Model/score/predictive token indicates model signal family."
    elif has("sentiment", "news", "headline", "social"):
        family, subfamily, confidence = "sentiment_news", "sentiment_or_news", 0.8
        matches.append("sentiment_news_token")
        explanation = "Sentiment/news token indicates sentiment/news family."
    elif has("gdp", "cpi", "macro", "rate", "inflation", "unemployment"):
        family, subfamily, confidence = "macro", "macro_indicator", 0.78
        matches.append("macro_token")
        explanation = "Macro indicator token indicates macro family."
    elif has("option", "implied_vol", "ivol", "delta", "gamma", "vega"):
        family, subfamily, confidence = "options_derivative", "options_or_derivatives", 0.78
        matches.append("options_derivative_token")
        explanation = "Options/derivatives token indicates options derivative family."
    elif has("momentum", "rsi", "macd"):
        family, subfamily, confidence = "technical_momentum", "technical_indicator", 0.75
        matches.append("technical_momentum_token")
        explanation = "Momentum/technical token indicates technical momentum family."
    elif has("fundamental", "fund", "acct", "accounting"):
        family, subfamily, confidence = "fundamental_accounting", "generic_fundamental", 0.72
        matches.append("fundamental_accounting_token")
        explanation = "Fundamental/accounting token indicates accounting family."

    risk_flags: list[str] = []
    if family == "unknown_or_other":
        risk_flags.append("unknown_field_family")
    if family == "model_signal":
        risk_flags.append("model_signal_unverified")
    return {
        "field_name": field_name,
        "normalized_field_name": normalized,
        "family": family,
        "subfamily": subfamily,
        "confidence": confidence,
        "matched_rules": matches,
        "explanation": explanation,
        "source_count": 0,
        "used_in_success_count": 0,
        "used_in_reject_count": 0,
        "best_sharpe": None,
        "best_fitness": None,
        "average_sharpe": None,
        "average_fitness": None,
        "risk_flags": risk_flags,
    }


def normalize_field_name(value: Any) -> str:
    return str(value or "").strip().lower()


def extract_field_tokens(expression: str) -> list[str]:
    tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", str(expression or ""))
    fields: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        normalized = token.lower()
        if normalized in IGNORED_TOKENS:
            continue
        if normalized.startswith("operator") or normalized.startswith("data_field"):
            continue
        if token.isupper() and len(token) <= 8:
            continue
        if normalized not in seen:
            seen.add(normalized)
            fields.append(token)
    return fields


def classify_expression(
    expression: str,
    *,
    family_usage: Mapping[str, int] | None = None,
    low_quality_families: set[str] | None = None,
    contaminated: bool = False,
    trusted: bool = True,
) -> dict[str, Any]:
    fields = extract_field_tokens(expression)
    classified = [classify_field(field) for field in fields]
    families = [row["family"] for row in classified] or ["unknown_or_other"]
    counts = Counter(families)
    primary = counts.most_common(1)[0][0]
    secondary = [family for family, _ in counts.most_common()[1:]]
    total = max(1, len(families))
    concentration = max(counts.values()) / total
    usage = family_usage or {}
    max_usage = max(usage.values()) if usage else 0
    novelty = 1.0 if not usage or max_usage <= 0 else max(0.0, 1.0 - (usage.get(primary, 0) / max_usage))
    risk_flags: list[str] = []
    if "unknown_or_other" in counts:
        risk_flags.append("unknown_field_family")
    if usage.get(primary, 0) >= 10:
        risk_flags.append("overused_family")
    if primary == "price_volume" and usage.get(primary, 0) >= 5:
        risk_flags.append("price_volume_overuse")
    if primary == "analyst_estimate" and concentration >= 0.75:
        risk_flags.append("analyst_estimate_concentration")
    if "model_signal" in counts:
        risk_flags.append("model_signal_unverified")
    if low_quality_families and any(family in low_quality_families for family in counts):
        risk_flags.append("low_quality_family")
    if total <= 1:
        risk_flags.append("weak_evidence")
    if contaminated or not trusted:
        risk_flags.append("contaminated_or_untrusted_result")
    confidence = sum(float(row["confidence"]) for row in classified) / len(classified) if classified else 0.35
    return {
        "extracted_fields": fields,
        "primary_family": primary,
        "secondary_families": secondary,
        "family_mix": dict(sorted(counts.items())),
        "concentration_score": round(concentration, 4),
        "novelty_score": round(novelty, 4),
        "risk_flags": sorted(set(risk_flags)),
        "classification_confidence": round(confidence, 4),
    }


def build_template_lab_field_family_index(
    *,
    global_results: str | Path = DEFAULT_GLOBAL_RESULTS,
    field_leaderboard: str | Path = DEFAULT_FIELD_LEADERBOARD,
    template_leaderboard: str | Path = DEFAULT_TEMPLATE_LEADERBOARD,
    transform_leaderboard: str | Path = DEFAULT_TRANSFORM_LEADERBOARD,
    llm_context: str | Path = DEFAULT_LLM_CONTEXT,
    llm_recommendations: str | Path = DEFAULT_LLM_RECOMMENDATIONS,
    evolution_state: str | Path = DEFAULT_EVOLUTION_STATE,
    dedup_state: str | Path = DEFAULT_DEDUP_STATE,
    next_batch_state: str | Path = DEFAULT_NEXT_BATCH_STATE,
    research_state: str | Path = DEFAULT_RESEARCH_STATE,
    trusted_index: str | Path = DEFAULT_TRUSTED_INDEX,
    collision_quarantine: str | Path = DEFAULT_COLLISION_QUARANTINE,
    provenance_audit: str | Path = DEFAULT_PROVENANCE_AUDIT,
    deduped_candidates: str | Path = DEFAULT_DEDUPED_CANDIDATES,
    next_batch_queue_glob: str = DEFAULT_NEXT_BATCH_QUEUE_GLOB,
    next_batch_chunks_glob: str = DEFAULT_NEXT_BATCH_CHUNKS_GLOB,
    generated_at: str | None = None,
) -> dict[str, Any]:
    generated = generated_at or _utc_now()
    inputs = _load_inputs(
        {
            "global_results": Path(global_results),
            "field_leaderboard": Path(field_leaderboard),
            "template_leaderboard": Path(template_leaderboard),
            "transform_leaderboard": Path(transform_leaderboard),
            "llm_context": Path(llm_context),
            "llm_recommendations": Path(llm_recommendations),
            "evolution_state": Path(evolution_state),
            "dedup_state": Path(dedup_state),
            "next_batch_state": Path(next_batch_state),
            "research_state": Path(research_state),
            "trusted_index": Path(trusted_index),
            "collision_quarantine": Path(collision_quarantine),
            "provenance_audit": Path(provenance_audit),
            "deduped_candidates": Path(deduped_candidates),
        },
        next_batch_queue_glob=next_batch_queue_glob,
        next_batch_chunks_glob=next_batch_chunks_glob,
    )
    trusted = _mapping(inputs["json"].get("trusted_index"))
    quarantine = _mapping(inputs["json"].get("collision_quarantine"))
    untrusted_queue_ids = _string_set(trusted.get("untrusted_queue_ids")) | _string_set(quarantine.get("contaminated_queue_ids"))
    rows = _candidate_rows(inputs)
    preliminary_usage = Counter()
    for row in rows:
        expression = _expression(row)
        for field in extract_field_tokens(expression):
            preliminary_usage[classify_field(field)["family"]] += 1
    low_quality_families = _low_quality_families(rows)
    candidate_audit: list[dict[str, Any]] = []
    field_stats: dict[str, dict[str, Any]] = {}
    family_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        expression = _expression(row)
        queue_id = _text(row.get("queue_id"))
        trusted_row = queue_id not in untrusted_queue_ids
        classified = classify_expression(
            expression,
            family_usage=preliminary_usage,
            low_quality_families=low_quality_families,
            contaminated=queue_id in untrusted_queue_ids,
            trusted=trusted_row,
        )
        candidate = {
            "expression": expression,
            "expression_hash": _text(row.get("expression_hash") or _hash(expression)),
            "candidate_id": _text(row.get("candidate_id")),
            "template_id": _text(row.get("template_id")),
            "queue_id": queue_id,
            **classified,
            "source_file": _text(row.get("_source_file") or row.get("source_file")),
        }
        candidate_audit.append(candidate)
        family_rows[classified["primary_family"]].append(row)
        for field in classified["extracted_fields"]:
            key = normalize_field_name(field)
            stats = field_stats.setdefault(key, classify_field(field))
            stats["source_count"] += 1
            sharpe = _float(row.get("sharpe"))
            fitness = _float(row.get("fitness"))
            if _is_success(row):
                stats["used_in_success_count"] += 1
            if _is_reject(row):
                stats["used_in_reject_count"] += 1
            _append_metric(stats, "_sharpes", sharpe)
            _append_metric(stats, "_fitnesses", fitness)
    field_records = [_finalize_field_stats(stats) for stats in field_stats.values()]
    family_summary = _family_summary(field_records, candidate_audit, family_rows)
    summary = _summary(family_summary, candidate_audit, inputs)
    index = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated,
        "missing_inputs": inputs["missing_inputs"],
        "input_status": inputs["status"],
        "families": family_summary,
        "fields": sorted(field_records, key=lambda item: (item["family"], item["normalized_field_name"])),
        "candidate_classifications": candidate_audit,
        "summary": summary,
        "safety_confirmations": _safety_confirmations(),
    }
    return {"index": index, "audit_rows": candidate_audit, "summary": summary}


def write_field_family_outputs(
    result: Mapping[str, Any],
    *,
    out_index: str | Path = DEFAULT_OUT_INDEX,
    out_audit: str | Path = DEFAULT_OUT_AUDIT,
    out_summary: str | Path = DEFAULT_OUT_SUMMARY,
    out_report: str | Path = DEFAULT_OUT_REPORT,
) -> dict[str, str]:
    index = _mapping(result.get("index"))
    audit_rows = [_mapping(row) for row in _list(result.get("audit_rows"))]
    summary = _mapping(result.get("summary"))
    _write_json(out_index, index)
    _write_jsonl(out_audit, audit_rows)
    _write_json(out_summary, summary)
    _write_text(out_report, render_field_family_report(index))
    return {
        "index": str(Path(out_index)),
        "audit": str(Path(out_audit)),
        "summary": str(Path(out_summary)),
        "report": str(Path(out_report)),
    }


def render_field_family_report(index: Mapping[str, Any]) -> str:
    summary = _mapping(index.get("summary"))
    safety = _mapping(index.get("safety_confirmations"))
    lines = [
        "# Template Lab Field Family Report",
        "",
        "## Executive Summary",
        "",
        f"- Families detected: {summary.get('families_detected')}",
        f"- Unknown family count: {summary.get('unknown_family_count')}",
        f"- Overconcentrated families: {', '.join(_list(summary.get('overconcentrated_families'))) or 'none'}",
        f"- Positive evidence families: {', '.join(_list(summary.get('families_with_positive_evidence'))) or 'none'}",
        f"- Negative evidence families: {', '.join(_list(summary.get('families_with_negative_evidence'))) or 'none'}",
        "",
        "## Input Coverage",
        "",
        f"- Missing inputs: {', '.join(_list(index.get('missing_inputs'))) or 'none'}",
        "",
        "## Family Classification Rules",
        "",
        "- Analyst estimate: anl, analyst, estimate, smart_ests, consensus, fy/fq/cps tokens.",
        "- Price/volume and liquidity: OHLCV, returns, vwap, volume, ADV, turnover.",
        "- Fundamentals: cashflow, growth, balance sheet, valuation, profitability, accounting tokens.",
        "- Model/sentiment/macro/options/risk: deterministic keyword matches.",
        "",
        "## Field Family Summary",
        "",
        "| family | fields | candidates | successes | rejects | best_sharpe | action |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in _list(index.get("families")):
        item = _mapping(row)
        lines.append(
            f"| {item.get('family')} | {item.get('field_count')} | {item.get('candidate_count')} | "
            f"{item.get('trusted_success_count')} | {item.get('quality_reject_count')} | {item.get('best_sharpe')} | {item.get('recommended_action')} |"
        )
    lines.extend(
        [
            "",
            "## Candidate Family Summary",
            "",
            f"- Candidate classifications: {len(_list(index.get('candidate_classifications')))}",
            "",
            "## Overconcentration Risks",
            "",
        ]
    )
    for family in _list(summary.get("overconcentrated_families")):
        lines.append(f"- {family}")
    if not _list(summary.get("overconcentrated_families")):
        lines.append("- none")
    lines.extend(["", "## Positive Evidence Families", ""])
    positives = _list(summary.get("families_with_positive_evidence"))
    if positives:
        lines.extend(f"- {item}" for item in positives)
    else:
        lines.append("- none")
    lines.extend(["", "## Negative Evidence Families", ""])
    negatives = _list(summary.get("families_with_negative_evidence"))
    if negatives:
        lines.extend(f"- {item}" for item in negatives)
    else:
        lines.append("- none")
    lines.extend(["", "## Unknown / Ambiguous Fields", ""])
    unknown = [row for row in _list(index.get("fields")) if _mapping(row).get("family") == "unknown_or_other"]
    lines.extend(f"- {_mapping(row).get('field_name')}" for row in unknown[:25]) or lines.append("- none")
    lines.extend(["", "## Recommended Family Actions", ""])
    actions = _mapping(summary.get("recommended_family_actions"))
    for family, action in sorted(actions.items()):
        lines.append(f"- {family}: {action}")
    lines.extend(
        [
            "",
            "## Safety Checklist",
            "",
            f"- WorldQuant API called: {safety.get('worldquant_api_called')}",
            f"- LLM called: {safety.get('llm_called')}",
            f"- simulation submit called: {safety.get('simulation_submit_called')}",
            f"- simulation poll called: {safety.get('simulation_poll_called')}",
            f"- Submit Alpha called: {safety.get('submit_alpha_called')}",
            f"- DB modified: {safety.get('database_modified')}",
            "",
            "## Next Phase Recommendation",
            "",
            "- P14 Memory-Aware Generation Policy",
            "",
        ]
    )
    return "\n".join(lines)


def _load_inputs(paths: Mapping[str, Path], *, next_batch_queue_glob: str, next_batch_chunks_glob: str) -> dict[str, Any]:
    data = {"json": {}, "jsonl": {}, "csv": {}, "status": {}, "missing_inputs": []}
    json_keys = {"llm_context", "llm_recommendations", "evolution_state", "dedup_state", "next_batch_state", "research_state", "trusted_index", "collision_quarantine"}
    jsonl_keys = {"provenance_audit", "deduped_candidates"}
    csv_keys = {"global_results", "field_leaderboard", "template_leaderboard", "transform_leaderboard"}
    for key, path in paths.items():
        if key in json_keys:
            value, status = _read_json(path)
            data["json"][key] = value
        elif key in jsonl_keys:
            value, status = _read_jsonl(path)
            data["jsonl"][key] = value
        elif key in csv_keys:
            value, status = _read_csv(path)
            data["csv"][key] = value
        else:
            continue
        data["status"][key] = status
        if status["status"] == "missing":
            data["missing_inputs"].append(key)
    queue_rows, queue_status = _read_glob_jsonl(next_batch_queue_glob)
    chunk_rows, chunk_status = _read_glob_jsonl(next_batch_chunks_glob)
    data["jsonl"]["next_batch_queue_rows"] = queue_rows
    data["jsonl"]["next_batch_chunk_rows"] = chunk_rows
    data["status"]["next_batch_queue_glob"] = queue_status
    data["status"]["next_batch_chunks_glob"] = chunk_status
    if queue_status["status"] == "missing":
        data["missing_inputs"].append("next_batch_queue_glob")
    if chunk_status["status"] == "missing":
        data["missing_inputs"].append("next_batch_chunks_glob")
    return data


def _candidate_rows(inputs: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.extend(_mapping(row) for row in _list(inputs["csv"].get("global_results")))
    rows.extend(_mapping(row) for row in _list(inputs["jsonl"].get("deduped_candidates")))
    rows.extend(_mapping(row) for row in _list(inputs["jsonl"].get("next_batch_queue_rows")))
    rows.extend(_mapping(row) for row in _list(inputs["jsonl"].get("next_batch_chunk_rows")))
    rec = _mapping(inputs["json"].get("llm_recommendations"))
    recommendations = _mapping(rec.get("recommendations"))
    for item in _list(recommendations.get("candidate_template_ideas") or rec.get("candidate_template_ideas")):
        row = _mapping(item)
        if row:
            rows.append(row)
    return [row for row in rows if _expression(row)]


def _family_summary(field_records: Sequence[Mapping[str, Any]], candidate_audit: Sequence[Mapping[str, Any]], family_rows: Mapping[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    field_counts = Counter(_text(row.get("family")) for row in field_records)
    candidate_counts = Counter(_text(row.get("primary_family")) for row in candidate_audit)
    summaries = []
    for family in sorted(FAMILIES):
        rows = family_rows.get(family, [])
        success = sum(1 for row in rows if _is_success(row))
        rejects = sum(1 for row in rows if _is_reject(row))
        sharpes = [_float(row.get("sharpe")) for row in rows]
        fitnesses = [_float(row.get("fitness")) for row in rows]
        sharpes = [value for value in sharpes if value is not None]
        fitnesses = [value for value in fitnesses if value is not None]
        candidate_count = candidate_counts.get(family, 0)
        if field_counts.get(family, 0) == 0 and candidate_count == 0:
            continue
        success_rate = success / candidate_count if candidate_count else 0.0
        reject_rate = rejects / candidate_count if candidate_count else 0.0
        action, rationale = _recommended_action(family, candidate_count, success, rejects, max(sharpes) if sharpes else None)
        summaries.append(
            {
                "family": family,
                "field_count": field_counts.get(family, 0),
                "candidate_count": candidate_count,
                "trusted_success_count": success,
                "quality_reject_count": rejects,
                "best_sharpe": max(sharpes) if sharpes else None,
                "best_fitness": max(fitnesses) if fitnesses else None,
                "average_sharpe": sum(sharpes) / len(sharpes) if sharpes else None,
                "average_fitness": sum(fitnesses) / len(fitnesses) if fitnesses else None,
                "success_rate_proxy": round(success_rate, 4),
                "reject_rate_proxy": round(reject_rate, 4),
                "recent_usage_count": candidate_count,
                "recommended_action": action,
                "rationale": rationale,
            }
        )
    return summaries


def _summary(families: Sequence[Mapping[str, Any]], candidates: Sequence[Mapping[str, Any]], inputs: Mapping[str, Any]) -> dict[str, Any]:
    total_candidates = max(1, len(candidates))
    overconcentrated = [
        _text(row.get("family"))
        for row in families
        if (int(row.get("candidate_count") or 0) / total_candidates) >= 0.35 and int(row.get("candidate_count") or 0) >= 3
    ]
    positive = [_text(row.get("family")) for row in families if int(row.get("trusted_success_count") or 0) > 0]
    negative = [_text(row.get("family")) for row in families if int(row.get("quality_reject_count") or 0) > int(row.get("trusted_success_count") or 0)]
    actions = {_text(row.get("family")): _text(row.get("recommended_action")) for row in families}
    return {
        "schema_version": SCHEMA_VERSION,
        "families_detected": len(families),
        "unknown_family_count": sum(1 for row in candidates if _text(row.get("primary_family")) == "unknown_or_other"),
        "top_used_families": [row["family"] for row in sorted(families, key=lambda item: int(item.get("candidate_count") or 0), reverse=True)[:5]],
        "overconcentrated_families": overconcentrated,
        "families_with_positive_evidence": positive,
        "families_with_negative_evidence": negative,
        "recommended_family_actions": actions,
        "candidate_count": len(candidates),
        "missing_inputs": inputs["missing_inputs"],
        "safety_confirmations": _safety_confirmations(),
    }


def _recommended_action(family: str, candidate_count: int, success: int, rejects: int, best_sharpe: float | None) -> tuple[str, str]:
    if family == "unknown_or_other":
        return "avoid", "Unknown fields should not drive generation until classified."
    if candidate_count < 2:
        return "needs_more_evidence", "Limited local evidence; keep recommendations conservative."
    if rejects > max(1, success * 2):
        return "reduce", "Reject evidence dominates local success evidence."
    if success > 0 and best_sharpe is not None and best_sharpe >= 0.5 and rejects <= success:
        return "cautiously_increase", "Positive local evidence exists, but live simulation remains locked."
    if success > 0:
        return "hold", "Some positive evidence exists; avoid aggressive concentration."
    return "needs_more_evidence", "No strong local success evidence yet."


def _low_quality_families(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        for field in extract_field_tokens(_expression(row)):
            family = classify_field(field)["family"]
            if _is_success(row):
                counts[family]["success"] += 1
            if _is_reject(row):
                counts[family]["reject"] += 1
    return {family for family, counter in counts.items() if counter["reject"] > counter["success"] and counter["reject"] >= 2}


def _finalize_field_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    row = dict(stats)
    sharpes = [value for value in _list(row.pop("_sharpes", [])) if value is not None]
    fitnesses = [value for value in _list(row.pop("_fitnesses", [])) if value is not None]
    row["best_sharpe"] = max(sharpes) if sharpes else None
    row["best_fitness"] = max(fitnesses) if fitnesses else None
    row["average_sharpe"] = sum(sharpes) / len(sharpes) if sharpes else None
    row["average_fitness"] = sum(fitnesses) / len(fitnesses) if fitnesses else None
    return row


def _append_metric(stats: dict[str, Any], key: str, value: float | None) -> None:
    stats.setdefault(key, [])
    if value is not None:
        stats[key].append(value)


def _read_json(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if not path.exists():
        return {}, {"path": str(path), "status": "missing", "record_count": 0}
    try:
        value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return {}, {"path": str(path), "status": "malformed", "record_count": 0, "error": str(exc)}
    return (value if isinstance(value, dict) else {}), {"path": str(path), "status": "ok" if isinstance(value, dict) else "invalid", "record_count": 1}


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not path.exists():
        return [], {"path": str(path), "status": "missing", "record_count": 0, "malformed_lines": 0}
    rows = []
    malformed = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if isinstance(value, dict):
            value.setdefault("_source_file", str(path))
            value.setdefault("_source_line", line_number)
            rows.append(value)
        else:
            malformed += 1
    return rows, {"path": str(path), "status": "ok", "record_count": len(rows), "malformed_lines": malformed}


def _read_glob_jsonl(pattern: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        return [], {"path": pattern, "status": "missing", "record_count": 0, "file_count": 0}
    rows: list[dict[str, Any]] = []
    malformed = 0
    for file_name in files:
        loaded, status = _read_jsonl(Path(file_name))
        rows.extend(loaded)
        malformed += int(status.get("malformed_lines") or 0)
    return rows, {"path": pattern, "status": "ok", "record_count": len(rows), "file_count": len(files), "malformed_lines": malformed}


def _read_csv(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not path.exists():
        return [], {"path": str(path), "status": "missing", "record_count": 0}
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = [dict(row) for row in csv.DictReader(handle)]
    except Exception as exc:
        return [], {"path": str(path), "status": "malformed", "record_count": 0, "error": str(exc)}
    return rows, {"path": str(path), "status": "ok", "record_count": len(rows)}


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(dict(row), sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")


def _expression(row: Mapping[str, Any]) -> str:
    return _text(row.get("expression") or row.get("proposed_expression") or row.get("template_expression") or row.get("formula"))


def _is_success(row: Mapping[str, Any]) -> bool:
    blob = _status_blob(row)
    return any(marker in blob for marker in ("simulation_succeeded", "simulated_success", "completed_success", "existing_success_skipped_with_metrics"))


def _is_reject(row: Mapping[str, Any]) -> bool:
    blob = _status_blob(row)
    return any(marker in blob for marker in ("quality_reject", "rejected", "low_sharpe", "invalid_expression", "syntax_error"))


def _status_blob(row: Mapping[str, Any]) -> str:
    return " ".join(_text(row.get(key)).lower() for key in ("normalized_status", "simulation_status", "bridge_status", "gate_decision", "gate_reason", "error_type") if _text(row.get(key)))


def _safety_confirmations() -> dict[str, bool]:
    return {
        "local_only": True,
        "worldquant_api_called": False,
        "llm_called": False,
        "simulation_submit_called": False,
        "simulation_poll_called": False,
        "submit_alpha_called": False,
        "database_modified": False,
        "gui_modified": False,
        "step4_modified": False,
        "step5_modified": False,
        "step6_modified": False,
    }


def _hash(value: str) -> str:
    return "expr_" + hashlib.sha1(value.encode("utf-8")).hexdigest()[:20]


def _string_set(value: Any) -> set[str]:
    return {_text(item) for item in _list(value) if _text(item)}


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _float(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
