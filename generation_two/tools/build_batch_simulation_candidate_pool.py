"""Build a large simulate-only candidate pool around a known promising field.

This sidecar writes JSONL and Markdown artifacts only. It does not call
WorldQuant APIs, submit alphas, touch databases, or modify runtime generation.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "out": ROOT / "generation_two" / "memory" / "batch_simulation_candidate_pool.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "batch_simulation_candidate_pool_summary.md",
}

TARGET_FIELD = "anl10_cpsnormal_increase_fy1"
TARGET_FIELD_FAMILY = "analyst_normal_forecast"
KNOWN_INVALID_FIELD = "fnd44_cashflow_accruals"
KNOWN_WEAK_FIELD = "mdl140_qes_sinc_comp"

N_GRID = [10, 20, 30, 40, 50, 60, 70, 90, 120]
M_GRID = [3, 5, 7, 10, 15, 20]
D_GRID = [1, 3, 5, 10]
DECAY_GRID = [1, 3, 5, 8, 10, 15]
TRUNCATION_GRID = [0.03, 0.05, 0.08]

BASE_SETTINGS = {
    "language": "Fast Expression",
    "instrument_type": "Equity",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "neutralization": "SECTOR",
    "pasteurization": "On",
}

TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
OPERATOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
PLACEHOLDER_RE = re.compile(r"\b(?:OPERATOR|DATA_FIELD)[A-Za-z0-9_]*\b", re.IGNORECASE)
FORBIDDEN_TERMS = {
    "and",
    "bucket",
    "or",
    "power",
    "quantile",
    "self_corr",
    "signed_power",
    "trade_when",
    "ts_backfill",
}
FORBIDDEN_PREFIXES = ("group_", "vec_", "reduce_")


def build_candidate_pool(
    *,
    max_candidates: int = 500,
    seed: Optional[int] = None,
    field: str = TARGET_FIELD,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Return selected candidate records plus a summary."""

    generated_at_value = generated_at(seed)
    expression_specs = build_expression_specs(field)
    settings_grid = build_settings_grid()
    skipped_reasons: Counter[str] = Counter()
    seen: set[Tuple[str, str]] = set()
    eligible: List[Dict[str, Any]] = []

    for spec in expression_specs:
        reasons = validate_expression(spec["expression"], spec["expression_family"])
        if reasons:
            for reason in reasons:
                skipped_reasons[reason] += len(settings_grid)
            continue
        for settings in settings_grid:
            dedupe_key = (_normalize_expression(spec["expression"]), _settings_key(settings))
            if dedupe_key in seen:
                skipped_reasons["duplicate_expression_settings"] += 1
                continue
            seen.add(dedupe_key)
            record = _candidate_record(spec, settings, generated_at_value)
            record["_selection_score"] = _selection_score(seed, record)
            eligible.append(record)

    selected = sorted(eligible, key=lambda item: (item["_selection_score"], item["candidate_id"]))[: max(0, max_candidates)]
    if len(eligible) > len(selected):
        skipped_reasons["not_selected_due_to_max_candidates"] += len(eligible) - len(selected)

    records: List[Dict[str, Any]] = []
    for rank, record in enumerate(selected, start=1):
        cleaned = dict(record)
        cleaned.pop("_selection_score", None)
        cleaned["candidate_rank"] = rank
        records.append(cleaned)

    summary = _candidate_summary(
        records=records,
        expression_specs=expression_specs,
        settings_grid=settings_grid,
        eligible_count=len(eligible),
        skipped_reasons=skipped_reasons,
        max_candidates=max_candidates,
        seed=seed,
        generated_at_value=generated_at_value,
    )
    return records, summary


def build_expression_specs(field: str = TARGET_FIELD) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for n in N_GRID:
        specs.extend(
            [
                _spec("ts_zscore", f"ts_zscore({field}, {n})", n=n, field=field),
                _spec("rank_ts_zscore", f"rank(ts_zscore({field}, {n}))", n=n, field=field),
                _spec("ts_rank", f"ts_rank({field}, {n})", n=n, field=field),
                _spec("rank_ts_rank", f"rank(ts_rank({field}, {n}))", n=n, field=field),
            ]
        )
        for m in M_GRID:
            specs.extend(
                [
                    _spec("ts_mean_ts_zscore", f"ts_mean(ts_zscore({field}, {n}), {m})", n=n, m=m, field=field),
                    _spec("rank_ts_mean_ts_zscore", f"rank(ts_mean(ts_zscore({field}, {n}), {m}))", n=n, m=m, field=field),
                    _spec("ts_mean_rank_ts_zscore", f"ts_mean(rank(ts_zscore({field}, {n})), {m})", n=n, m=m, field=field),
                    _spec("ts_mean_ts_rank", f"ts_mean(ts_rank({field}, {n}), {m})", n=n, m=m, field=field),
                    _spec("rank_ts_mean_ts_rank", f"rank(ts_mean(ts_rank({field}, {n}), {m}))", n=n, m=m, field=field),
                    _spec("ts_min_ts_zscore", f"ts_min(ts_zscore({field}, {n}), {m})", n=n, m=m, field=field),
                    _spec("ts_max_ts_zscore", f"ts_max(ts_zscore({field}, {n}), {m})", n=n, m=m, field=field),
                ]
            )
        for d in D_GRID:
            specs.extend(
                [
                    _spec("ts_delta_ts_zscore", f"ts_delta(ts_zscore({field}, {n}), {d})", n=n, d=d, field=field),
                    _spec("rank_ts_delta_ts_zscore", f"rank(ts_delta(ts_zscore({field}, {n}), {d}))", n=n, d=d, field=field),
                ]
            )
    return specs


def build_settings_grid() -> List[Dict[str, Any]]:
    settings_grid: List[Dict[str, Any]] = []
    for decay in DECAY_GRID:
        for truncation in TRUNCATION_GRID:
            settings = dict(BASE_SETTINGS)
            settings["decay"] = decay
            settings["truncation"] = truncation
            settings_grid.append(settings)
    return settings_grid


def validate_expression(expression: str, expression_family: str = "") -> List[str]:
    reasons: List[str] = []
    normalized = str(expression).lower()
    tokens = {token.lower() for token in TOKEN_RE.findall(str(expression))}
    operators = [operator.lower() for operator in OPERATOR_RE.findall(str(expression))]
    if PLACEHOLDER_RE.search(str(expression)):
        reasons.append("unreplaced_placeholder")
    if KNOWN_INVALID_FIELD in tokens:
        reasons.append(f"blocked_field:{KNOWN_INVALID_FIELD}")
    if KNOWN_WEAK_FIELD in tokens and ("ts_rank" in operators or "ts_rank" in expression_family):
        reasons.append("blocked_weak_direction:mdl140_qes_sinc_comp_ts_rank")
    for term in FORBIDDEN_TERMS:
        if term in tokens or re.search(rf"\b{re.escape(term)}\s*\(", normalized):
            reasons.append(f"forbidden_operator:{term}")
    for token in tokens:
        for prefix in FORBIDDEN_PREFIXES:
            if token.startswith(prefix):
                reasons.append(f"forbidden_operator:{prefix}*")
    return _dedupe_ordered(reasons)


def render_markdown_summary(summary: Dict[str, Any]) -> str:
    lines = [
        "# Batch Simulation Candidate Pool",
        "",
        "## Counts",
        "",
        f"- selected_candidate_count: {summary.get('selected_candidate_count', 0)}",
        f"- eligible_expression_settings_count: {summary.get('eligible_expression_settings_count', 0)}",
        f"- generated_expression_count: {summary.get('generated_expression_count', 0)}",
        f"- settings_grid_count: {summary.get('settings_grid_count', 0)}",
        f"- max_candidates: {summary.get('max_candidates', 0)}",
        "",
        "## Safety",
        "",
        "- simulation_mode: simulate_only",
        "- auto_submit_allowed: false",
        "- WorldQuant API calls: none",
        "- database writes: none",
        "",
        "## Field",
        "",
        f"- field: {summary.get('field')}",
        f"- field_family: {summary.get('field_family')}",
        "",
        "## Selected Expression Family Distribution",
        "",
    ]
    lines.extend(_markdown_counter(summary.get("selected_expression_family_distribution")))
    lines.extend(["", "## Skipped Reasons", ""])
    lines.extend(_markdown_counter(summary.get("skipped_reasons")))
    lines.append("")
    return "\n".join(lines)


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(tmp_path, out_path)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp_path, out_path)
    except PermissionError:
        out_path.write_text(text, encoding="utf-8", newline="\n")
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build large batch simulate-only candidate pool.")
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--max-candidates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    records, summary = build_candidate_pool(max_candidates=args.max_candidates, seed=args.seed)
    write_jsonl(args.out, records)
    write_text(args.summary_out, render_markdown_summary(summary))
    print(f"Batch simulation candidate pool written: {args.out}")
    print(f"Batch simulation candidate pool summary written: {args.summary_out}")
    print(f"Candidate count: {summary['selected_candidate_count']}")
    print("WorldQuant API calls: none")
    print("Auto submit allowed: false")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _spec(family: str, expression: str, *, n: int, field: str, m: Optional[int] = None, d: Optional[int] = None) -> Dict[str, Any]:
    parts = [f"N={n}"]
    if m is not None:
        parts.append(f"M={m}")
    if d is not None:
        parts.append(f"D={d}")
    return {
        "expression": expression,
        "expression_family": family,
        "parameter_signature": ";".join(parts),
        "parameters": {"N": n, **({"M": m} if m is not None else {}), **({"D": d} if d is not None else {})},
        "field": field,
        "field_family": TARGET_FIELD_FAMILY,
    }


def _candidate_record(spec: Dict[str, Any], settings: Dict[str, Any], created_at: str) -> Dict[str, Any]:
    expression = str(spec["expression"])
    settings_payload = dict(settings)
    candidate_id = _stable_id("batch_candidate", expression, settings_payload)
    return {
        "candidate_id": candidate_id,
        "expression": expression,
        "expression_family": spec["expression_family"],
        "parameter_signature": spec["parameter_signature"],
        "parameters": spec["parameters"],
        "field": TARGET_FIELD,
        "field_family": TARGET_FIELD_FAMILY,
        "settings": settings_payload,
        "simulation_mode": "simulate_only",
        "candidate_status": "candidate_pool",
        "ready_for_simulation_queue": True,
        "manual_review_required_before_submit": True,
        "auto_submit_allowed": False,
        "submit_alpha_allowed": False,
        "submitted_alpha": False,
        "source": "step17_large_batch_simulate_candidate_pool",
        "created_at": created_at,
    }


def _candidate_summary(
    *,
    records: Sequence[Dict[str, Any]],
    expression_specs: Sequence[Dict[str, Any]],
    settings_grid: Sequence[Dict[str, Any]],
    eligible_count: int,
    skipped_reasons: Counter[str],
    max_candidates: int,
    seed: Optional[int],
    generated_at_value: str,
) -> Dict[str, Any]:
    return {
        "generated_at": generated_at_value,
        "seed": seed,
        "field": TARGET_FIELD,
        "field_family": TARGET_FIELD_FAMILY,
        "selected_candidate_count": len(records),
        "eligible_expression_settings_count": eligible_count,
        "generated_expression_count": len(expression_specs),
        "settings_grid_count": len(settings_grid),
        "max_candidates": max_candidates,
        "auto_submit_allowed": False,
        "simulation_mode": "simulate_only",
        "selected_expression_family_distribution": _counter(record.get("expression_family") for record in records),
        "pre_limit_expression_family_distribution": _counter(spec.get("expression_family") for spec in expression_specs),
        "settings_distribution": _counter(
            f"decay={record.get('settings', {}).get('decay')}; truncation={record.get('settings', {}).get('truncation')}"
            for record in records
        ),
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "forbidden_patterns_excluded": sorted(FORBIDDEN_TERMS | {f"{prefix}*" for prefix in FORBIDDEN_PREFIXES}),
        "known_invalid_fields_excluded": [KNOWN_INVALID_FIELD],
        "known_weak_direction_excluded": f"{KNOWN_WEAK_FIELD} ts_rank variants",
        "warnings": [
            "Candidate pool builder is sidecar-only.",
            "No WorldQuant API, Submit Alpha, simulation execution, database write, or runtime generation action was performed.",
        ],
    }


def _selection_score(seed: Optional[int], record: Dict[str, Any]) -> str:
    payload = {
        "seed": seed,
        "expression": record["expression"],
        "settings": record["settings"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _stable_id(prefix: str, expression: str, settings: Dict[str, Any]) -> str:
    payload = json.dumps({"expression": expression, "settings": settings}, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _settings_key(settings: Dict[str, Any]) -> str:
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def _normalize_expression(expression: str) -> str:
    return re.sub(r"\s+", "", str(expression).lower())


def _counter(values: Iterable[Any]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for value in values:
        if value not in (None, ""):
            counter[str(value)] += 1
    return {key: counter[key] for key in sorted(counter)}


def _dedupe_ordered(values: Sequence[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _markdown_counter(counter: Any) -> List[str]:
    if not isinstance(counter, dict) or not counter:
        return ["- None."]
    return [f"- {key}: {counter[key]}" for key in sorted(counter)]


if __name__ == "__main__":
    raise SystemExit(main())
