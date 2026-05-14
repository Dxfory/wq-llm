"""Read-only SuperAlpha readiness report and combo candidate builder."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
DEFAULT_DB_PATH = str(ROOT / "generation_two_backtests.db")
DEFAULT_ELITE_PATH = str(ROOT / "generation_two" / "memory" / "elite_seed_pool.jsonl")
DEFAULT_FAMILY_PATH = str(ROOT / "generation_two" / "memory" / "family_memory.jsonl")
DEFAULT_QUALITY_PATH = str(ROOT / "generation_two" / "memory" / "ra_quality_scores.jsonl")
DEFAULT_FEEDBACK_PATH = str(ROOT / "generation_two" / "memory" / "failure_feedback.jsonl")
DEFAULT_SETTINGS_PATH = str(ROOT / "generation_two" / "memory" / "settings_evolution_plan.jsonl")
DEFAULT_REPORT_PATH = str(ROOT / "generation_two" / "reports" / "sa_readiness_report.json")
DEFAULT_COMBO_PATH = str(ROOT / "generation_two" / "memory" / "combo_candidates.jsonl")
RESULT_TABLE = "backtest_results"
SEVERE_LABELS = {"malformed_expression", "unknown_operator", "submit_failed"}
SELECT_ACTIONS = {"elite_seed_candidate", "mutate_heavy", "mutate_light"}


def _load_sidecar_module(name: str):
    path = CORE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_weights = _load_sidecar_module("sa_weighting_policy")


def build_sa_readiness(
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    elite_pool_path: str | Path = DEFAULT_ELITE_PATH,
    family_memory_path: str | Path = DEFAULT_FAMILY_PATH,
    quality_path: str | Path = DEFAULT_QUALITY_PATH,
    feedback_path: str | Path = DEFAULT_FEEDBACK_PATH,
    settings_plan_path: str | Path = DEFAULT_SETTINGS_PATH,
    min_ra_count: int = 10,
    max_ra_count: int = 1000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    quality_records, quality_stats = load_jsonl_records(quality_path)
    elite_records, elite_stats = load_jsonl_records(elite_pool_path)
    family_records, family_stats = load_jsonl_records(family_memory_path)
    feedback_records, feedback_stats = load_jsonl_records(feedback_path)
    settings_records, settings_stats = load_jsonl_records(settings_plan_path)
    db_rows, db_stats = read_db_index(db_path)

    feedback_labels = feedback_label_index(feedback_records)
    elite_index = metadata_index(elite_records)
    family_index = family_memory_index(family_records)
    settings_index = metadata_index(settings_records)

    enriched = [
        normalize_quality_record(record, db_rows, feedback_labels, elite_index, family_index, settings_index)
        for record in quality_records
        if isinstance(record, dict)
    ]
    total_quality_records = len(enriched)
    reject_count = len([record for record in enriched if record.get("action") == "reject"])
    candidates = [record for record in enriched if is_combo_candidate(record)]
    ranked = rank_candidates(candidates)[: max(0, int(max_ra_count))]
    combo_records = make_combo_records(ranked, seed=seed)
    report = make_report(
        quality_records=enriched,
        selected=combo_records,
        min_ra_count=min_ra_count,
        max_ra_count=max_ra_count,
        reject_count=reject_count,
        generated_at=created_at_for_seed(seed),
    )
    return {
        "report": report,
        "combo_records": combo_records,
        "input_stats": {
            "quality": quality_stats,
            "elite_pool": elite_stats,
            "family_memory": family_stats,
            "feedback": feedback_stats,
            "settings_plan": settings_stats,
            "db": db_stats,
        },
        "input_records_read": {
            "quality": quality_stats["records_read"],
            "elite_pool": elite_stats["records_read"],
            "family_memory": family_stats["records_read"],
            "feedback": feedback_stats["records_read"],
            "settings_plan": settings_stats["records_read"],
            "db_rows": db_stats["rows_read"],
        },
        "total_ra_candidates": total_quality_records,
        "selected_combo_candidates": len(combo_records),
        "readiness_status": report["readiness_status"],
    }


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
    records = []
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


def is_combo_candidate(record: Dict[str, Any]) -> bool:
    labels = set(record.get("feedback_labels") or [])
    action = record.get("action")
    expression = record.get("expression") or record.get("template")
    quality = to_float(record.get("quality_score")) or 0.0
    if not expression:
        return False
    if action == "reject":
        return False
    if "malformed_expression" in labels or "unknown_operator" in labels:
        return False
    if "submit_failed" in labels and not record.get("alpha_id"):
        return False
    if action in {"elite_seed_candidate", "mutate_heavy"}:
        return True
    if action == "mutate_light" and quality >= 0.15:
        return True
    return False


def rank_candidates(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ranked = sorted(records, key=_base_rank_key)
    selected = []
    seen_structure = set()
    seen_family = set()
    for record in ranked:
        structure = record.get("structure_family_key") or "unknown"
        family = record.get("primary_field_family") or "unknown"
        bonus = 0.0
        if structure not in seen_structure:
            bonus += 0.04
        if family not in seen_family:
            bonus += 0.04
        enriched = dict(record)
        enriched["_diversity_bonus"] = bonus
        selected.append(enriched)
        seen_structure.add(structure)
        seen_family.add(family)
    return sorted(selected, key=_final_rank_key)


def make_combo_records(records: Sequence[Dict[str, Any]], *, seed: Optional[int]) -> List[Dict[str, Any]]:
    created_at = created_at_for_seed(seed)
    equal = _weights.equal_weight(records)
    inverse_placeholder = _weights.inverse_volatility_placeholder(records)
    combo_records = []
    for index, record in enumerate(records):
        combo_records.append(
            {
                "combo_candidate_id": f"combo_candidate_{index + 1:04d}",
                "alpha_id": to_str(record.get("alpha_id")),
                "source_row_id": record.get("source_row_id", record.get("id")),
                "expression": record.get("expression") or record.get("template"),
                "template": to_str(record.get("template")),
                "sharpe": to_float(record.get("sharpe")),
                "fitness": to_float(record.get("fitness")),
                "returns": to_float(record.get("returns")),
                "turnover": to_float(record.get("turnover")),
                "quality_score": to_float(record.get("quality_score")),
                "risk_score": to_float(record.get("risk_score")),
                "action_source": record.get("action"),
                "structure_family_key": record.get("structure_family_key"),
                "primary_field_family": record.get("primary_field_family"),
                "feedback_labels": list(record.get("feedback_labels") or []),
                "suggested_weight_equal": equal[index] if index < len(equal) else None,
                "suggested_weight_inverse_vol_placeholder": None,
                "inverse_volatility_note": inverse_placeholder["note"],
                "inclusion_reason": inclusion_reason(record),
                "exclusion_warnings": exclusion_warnings(record),
                "created_at": created_at,
            }
        )
    return combo_records


def make_report(
    *,
    quality_records: Sequence[Dict[str, Any]],
    selected: Sequence[Dict[str, Any]],
    min_ra_count: int,
    max_ra_count: int,
    reject_count: int,
    generated_at: str,
) -> Dict[str, Any]:
    field_distribution = count_by(selected, "primary_field_family")
    action_distribution = count_by(quality_records, "action")
    severe_distribution = severe_failure_distribution(quality_records)
    structures = sorted({str(record.get("structure_family_key") or "unknown") for record in selected})
    fields = sorted({str(record.get("primary_field_family") or "unknown") for record in selected})
    avg_quality = average(record.get("quality_score") for record in selected)
    avg_risk = average(record.get("risk_score") for record in selected)
    reject_ratio = reject_count / len(quality_records) if quality_records else 0.0
    readiness_reasons, blocking_issues, next_actions = readiness_diagnostics(
        selected=selected,
        min_ra_count=min_ra_count,
        structures=structures,
        fields=fields,
        field_distribution=field_distribution,
        avg_risk=avg_risk,
        reject_ratio=reject_ratio,
        severe_distribution=severe_distribution,
    )
    status = readiness_status(selected, min_ra_count, blocking_issues, readiness_reasons)
    return {
        "readiness_status": status,
        "total_ra_candidates": len(quality_records),
        "selected_combo_candidates": len(selected),
        "min_ra_count": min_ra_count,
        "max_ra_count": max_ra_count,
        "distinct_structure_families": len(structures),
        "distinct_field_families": len(fields),
        "field_family_distribution": field_distribution,
        "action_distribution": action_distribution,
        "average_quality_score": avg_quality,
        "average_risk_score": avg_risk,
        "reject_ratio": round(reject_ratio, 6),
        "severe_failure_distribution": severe_distribution,
        "readiness_reasons": readiness_reasons,
        "blocking_issues": blocking_issues,
        "recommended_next_actions": next_actions,
        "weighting_policy_summary": _weights.policy_summary(selected),
        "generated_at": generated_at,
    }


def readiness_diagnostics(
    *,
    selected: Sequence[Dict[str, Any]],
    min_ra_count: int,
    structures: Sequence[str],
    fields: Sequence[str],
    field_distribution: Dict[str, int],
    avg_risk: Optional[float],
    reject_ratio: float,
    severe_distribution: Dict[str, int],
) -> Tuple[List[str], List[str], List[str]]:
    reasons = []
    issues = []
    actions = []
    count = len(selected)
    if count >= min_ra_count:
        reasons.append("selected candidate count meets minimum RA count")
    elif count >= max(1, int(min_ra_count * 0.7)):
        issues.append("selected candidate count is slightly below target")
        actions.append("continue mining or settings evolution to reach minimum RA count")
    else:
        issues.append("too few selected Regular Alpha candidates")
        actions.append("mine more quality RA candidates before SA construction")
    if len(structures) >= max(3, min(count, min_ra_count) // 2):
        reasons.append("structure-family diversity is acceptable")
    else:
        issues.append("structure-family diversity is weak")
        actions.append("deduplicate by seed family and add more distinct structures")
    if len(fields) >= 3:
        reasons.append("field-family diversity is acceptable")
    else:
        issues.append("field-family diversity is weak")
        actions.append("add candidates from more economic field families")
    dominant = max(field_distribution.values()) / count if count and field_distribution else 0.0
    if dominant <= 0.5:
        reasons.append("field-family concentration is manageable")
    else:
        issues.append("candidate pool is dominated by one field family")
        actions.append("reduce dominant family share before SA construction")
    if avg_risk is not None and avg_risk <= 0.55:
        reasons.append("average risk score is manageable")
    elif avg_risk is not None and avg_risk <= 0.75:
        issues.append("average risk score is elevated")
        actions.append("run settings variants and filter high-risk candidates")
    else:
        issues.append("average risk score is high or missing")
        actions.append("improve risk profile before SA construction")
    if reject_ratio <= 0.30:
        reasons.append("reject ratio is manageable")
    else:
        issues.append("reject ratio is high")
        actions.append("repair generator safety and reduce invalid candidates")
    severe_total = sum(severe_distribution.values())
    if severe_total == 0:
        reasons.append("severe failure labels are not present in selected pool")
    elif severe_total <= max(2, count // 10):
        reasons.append("severe failure labels are limited")
    else:
        issues.append("severe failure labels are too frequent")
        actions.append("filter malformed/operator/submit-failed records before SA work")
    if not actions:
        actions.append("build a dry-run SA candidate list with equal weights and continue monitoring correlation")
    return reasons, issues, sorted(set(actions))


def readiness_status(selected: Sequence[Dict[str, Any]], min_ra_count: int, issues: Sequence[str], reasons: Sequence[str]) -> str:
    count = len(selected)
    severe_issue_count = len([issue for issue in issues if issue.startswith("too few") or "high" in issue or "dominated" in issue])
    if count >= min_ra_count and severe_issue_count == 0:
        return "ready"
    if count >= min_ra_count or count >= max(1, int(min_ra_count * 0.7)):
        return "borderline"
    return "not_ready"


def normalize_quality_record(
    record: Dict[str, Any],
    db_rows: Dict[Tuple[str, str], Dict[str, Any]],
    feedback_labels: Dict[Tuple[str, str], List[str]],
    elite_index: Dict[Tuple[str, str], Dict[str, Any]],
    family_index: Dict[str, Dict[str, Any]],
    settings_index: Dict[Tuple[str, str], Dict[str, Any]],
) -> Dict[str, Any]:
    merged = dict(record)
    for key in record_keys(record):
        if key in db_rows:
            merged = {**db_rows[key], **merged}
            break
    for key in record_keys(merged):
        if key in elite_index:
            elite = elite_index[key]
            for field in ("structure_family_key", "primary_field_family", "operators"):
                if not merged.get(field) and elite.get(field):
                    merged[field] = elite[field]
            break
    labels = set(merged.get("feedback_labels") or [])
    for key in record_keys(merged):
        labels.update(feedback_labels.get(key, []))
    merged["feedback_labels"] = sorted(labels)
    if not merged.get("structure_family_key"):
        merged["structure_family_key"] = infer_structure_family(merged)
    if not merged.get("primary_field_family"):
        family_record = family_index.get(str(merged.get("structure_family_key") or ""))
        merged["primary_field_family"] = (family_record or {}).get("primary_field_family") or infer_field_family(
            merged.get("expression") or merged.get("template") or ""
        )
    return merged


def feedback_label_index(records: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], List[str]]:
    index: Dict[Tuple[str, str], List[str]] = {}
    for record in records:
        label = record.get("failure_label")
        if not label:
            continue
        for key in record_keys(record):
            index.setdefault(key, []).append(str(label))
    return {key: sorted(set(values)) for key, values in index.items()}


def metadata_index(records: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    index = {}
    for record in records:
        for key in record_keys(record):
            index[key] = record
    return index


def family_memory_index(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(record.get("structure_family_key")): record for record in records if record.get("structure_family_key")}


def read_db_index(db_path: str | Path) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Dict[str, Any]]:
    stats = {"missing_db": False, "missing_table": False, "rows_read": 0, "errors": []}
    if not Path(db_path).exists():
        stats["missing_db"] = True
        return {}, stats
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        stats["errors"].append(f"open_failed: {exc}")
        return {}, stats
    try:
        if not conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (RESULT_TABLE,)).fetchone():
            stats["missing_table"] = True
            return {}, stats
        columns = [row["name"] for row in conn.execute(f"PRAGMA table_info({RESULT_TABLE})")]
        selected = [column for column in ("id", "alpha_id", "template", "expression", "alpha_expression", "fitness", "returns", "turnover", "raw_data") if column in columns]
        if not selected:
            return {}, stats
        rows = [dict(row) for row in conn.execute(f"SELECT {', '.join(_quote(column) for column in selected)} FROM {RESULT_TABLE}")]
        stats["rows_read"] = len(rows)
        index = {}
        for row in rows:
            for key in record_keys(row):
                index[key] = row
        return index, stats
    except sqlite3.Error as exc:
        stats["errors"].append(f"read_failed: {exc}")
        return {}, stats
    finally:
        conn.close()


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(out_path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    os.replace(temp_path, out_path)
    return out_path


def write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(out_path.name + ".tmp")
    temp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate SuperAlpha readiness report and combo candidates.")
    parser.add_argument("--db", default=DEFAULT_DB_PATH)
    parser.add_argument("--elite-pool", default=DEFAULT_ELITE_PATH)
    parser.add_argument("--family-memory", default=DEFAULT_FAMILY_PATH)
    parser.add_argument("--quality", default=DEFAULT_QUALITY_PATH)
    parser.add_argument("--feedback", default=DEFAULT_FEEDBACK_PATH)
    parser.add_argument("--settings-plan", default=DEFAULT_SETTINGS_PATH)
    parser.add_argument("--report-out", default=DEFAULT_REPORT_PATH)
    parser.add_argument("--combo-out", default=DEFAULT_COMBO_PATH)
    parser.add_argument("--min-ra-count", type=int, default=10)
    parser.add_argument("--max-ra-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = build_sa_readiness(
        db_path=args.db,
        elite_pool_path=args.elite_pool,
        family_memory_path=args.family_memory,
        quality_path=args.quality,
        feedback_path=args.feedback,
        settings_plan_path=args.settings_plan,
        min_ra_count=args.min_ra_count,
        max_ra_count=args.max_ra_count,
        seed=args.seed,
    )
    report_path = write_json(args.report_out, result["report"])
    combo_path = write_jsonl(args.combo_out, result["combo_records"])
    result["report_out"] = str(report_path)
    result["combo_out"] = str(combo_path)
    printable = {key: value for key, value in result.items() if key not in {"report", "combo_records"}}
    if args.json:
        print(json.dumps(printable, indent=2, sort_keys=True))
    else:
        print(format_summary(printable))
    return 0


def format_summary(result: Dict[str, Any]) -> str:
    return "\n".join(
        [
            "SA Readiness Summary",
            f"Readiness status: {result.get('readiness_status')}",
            f"Input records read: {result.get('input_records_read')}",
            f"Selected combo candidates: {result.get('selected_combo_candidates')}",
            f"Report out: {result.get('report_out')}",
            f"Combo out: {result.get('combo_out')}",
        ]
    )


def record_keys(record: Dict[str, Any]) -> List[Tuple[str, str]]:
    keys = []
    row_id = record.get("source_row_id", record.get("id"))
    alpha_id = record.get("alpha_id")
    if row_id not in (None, ""):
        keys.append(("row", str(row_id)))
    if alpha_id not in (None, ""):
        keys.append(("alpha", str(alpha_id)))
    return keys


def infer_structure_family(record: Dict[str, Any]) -> str:
    expression = str(record.get("expression") or record.get("template") or "")
    if not expression:
        return "unknown"
    operators = extract_operators(expression)
    return "|".join(operators[:4]) or "unknown"


def infer_field_family(expression: str) -> str:
    text = str(expression or "").lower()
    if "anl10" in text:
        return "analyst forecast"
    if any(token in text for token in ("roe", "roa", "cashflow", "profit", "margin")):
        return "quality/profitability"
    if any(token in text for token in ("value", "book", "bvps", "yield")):
        return "value/valuation"
    if any(token in text for token in ("risk", "debt", "leverage")):
        return "risk/credit score"
    if any(token in text for token in ("close", "open", "volume", "return", "vwap")):
        return "price/volume"
    return "unknown"


def extract_operators(expression: str) -> List[str]:
    return [match.group(1).lower() for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", str(expression or ""))]


def inclusion_reason(record: Dict[str, Any]) -> str:
    return (
        f"action={record.get('action')}; quality_score={record.get('quality_score')}; "
        f"risk_score={record.get('risk_score')}; selected for SA readiness pool"
    )


def exclusion_warnings(record: Dict[str, Any]) -> List[str]:
    warnings = []
    if (to_float(record.get("risk_score")) or 0.0) > 0.65:
        warnings.append("elevated risk_score")
    labels = set(record.get("feedback_labels") or [])
    for label in sorted(labels & {"high_turnover", "low_turnover", "weight_concentration", "low_subuniverse"}):
        warnings.append(f"feedback: {label}")
    return warnings


def _base_rank_key(record: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        -(to_float(record.get("quality_score")) or 0.0),
        to_float(record.get("risk_score")) or 1.0,
        -(to_float(record.get("sharpe")) or -999.0),
        str(record.get("alpha_id") or ""),
        str(record.get("source_row_id") or ""),
    )


def _final_rank_key(record: Dict[str, Any]) -> Tuple[Any, ...]:
    quality = to_float(record.get("quality_score")) or 0.0
    bonus = to_float(record.get("_diversity_bonus")) or 0.0
    return (
        -(quality + bonus),
        to_float(record.get("risk_score")) or 1.0,
        -(to_float(record.get("sharpe")) or -999.0),
        str(record.get("alpha_id") or ""),
    )


def count_by(records: Sequence[Dict[str, Any]], key: str) -> Dict[str, int]:
    counts = Counter(str(record.get(key) or "unknown") for record in records)
    return dict(sorted(counts.items()))


def severe_failure_distribution(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts = Counter()
    for record in records:
        for label in record.get("feedback_labels") or []:
            if label in SEVERE_LABELS:
                counts[label] += 1
    return dict(sorted(counts.items()))


def average(values: Iterable[Any]) -> Optional[float]:
    numbers = [float(value) for value in values if to_float(value) is not None]
    if not numbers:
        return None
    return round(sum(numbers) / len(numbers), 6)


def to_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_str(value: Any) -> Optional[str]:
    if value in (None, ""):
        return None
    return str(value)


def created_at_for_seed(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _quote(column: str) -> str:
    return '"' + column.replace('"', '""') + '"'


if __name__ == "__main__":
    raise SystemExit(main())
