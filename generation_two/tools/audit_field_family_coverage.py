"""Audit sidecar field-family coverage with the unified classifier."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_CLASSIFIER_PATH = ROOT / "generation_two" / "core" / "field_family_classifier.py"
_CLASSIFIER_SPEC = importlib.util.spec_from_file_location("_wq_field_family_classifier", _CLASSIFIER_PATH)
if _CLASSIFIER_SPEC is None or _CLASSIFIER_SPEC.loader is None:
    raise ImportError(f"Could not load field family classifier from {_CLASSIFIER_PATH}")
_CLASSIFIER_MODULE = importlib.util.module_from_spec(_CLASSIFIER_SPEC)
_CLASSIFIER_SPEC.loader.exec_module(_CLASSIFIER_MODULE)

CANONICAL_FAMILIES = _CLASSIFIER_MODULE.CANONICAL_FAMILIES
UNKNOWN = _CLASSIFIER_MODULE.UNKNOWN
classify_field_family = _CLASSIFIER_MODULE.classify_field_family
primary_field_family = _CLASSIFIER_MODULE.primary_field_family


AUDIT_VERSION = "field_family_classifier_audit_v1"

DEFAULTS = {
    "elite_pool": ROOT / "generation_two" / "memory" / "elite_seed_pool.jsonl",
    "family_memory": ROOT / "generation_two" / "memory" / "family_memory.jsonl",
    "quality": ROOT / "generation_two" / "memory" / "ra_quality_scores.jsonl",
    "combo_candidates": ROOT / "generation_two" / "memory" / "combo_candidates.jsonl",
    "research_report": ROOT / "generation_two" / "reports" / "research_state_report.json",
    "out": ROOT / "generation_two" / "memory" / "field_family_classifier_audit.json",
    "summary_out": ROOT / "generation_two" / "reports" / "field_family_classifier_audit.md",
}

JSONL_INPUTS = {"elite_pool", "family_memory", "quality", "combo_candidates"}
JSON_INPUTS = {"research_report"}

EXPRESSION_KEYS = {
    "expression",
    "template",
    "resolved_expression",
    "candidate_expression",
    "alpha_expression",
}
FIELD_KEYS = {"field", "fields", "data_field", "data_fields"}
FAMILY_KEYS = {"primary_field_family", "field_family"}

IDENTIFIER_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")

NON_FIELD_TOKENS = {
    "abs",
    "add",
    "and",
    "arc_cos",
    "arc_sin",
    "arc_tan",
    "bucket",
    "densify",
    "divide",
    "equal",
    "filter",
    "greater",
    "group_backfill",
    "group_mean",
    "group_neutralize",
    "group_rank",
    "group_zscore",
    "if_else",
    "inverse",
    "less",
    "log",
    "max",
    "mean",
    "min",
    "multiply",
    "nan_mask",
    "normalize",
    "not",
    "or",
    "power",
    "quantile",
    "rank",
    "regression_neut",
    "regression_proj",
    "reverse",
    "scale",
    "signed_power",
    "sign",
    "sqrt",
    "subtract",
    "trade_when",
    "ts_arg_max",
    "ts_arg_min",
    "ts_av_diff",
    "ts_backfill",
    "ts_corr",
    "ts_count_nans",
    "ts_covariance",
    "ts_delta",
    "ts_delay",
    "ts_ir",
    "ts_kurtosis",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_product",
    "ts_rank",
    "ts_regression",
    "ts_scale",
    "ts_skewness",
    "ts_std_dev",
    "ts_step",
    "ts_sum",
    "ts_zscore",
    "vec_avg",
    "vec_sum",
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


def build_field_family_audit(
    *,
    paths: Dict[str, str | Path],
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    input_status: Dict[str, Dict[str, Any]] = {}
    records_by_source: Dict[str, List[Dict[str, Any]]] = {}

    for name in sorted(JSONL_INPUTS):
        records, status = safe_read_jsonl(paths[name])
        input_status[name] = status
        records_by_source[name] = _audit_records_from_jsonl(name, records)

    for name in sorted(JSON_INPUTS):
        payload, status = safe_read_json(paths[name])
        input_status[name] = status
        records_by_source[name] = _audit_records_from_json(name, payload)

    audited_records = [record for records in records_by_source.values() for record in records]
    field_counter: Counter[str] = Counter()
    before_counter: Counter[str] = Counter()
    after_counter: Counter[str] = Counter()
    source_summaries: Dict[str, Dict[str, Any]] = {}
    reclassified_examples: List[Dict[str, Any]] = []
    remaining_unknown_examples: List[Dict[str, Any]] = []
    changed_known_examples: List[Dict[str, Any]] = []

    records_with_old_unknown = 0
    reclassified_unknown_to_known = 0
    remaining_unknown = 0
    records_with_after_unknown = 0
    records_with_fields = 0

    for source_name in sorted(records_by_source):
        source_records = records_by_source[source_name]
        summary = _empty_source_summary()
        for record in source_records:
            old_family = record.get("old_family") or UNKNOWN
            fields = _dedupe_ordered(record.get("fields") or [])
            new_family = primary_field_family(fields) if fields else UNKNOWN

            if fields:
                records_with_fields += 1
                field_counter.update(fields)

            old_unknown = _is_unknown_family(old_family)
            if old_unknown:
                records_with_old_unknown += 1
                summary["records_with_old_unknown_family"] += 1
            if new_family == UNKNOWN:
                records_with_after_unknown += 1

            before_counter[old_family] += 1
            after_counter[new_family] += 1
            summary["family_distribution_before"][old_family] += 1
            summary["family_distribution_after"][new_family] += 1

            if old_unknown and new_family != UNKNOWN:
                reclassified_unknown_to_known += 1
                summary["records_reclassified_from_unknown_to_known"] += 1
                _append_example(
                    reclassified_examples,
                    _example(record, old_family, new_family),
                )
            elif old_unknown:
                remaining_unknown += 1
                summary["remaining_unknown"] += 1
                _append_example(
                    remaining_unknown_examples,
                    _example(record, old_family, new_family),
                )
            elif old_family != new_family and new_family != UNKNOWN:
                _append_example(
                    changed_known_examples,
                    _example(record, old_family, new_family),
                )

            summary["total_records_scanned"] += 1
            if fields:
                summary["records_with_extractable_fields"] += 1
            if new_family == UNKNOWN:
                summary["records_with_after_unknown_family"] += 1

        source_summaries[source_name] = _finalize_source_summary(summary)

    unique_fields = sorted(field_counter)
    field_family_distribution = _ordered_counter(classify_field_family(field) for field in unique_fields)
    unknown_field_examples = [
        field for field in unique_fields if classify_field_family(field) == UNKNOWN
    ][:20]

    counts = {
        "total_records_scanned": len(audited_records),
        "records_with_extractable_fields": records_with_fields,
        "records_with_old_unknown_family": records_with_old_unknown,
        "records_reclassified_from_unknown_to_known": reclassified_unknown_to_known,
        "remaining_unknown": remaining_unknown,
        "records_with_after_unknown_family": records_with_after_unknown,
        "unique_candidate_fields": len(unique_fields),
        "known_candidate_fields": sum(1 for field in unique_fields if classify_field_family(field) != UNKNOWN),
        "unknown_candidate_fields": sum(1 for field in unique_fields if classify_field_family(field) == UNKNOWN),
    }

    return {
        "generated_at": generated_at(seed),
        "audit_version": AUDIT_VERSION,
        "classifier": {
            "module": "generation_two.core.field_family_classifier",
            "function": "classify_field_family",
            "canonical_families": list(CANONICAL_FAMILIES),
        },
        "input_file_status": input_status,
        "input_file_counts": summarize_input_file_counts(input_status),
        "counts": counts,
        "family_distribution_before": _ordered_counter_from_counter(before_counter),
        "family_distribution_after": _ordered_counter_from_counter(after_counter),
        "candidate_field_summary": {
            "unique_candidate_fields": len(unique_fields),
            "field_family_distribution": field_family_distribution,
            "unknown_field_examples": unknown_field_examples,
            "top_candidate_fields": _top_counter(field_counter, limit=20),
        },
        "source_summaries": source_summaries,
        "reclassified_examples": reclassified_examples,
        "remaining_unknown_examples": remaining_unknown_examples,
        "changed_known_family_examples": changed_known_examples,
        "risk_warnings": _risk_warnings(input_status, counts),
        "recommended_actions": _recommended_actions(counts),
    }


def render_markdown_summary(report: Dict[str, Any]) -> str:
    counts = report.get("counts") or {}
    lines = [
        "# Field Family Classifier Audit",
        "",
        "## Counts",
        "",
        f"- total_records_scanned: {counts.get('total_records_scanned', 0)}",
        f"- records_with_old_unknown_family: {counts.get('records_with_old_unknown_family', 0)}",
        f"- records_reclassified_from_unknown_to_known: {counts.get('records_reclassified_from_unknown_to_known', 0)}",
        f"- remaining_unknown: {counts.get('remaining_unknown', 0)}",
        f"- records_with_after_unknown_family: {counts.get('records_with_after_unknown_family', 0)}",
        f"- unique_candidate_fields: {counts.get('unique_candidate_fields', 0)}",
        "",
        "## Input Status",
        "",
    ]
    for name, status in sorted((report.get("input_file_status") or {}).items()):
        detail = str(status.get("status", "unknown"))
        if status.get("record_count") is not None:
            detail += f", records={status.get('record_count', 0)}"
        if status.get("malformed_lines"):
            detail += f", malformed_lines={status['malformed_lines']}"
        if status.get("skipped_lines"):
            detail += f", skipped_lines={status['skipped_lines']}"
        lines.append(f"- {name}: {detail}")

    lines.extend(["", "## Family Distribution Before", ""])
    lines.extend(_markdown_counter(report.get("family_distribution_before")))
    lines.extend(["", "## Family Distribution After", ""])
    lines.extend(_markdown_counter(report.get("family_distribution_after")))
    lines.extend(["", "## Source Summaries", ""])
    for source, summary in sorted((report.get("source_summaries") or {}).items()):
        lines.append(
            "- "
            f"{source}: scanned={summary.get('total_records_scanned', 0)}, "
            f"old_unknown={summary.get('records_with_old_unknown_family', 0)}, "
            f"reclassified={summary.get('records_reclassified_from_unknown_to_known', 0)}, "
            f"remaining_unknown={summary.get('remaining_unknown', 0)}"
        )

    lines.extend(["", "## Reclassified Examples", ""])
    examples = report.get("reclassified_examples") or []
    if not examples:
        lines.append("- None.")
    else:
        for item in examples[:10]:
            lines.append(
                "- "
                f"{item.get('source')}:{item.get('record_index')} "
                f"{item.get('old_family')} -> {item.get('new_family')} "
                f"fields={', '.join(item.get('fields') or [])}"
            )

    lines.extend(["", "## Remaining Unknown Examples", ""])
    unknown_examples = report.get("remaining_unknown_examples") or []
    if not unknown_examples:
        lines.append("- None.")
    else:
        for item in unknown_examples[:10]:
            fields = ", ".join(item.get("fields") or [])
            lines.append(f"- {item.get('source')}:{item.get('record_index')} fields={fields or 'none'}")

    lines.extend(["", "## Recommended Actions", ""])
    actions = report.get("recommended_actions") or ["No action generated."]
    lines.extend(f"- {action}" for action in actions)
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit sidecar field-family coverage.")
    parser.add_argument("--elite-pool", default=str(DEFAULTS["elite_pool"]))
    parser.add_argument("--family-memory", default=str(DEFAULTS["family_memory"]))
    parser.add_argument("--quality", default=str(DEFAULTS["quality"]))
    parser.add_argument("--combo-candidates", default=str(DEFAULTS["combo_candidates"]))
    parser.add_argument("--research-report", default=str(DEFAULTS["research_report"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    paths = {
        "elite_pool": args.elite_pool,
        "family_memory": args.family_memory,
        "quality": args.quality,
        "combo_candidates": args.combo_candidates,
        "research_report": args.research_report,
    }
    report = build_field_family_audit(paths=paths, seed=args.seed)
    write_json(args.out, report)
    write_text(args.summary_out, render_markdown_summary(report))
    print(f"Field family classifier audit written: {args.out}")
    print(f"Field family classifier audit summary written: {args.summary_out}")
    print(f"Old unknown count: {report['counts']['records_with_old_unknown_family']}")
    print(f"Reclassified count: {report['counts']['records_reclassified_from_unknown_to_known']}")
    print(f"Remaining unknown count: {report['counts']['remaining_unknown']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def extract_candidate_fields(record: Dict[str, Any]) -> List[str]:
    fields: List[str] = []
    for key in FIELD_KEYS:
        fields.extend(_string_list(record.get(key)))
    for key in EXPRESSION_KEYS:
        value = record.get(key)
        if isinstance(value, str):
            fields.extend(extract_fields_from_expression(value))
    return _dedupe_ordered(fields)


def extract_fields_from_expression(expression: str) -> List[str]:
    function_names = {
        match.group(1).lower()
        for match in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", expression)
    }
    fields: List[str] = []
    for token in IDENTIFIER_RE.findall(expression):
        normalized = token.strip().lower()
        if not _looks_like_field(normalized, function_names):
            continue
        fields.append(normalized)
    return _dedupe_ordered(fields)


def _looks_like_field(token: str, function_names: set[str]) -> bool:
    if not token or token in function_names or token in NON_FIELD_TOKENS:
        return False
    if token.startswith("operator") or token.startswith("data_field"):
        return False
    if token in {"nan", "true", "false", "none", "null"}:
        return False
    if token.upper() == token:
        return False
    if "_" not in token and token not in {"open", "high", "low", "close", "volume", "vwap", "returns"}:
        return False
    return True


def _audit_records_from_jsonl(source: str, records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        result.append(_audit_record(source, index, record))
    return result


def _audit_records_from_json(source: str, payload: Any) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for index, record in enumerate(_iter_alpha_like_dicts(payload), start=1):
        result.append(_audit_record(source, index, record))
    return result


def _audit_record(source: str, index: int, record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source": source,
        "record_index": index,
        "record_id": _record_id(record),
        "old_family": _old_family(record),
        "fields": extract_candidate_fields(record),
    }


def _iter_alpha_like_dicts(payload: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(payload, list):
        for item in payload:
            yield from _iter_alpha_like_dicts(item)
        return
    if not isinstance(payload, dict):
        return
    if any(key in payload for key in EXPRESSION_KEYS | FIELD_KEYS | FAMILY_KEYS):
        yield payload
    for value in payload.values():
        if isinstance(value, (dict, list)):
            yield from _iter_alpha_like_dicts(value)


def _old_family(record: Dict[str, Any]) -> str:
    for key in FAMILY_KEYS:
        value = record.get(key)
        if value not in (None, ""):
            return str(value)
    families = record.get("field_families")
    values = _string_list(families)
    if values:
        return values[0]
    return UNKNOWN


def _record_id(record: Dict[str, Any]) -> Optional[str]:
    for key in ("alpha_id", "source_row_id", "combo_candidate_id", "kept_seed_id", "structure_family_key"):
        value = record.get(key)
        if value not in (None, ""):
            return str(value)
    return None


def _is_unknown_family(value: Any) -> bool:
    text = str(value or "").strip().lower()
    return text in {"", UNKNOWN, "unknown_field_family", "unknown field family"}


def _example(record: Dict[str, Any], old_family: str, new_family: str) -> Dict[str, Any]:
    return {
        "source": record.get("source"),
        "record_index": record.get("record_index"),
        "record_id": record.get("record_id"),
        "old_family": old_family,
        "new_family": new_family,
        "fields": record.get("fields") or [],
    }


def _append_example(examples: List[Dict[str, Any]], item: Dict[str, Any], limit: int = 20) -> None:
    if len(examples) < limit:
        examples.append(item)


def summarize_input_file_counts(input_status: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    status_counts = Counter(str(status.get("status")) for status in input_status.values())
    return {
        "total_inputs": len(input_status),
        "read_inputs": status_counts.get("ok", 0) + status_counts.get("empty", 0),
        "ok_inputs": status_counts.get("ok", 0),
        "missing_inputs": status_counts.get("missing", 0),
        "empty_inputs": status_counts.get("empty", 0),
        "malformed_inputs": status_counts.get("malformed", 0),
        "malformed_lines": sum(int(status.get("malformed_lines") or 0) for status in input_status.values()),
        "skipped_lines": sum(int(status.get("skipped_lines") or 0) for status in input_status.values()),
    }


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


def _empty_source_summary() -> Dict[str, Any]:
    return {
        "total_records_scanned": 0,
        "records_with_extractable_fields": 0,
        "records_with_old_unknown_family": 0,
        "records_reclassified_from_unknown_to_known": 0,
        "remaining_unknown": 0,
        "records_with_after_unknown_family": 0,
        "family_distribution_before": Counter(),
        "family_distribution_after": Counter(),
    }


def _finalize_source_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(summary)
    result["family_distribution_before"] = _ordered_counter_from_counter(summary["family_distribution_before"])
    result["family_distribution_after"] = _ordered_counter_from_counter(summary["family_distribution_after"])
    return result


def _risk_warnings(input_status: Dict[str, Dict[str, Any]], counts: Dict[str, int]) -> List[str]:
    warnings: List[str] = []
    for name, status in sorted(input_status.items()):
        if status.get("status") in {"missing", "empty", "malformed"}:
            warnings.append(f"{name} is {status['status']}")
        if status.get("malformed_lines"):
            warnings.append(f"{name} skipped {status['malformed_lines']} malformed JSONL line(s)")
    if counts.get("remaining_unknown", 0) > 0:
        warnings.append("Some old unknown field-family records remain unknown after classifier audit")
    if counts.get("records_with_after_unknown_family", 0) > 0:
        warnings.append("Some records still classify to unknown because no known field was extracted")
    return warnings


def _recommended_actions(counts: Dict[str, int]) -> List[str]:
    actions: List[str] = []
    if counts.get("records_reclassified_from_unknown_to_known", 0):
        actions.append("Refresh upstream sidecar labels in a separate explicit task before using them for policy decisions.")
    if counts.get("remaining_unknown", 0):
        actions.append("Review remaining_unknown_examples and add only evidence-backed classifier patterns if needed.")
    if counts.get("records_with_extractable_fields", 0) < counts.get("total_records_scanned", 0):
        actions.append("Improve upstream sidecar records to keep expression, template, or fields when possible.")
    if not actions:
        actions.append("Classifier coverage audit found no old unknown labels requiring reclassification.")
    actions.append("Keep this audit sidecar-only; do not connect it to generation behavior.")
    return actions


def _string_list(value: Any) -> List[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value if item not in (None, "")]
    return [str(value)]


def _dedupe_ordered(values: Sequence[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _ordered_counter(values: Iterable[str]) -> Dict[str, int]:
    return _ordered_counter_from_counter(Counter(str(value) for value in values if value not in (None, "")))


def _ordered_counter_from_counter(counter: Counter[str]) -> Dict[str, int]:
    ordered: Dict[str, int] = {}
    for family in CANONICAL_FAMILIES:
        if counter.get(family):
            ordered[family] = counter[family]
    for key in sorted(counter):
        if key not in ordered and counter[key]:
            ordered[key] = counter[key]
    return ordered


def _top_counter(counter: Counter[str], limit: int = 20) -> Dict[str, int]:
    return {
        key: value
        for key, value in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:limit]
    }


def _markdown_counter(counter: Any) -> List[str]:
    if not isinstance(counter, dict) or not counter:
        return ["- None."]
    return [f"- {key}: {counter[key]}" for key in sorted(counter)]


if __name__ == "__main__":
    raise SystemExit(main())
