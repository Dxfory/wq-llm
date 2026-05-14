"""Compare manually entered settings variant results against baselines."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "results": ROOT / "generation_two" / "memory" / "settings_variant_result_template.jsonl",
    "out_json": ROOT / "generation_two" / "reports" / "settings_variant_comparison_report.json",
    "out_md": ROOT / "generation_two" / "reports" / "settings_variant_comparison_summary.md",
}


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


def compare_results(*, results_path: str | Path, seed: Optional[int] = None) -> Dict[str, Any]:
    records, status = safe_read_jsonl(results_path)
    comparisons = [compare_record(record) for record in sorted(records, key=_row_sort_key)]
    completed = [item for item in comparisons if item["is_completed"]]
    counts = Counter(item["classification"] for item in comparisons)
    helped = _settings_patterns_that_helped(comparisons)
    report = {
        "generated_at": generated_at(seed),
        "input_file_status": {"results": status},
        "total_rows": len(records),
        "completed_rows": len(completed),
        "improved_count": counts.get("improved", 0),
        "mixed_count": counts.get("mixed", 0),
        "worse_count": counts.get("worse", 0),
        "insufficient_count": counts.get("insufficient_data", 0),
        "comparisons": comparisons,
        "best_variants": _best_variants(comparisons),
        "variants_to_reject": _variants_to_reject(comparisons),
        "settings_patterns_that_helped": helped,
        "risk_warnings": [
            "Manual result intake only; no API, submission, simulation, database, or runtime generation action was performed.",
            "Pending rows are not treated as improved evidence.",
        ],
    }
    return report


def compare_record(record: Dict[str, Any]) -> Dict[str, Any]:
    baseline_sharpe = _number(record.get("baseline_sharpe"))
    baseline_fitness = _number(record.get("baseline_fitness"))
    baseline_returns = _number(record.get("baseline_returns"))
    baseline_turnover = _number(record.get("baseline_turnover"))
    variant_sharpe = _number(record.get("variant_sharpe"))
    variant_fitness = _number(record.get("variant_fitness"))
    variant_returns = _number(record.get("variant_returns"))
    variant_turnover = _number(record.get("variant_turnover"))
    variant_drawdown = _number(record.get("variant_drawdown"))
    completed = variant_sharpe is not None or variant_fitness is not None

    flags = {
        "sharpe_improved": _improved(variant_sharpe, baseline_sharpe),
        "fitness_improved": _improved(variant_fitness, baseline_fitness),
        "returns_improved": _improved(variant_returns, baseline_returns),
        "turnover_reasonable": _turnover_reasonable(variant_turnover, baseline_turnover),
        "drawdown_reasonable": _drawdown_reasonable(variant_drawdown, variant_returns),
    }
    reasons: List[str] = []
    if not completed:
        classification = "insufficient_data"
        reasons.append("pending_manual_entry")
    elif baseline_sharpe is None and baseline_fitness is None:
        classification = "insufficient_data"
        reasons.append("missing_baseline_sharpe_and_fitness")
    else:
        positive_flags = sum(1 for value in flags.values() if value is True)
        negative_flags = sum(1 for value in flags.values() if value is False)
        if flags["sharpe_improved"] is True and flags["fitness_improved"] is True and negative_flags == 0:
            classification = "improved"
            reasons.append("sharpe_and_fitness_improved")
        elif negative_flags >= 2 and flags["sharpe_improved"] is False and flags["fitness_improved"] is False:
            classification = "worse"
            reasons.append("sharpe_and_fitness_worse")
        elif positive_flags > 0 and negative_flags > 0:
            classification = "mixed"
            reasons.append("mixed_metric_changes")
        elif positive_flags > 0:
            classification = "mixed"
            reasons.append("partial_improvement")
        else:
            classification = "insufficient_data"
            reasons.append("not_enough_comparable_metrics")
    return {
        "queue_id": record.get("queue_id"),
        "alpha_id": record.get("alpha_id"),
        "source_run_plan_id": record.get("source_run_plan_id"),
        "proposed_settings": record.get("proposed_settings") if isinstance(record.get("proposed_settings"), dict) else {},
        "baseline": {
            "sharpe": baseline_sharpe,
            "fitness": baseline_fitness,
            "returns": baseline_returns,
            "turnover": baseline_turnover,
        },
        "variant": {
            "sharpe": variant_sharpe,
            "fitness": variant_fitness,
            "returns": variant_returns,
            "turnover": variant_turnover,
            "drawdown": variant_drawdown,
            "margin": _number(record.get("variant_margin")),
            "long_count": _number(record.get("variant_long_count")),
            "short_count": _number(record.get("variant_short_count")),
        },
        "improvement_flags": flags,
        "classification": classification,
        "classification_reasons": reasons,
        "is_completed": completed,
        "manual_notes": record.get("manual_notes") or "",
    }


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


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Settings Variant Comparison Summary",
        "",
        "## Counts",
        "",
        f"- total_rows: {report.get('total_rows', 0)}",
        f"- completed_rows: {report.get('completed_rows', 0)}",
        f"- improved_count: {report.get('improved_count', 0)}",
        f"- mixed_count: {report.get('mixed_count', 0)}",
        f"- worse_count: {report.get('worse_count', 0)}",
        f"- insufficient_count: {report.get('insufficient_count', 0)}",
        "",
        "## Best Variants",
        "",
    ]
    best = report.get("best_variants") or []
    lines.extend(_variant_lines(best))
    lines.extend(["", "## Variants To Reject", ""])
    lines.extend(_variant_lines(report.get("variants_to_reject") or []))
    lines.extend(["", "## Settings Patterns That Helped", ""])
    lines.extend(_pattern_lines(report.get("settings_patterns_that_helped") or []))
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in report.get("risk_warnings", []))
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare manually filled settings variant results against baselines.")
    parser.add_argument("--results", default=str(DEFAULTS["results"]))
    parser.add_argument("--out-json", default=str(DEFAULTS["out_json"]))
    parser.add_argument("--out-md", default=str(DEFAULTS["out_md"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    report = compare_results(results_path=args.results, seed=args.seed)
    write_json(args.out_json, report)
    write_text(args.out_md, render_markdown(report))
    print(f"Settings variant comparison report written: {args.out_json}")
    print(f"Settings variant comparison summary written: {args.out_md}")
    print(f"Total rows: {report['total_rows']}")
    print(f"Completed rows: {report['completed_rows']}")
    print(f"Improved count: {report['improved_count']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _improved(variant: Optional[float], baseline: Optional[float]) -> Optional[bool]:
    if variant is None or baseline is None:
        return None
    return variant > baseline


def _turnover_reasonable(variant: Optional[float], baseline: Optional[float]) -> Optional[bool]:
    if variant is None:
        return None
    if variant < 0.005 or variant > 0.8:
        return False
    if baseline is not None and variant > max(0.8, baseline * 2.0):
        return False
    return True


def _drawdown_reasonable(drawdown: Optional[float], returns: Optional[float]) -> Optional[bool]:
    if drawdown is None:
        return None
    if drawdown < 0:
        return False
    if drawdown > 0.3:
        return False
    if returns is not None and returns > 0 and drawdown > max(0.2, returns * 4):
        return False
    return True


def _best_variants(comparisons: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    improved = [item for item in comparisons if item.get("classification") == "improved"]
    ranked = sorted(
        improved,
        key=lambda item: (
            -(_number(item.get("variant", {}).get("sharpe")) or 0.0),
            -(_number(item.get("variant", {}).get("fitness")) or 0.0),
            str(item.get("queue_id") or ""),
        ),
    )
    return [_compact_variant(item) for item in ranked[:10]]


def _variants_to_reject(comparisons: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    worse = [item for item in comparisons if item.get("classification") == "worse"]
    ranked = sorted(worse, key=lambda item: (str(item.get("alpha_id") or ""), str(item.get("queue_id") or "")))
    return [_compact_variant(item) for item in ranked[:10]]


def _settings_patterns_that_helped(comparisons: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    counter: Counter[str] = Counter()
    for item in comparisons:
        if item.get("classification") != "improved":
            continue
        settings = item.get("proposed_settings") or {}
        key = _settings_key(settings)
        counter[key] += 1
    return [{"settings_pattern": key, "improved_count": counter[key]} for key in sorted(counter, key=lambda key: (-counter[key], key))]


def _settings_key(settings: Dict[str, Any]) -> str:
    return "; ".join(f"{key}={settings.get(key)}" for key in sorted(settings))


def _compact_variant(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "queue_id": item.get("queue_id"),
        "alpha_id": item.get("alpha_id"),
        "source_run_plan_id": item.get("source_run_plan_id"),
        "classification": item.get("classification"),
        "variant_sharpe": item.get("variant", {}).get("sharpe"),
        "variant_fitness": item.get("variant", {}).get("fitness"),
        "proposed_settings": item.get("proposed_settings"),
    }


def _variant_lines(items: Sequence[Dict[str, Any]]) -> List[str]:
    if not items:
        return ["- None."]
    return [
        f"- {item.get('queue_id')}: alpha_id={item.get('alpha_id')}, sharpe={item.get('variant_sharpe')}, fitness={item.get('variant_fitness')}"
        for item in items
    ]


def _pattern_lines(items: Sequence[Dict[str, Any]]) -> List[str]:
    if not items:
        return ["- None."]
    return [f"- {item['settings_pattern']}: improved_count={item['improved_count']}" for item in items]


def _row_sort_key(record: Dict[str, Any]) -> Tuple[str, str]:
    return (str(record.get("queue_id") or ""), str(record.get("alpha_id") or ""))


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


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
