"""Build a manual WQ run sheet from seed quality safe queue records.

This is a sidecar-only formatter. It creates CSV/Markdown sheets for manual
WorldQuant Brain simulation and does not call APIs, submit, simulate, or modify
runtime generation behavior.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "queue": ROOT / "generation_two" / "memory" / "seed_quality_safe_sim_queue.jsonl",
    "policy": ROOT / "generation_two" / "memory" / "generation_policy.json",
    "out_csv": ROOT / "generation_two" / "reports" / "seed_quality_manual_run_sheet.csv",
    "out_md": ROOT / "generation_two" / "reports" / "seed_quality_manual_run_sheet.md",
    "entry_csv": ROOT / "generation_two" / "memory" / "seed_quality_result_entry.csv",
}

CSV_COLUMNS = [
    "task_no",
    "safe_queue_id",
    "plan_id",
    "source_alpha_id",
    "source_expression",
    "proposed_variant_expression",
    "variant_type",
    "primary_field_family",
    "structure_family_key",
    "quality_score",
    "risk_score",
    "task_status",
    "status_reason",
    "language",
    "instrument_type",
    "region",
    "universe",
    "delay",
    "neutralization",
    "decay",
    "pasteurization",
    "truncation",
    "variant_sharpe",
    "variant_fitness",
    "variant_returns",
    "variant_turnover",
    "variant_drawdown",
    "variant_margin",
    "variant_long_count",
    "variant_short_count",
    "variant_status",
    "manual_notes",
]

RESULT_COLUMNS = [
    "variant_sharpe",
    "variant_fitness",
    "variant_returns",
    "variant_turnover",
    "variant_drawdown",
    "variant_margin",
    "variant_long_count",
    "variant_short_count",
    "variant_status",
    "manual_notes",
]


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


def build_manual_run_sheet(
    *,
    paths: Dict[str, str | Path],
    max_items: int = 20,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    queue_records, queue_status = safe_read_jsonl(paths["queue"])
    policy_payload, policy_status = safe_read_json(paths["policy"])
    input_status = {"queue": queue_status, "policy": policy_status}
    policy = policy_payload if isinstance(policy_payload, dict) else {}

    skipped_reasons: Counter[str] = Counter()
    eligible: List[Dict[str, Any]] = []
    for index, record in enumerate(queue_records, start=1):
        ok, reason = _eligible_reason(record)
        if not ok:
            skipped_reasons[reason] += 1
            continue
        eligible.append({**record, "_input_index": index})

    selected = sorted(eligible, key=_sort_key)[: max(0, max_items)]
    if len(eligible) > len(selected):
        skipped_reasons["not_selected_due_to_max_items"] += len(eligible) - len(selected)

    rows = [_row(record, index) for index, record in enumerate(selected, start=1)]
    summary = _summary(
        rows=rows,
        total_records=len(queue_records),
        skipped_reasons=skipped_reasons,
        input_status=input_status,
        policy=policy,
        max_items=max_items,
        seed=seed,
    )
    return rows, summary


def render_markdown(rows: Sequence[Dict[str, Any]], summary: Dict[str, Any]) -> str:
    lines = [
        "# Seed Quality Manual WQ Run Sheet",
        "",
        "## Summary",
        "",
        f"- task_count: {len(rows)}",
        f"- total_queue_records_read: {summary.get('total_records_read', 0)}",
        f"- skipped_count: {summary.get('skipped_count', 0)}",
        "- Simulate only, do not Submit Alpha.",
        "- Result fields are intentionally blank for manual entry.",
        "",
        "## Policy Warning",
        "",
    ]
    policy_warnings = [warning for warning in summary.get("risk_warnings", []) if "policy" in warning.lower()]
    if policy_warnings:
        lines.extend(f"- {warning}" for warning in policy_warnings)
    else:
        lines.append("- No policy-blocked warning detected.")
    lines.extend(["", "## Source Alpha Distribution", ""])
    source_distribution = summary.get("source_alpha_distribution") or {}
    if source_distribution:
        lines.extend(f"- {alpha_id}: {source_distribution[alpha_id]}" for alpha_id in sorted(source_distribution))
    else:
        lines.append("- None.")
    lines.extend(["", "## Manual Tasks", ""])
    if not rows:
        lines.append("- No ready manual simulation tasks.")
    for row in rows:
        lines.append(f"### Task {row['task_no']}: {row['safe_queue_id']}")
        lines.append("")
        lines.append(f"- source_alpha_id: {row['source_alpha_id']}")
        lines.append(f"- variant_type: {row['variant_type']}")
        lines.append("- expression_to_paste:")
        lines.append("")
        lines.append("```text")
        lines.append(str(row["proposed_variant_expression"]))
        lines.append("```")
        lines.append("")
        lines.append("- WQ settings:")
        lines.append(f"  - language: {row['language']}")
        lines.append(f"  - instrument_type: {row['instrument_type']}")
        lines.append(f"  - region: {row['region']}")
        lines.append(f"  - universe: {row['universe']}")
        lines.append(f"  - delay: {row['delay']}")
        lines.append(f"  - neutralization: {row['neutralization']}")
        lines.append(f"  - decay: {row['decay']}")
        lines.append(f"  - pasteurization: {row['pasteurization']}")
        lines.append(f"  - truncation: {row['truncation']}")
        lines.append(f"- risk_warning: {_risk_warning(row)}")
        lines.append("- result_fields_to_fill: variant_sharpe, variant_fitness, variant_returns, variant_turnover, variant_drawdown, variant_margin, variant_long_count, variant_short_count, variant_status, manual_notes")
        lines.append("- warning: Simulate only, do not Submit Alpha.")
        lines.append("")
    lines.extend(["## Result Entry Fields", ""])
    lines.extend(f"- {column}" for column in RESULT_COLUMNS)
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in summary.get("risk_warnings", []))
    lines.append("")
    return "\n".join(lines)


def write_csv(path: str | Path, rows: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows([{column: row.get(column, "") for column in CSV_COLUMNS} for row in rows])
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
    parser = argparse.ArgumentParser(description="Build seed quality manual WQ run sheet.")
    parser.add_argument("--queue", default=str(DEFAULTS["queue"]))
    parser.add_argument("--policy", default=str(DEFAULTS["policy"]))
    parser.add_argument("--out-csv", default=str(DEFAULTS["out_csv"]))
    parser.add_argument("--out-md", default=str(DEFAULTS["out_md"]))
    parser.add_argument("--entry-csv", default=str(DEFAULTS["entry_csv"]))
    parser.add_argument("--max-items", type=int, default=20)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    rows, summary = build_manual_run_sheet(
        paths={"queue": args.queue, "policy": args.policy},
        max_items=args.max_items,
        seed=args.seed,
    )
    write_csv(args.out_csv, rows)
    write_csv(args.entry_csv, rows)
    write_text(args.out_md, render_markdown(rows, summary))
    print(f"Seed quality manual run sheet CSV written: {args.out_csv}")
    print(f"Seed quality manual run sheet Markdown written: {args.out_md}")
    print(f"Seed quality result entry CSV written: {args.entry_csv}")
    print(f"Task count: {summary['task_count']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _eligible_reason(record: Dict[str, Any]) -> Tuple[bool, str]:
    if not record.get("safe_queue_id"):
        return False, "missing_safe_queue_id"
    if not record.get("source_alpha_id"):
        return False, "missing_source_alpha_id"
    if not record.get("proposed_variant_expression"):
        return False, "missing_proposed_variant_expression"
    if record.get("safety_validation_status") != "safe_to_test_later":
        return False, "not_safe_to_test_later"
    if record.get("auto_submit_allowed") is not False:
        return False, "auto_submit_allowed_not_false"
    if record.get("auto_simulate_allowed") is not False:
        return False, "auto_simulate_allowed_not_false"
    if record.get("do_not_submit_directly") is not True:
        return False, "do_not_submit_directly_not_true"
    return True, ""


def _row(record: Dict[str, Any], task_no: int) -> Dict[str, Any]:
    settings = _settings(record)
    row = {
        "task_no": task_no,
        "safe_queue_id": record.get("safe_queue_id", ""),
        "plan_id": record.get("plan_id", ""),
        "source_alpha_id": record.get("source_alpha_id", ""),
        "source_expression": record.get("source_expression", ""),
        "proposed_variant_expression": record.get("proposed_variant_expression", ""),
        "variant_type": record.get("variant_type", ""),
        "primary_field_family": record.get("primary_field_family", ""),
        "structure_family_key": record.get("structure_family_key", ""),
        "quality_score": _blank_none(record.get("quality_score")),
        "risk_score": _blank_none(record.get("risk_score")),
        "task_status": "READY_TO_SIMULATE",
        "status_reason": "manual simulate only; do not submit directly",
        "language": "Fast Expression",
        "instrument_type": "Equity",
        "region": settings["region"],
        "universe": settings["universe"],
        "delay": settings["delay"],
        "neutralization": settings["neutralization"],
        "decay": settings["decay"],
        "pasteurization": settings["pasteurization"],
        "truncation": settings["truncation"],
        "variant_sharpe": "",
        "variant_fitness": "",
        "variant_returns": "",
        "variant_turnover": "",
        "variant_drawdown": "",
        "variant_margin": "",
        "variant_long_count": "",
        "variant_short_count": "",
        "variant_status": "pending_manual_entry",
        "manual_notes": "",
    }
    return row


def _settings(record: Dict[str, Any]) -> Dict[str, Any]:
    source = {}
    for key in ("wq_settings", "proposed_settings", "source_settings", "current_settings", "settings"):
        if isinstance(record.get(key), dict):
            source = record[key]
            break
    neutralization = source.get("neutralization")
    if neutralization not in {"SUBINDUSTRY", "SECTOR"}:
        neutralization = "SECTOR"
    return {
        "region": source.get("region") or "USA",
        "universe": source.get("universe") or "TOP3000",
        "delay": source.get("delay") if source.get("delay") not in (None, "") else 1,
        "neutralization": neutralization,
        "decay": source.get("decay") if source.get("decay") not in (None, "") else 0,
        "pasteurization": source.get("pasteurization") or "On",
        "truncation": source.get("truncation") if source.get("truncation") not in (None, "") else 0.08,
    }


def _summary(
    *,
    rows: Sequence[Dict[str, Any]],
    total_records: int,
    skipped_reasons: Counter[str],
    input_status: Dict[str, Dict[str, Any]],
    policy: Dict[str, Any],
    max_items: int,
    seed: Optional[int],
) -> Dict[str, Any]:
    warnings = _input_warnings(input_status)
    if policy.get("policy_status") == "blocked" or policy.get("delay_generation_integration"):
        warnings.append("policy blocked; manual simulation only; do not integrate generation.")
    warnings.append("Manual simulate only; do not submit Alpha.")
    warnings.append("No API, submission, simulation, database, or runtime generation action was performed.")
    return {
        "generated_at": generated_at(seed),
        "task_count": len(rows),
        "total_records_read": total_records,
        "skipped_count": sum(skipped_reasons.values()),
        "skipped_reasons": {key: skipped_reasons[key] for key in sorted(skipped_reasons)},
        "source_alpha_distribution": _counter(row.get("source_alpha_id") for row in rows),
        "input_file_status": input_status,
        "max_items": max_items,
        "risk_warnings": _dedupe_sorted(warnings),
    }


def _sort_key(record: Dict[str, Any]) -> Tuple[str, str, str]:
    return (
        str(record.get("safe_queue_id") or ""),
        str(record.get("source_alpha_id") or ""),
        str(record.get("plan_id") or ""),
    )


def _risk_warning(row: Dict[str, Any]) -> str:
    risk = _number(row.get("risk_score"))
    warnings = ["manual simulation only"]
    if risk is not None and risk > 0.6:
        warnings.append("high source risk score")
    warnings.append("do not submit directly")
    return "; ".join(warnings)


def _input_warnings(input_status: Dict[str, Dict[str, Any]]) -> List[str]:
    warnings: List[str] = []
    for name, status in sorted(input_status.items()):
        if status.get("status") in {"missing", "empty", "malformed"}:
            warnings.append(f"{name} is {status.get('status')}")
        if status.get("malformed_lines"):
            warnings.append(f"{name} skipped {status.get('malformed_lines')} malformed JSONL line(s)")
    return warnings


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


def _counter(values: Sequence[Any]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for value in values:
        if value not in (None, ""):
            counter[str(value)] += 1
    return {key: counter[key] for key in sorted(counter)}


def _dedupe_sorted(values: Sequence[str]) -> List[str]:
    return sorted({str(value) for value in values if value})


def _blank_none(value: Any) -> Any:
    return "" if value is None else value


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
