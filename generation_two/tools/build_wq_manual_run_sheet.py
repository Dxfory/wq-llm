# generation_two/tools/build_wq_manual_run_sheet.py
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


FORBIDDEN_OPERATORS = [
    "quantile",
    "trade_when",
    "self_corr",
    "ts_backfill",
    "bucket",
    "group_",
    "vec_",
    "reduce_",
    "power",
    "signed_power",
]

DEFAULT_BLOCKED_FIELDS = [
    # Confirmed unavailable in the current WQ USA/D1/TOP3000 page by manual test.
    "fnd44_cashflow_accruals",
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


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []

    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                print(f"[WARN] Skip malformed JSONL line {line_no}: {path}")
                continue
            if isinstance(obj, dict):
                records.append(obj)
            else:
                print(f"[WARN] Skip non-object JSONL line {line_no}: {path}")
    return records


def safe_get(record: Dict[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return default


def settings_value(settings: Dict[str, Any], key: str, default: Any = "") -> Any:
    if not isinstance(settings, dict):
        return default
    return settings.get(key, default)


def expression_text(record: Dict[str, Any]) -> str:
    return str(safe_get(record, "expression", "template", default="")).strip()


def contains_forbidden_operator(expr: str) -> Tuple[bool, List[str]]:
    lowered = expr.lower()
    hits = []
    for op in FORBIDDEN_OPERATORS:
        if op.endswith("_"):
            if op in lowered:
                hits.append(op)
        else:
            if re.search(rf"\b{re.escape(op)}\s*\(", lowered) or op in lowered:
                hits.append(op)
    return bool(hits), hits


def contains_blocked_field(expr: str, blocked_fields: Iterable[str]) -> Tuple[bool, List[str]]:
    lowered = expr.lower()
    hits = [field for field in blocked_fields if field.lower() in lowered]
    return bool(hits), hits


def classify_task(record: Dict[str, Any], blocked_fields: Iterable[str]) -> Tuple[str, str]:
    expr = expression_text(record)

    if not expr:
        return "BLOCKED", "missing expression/template"

    proposed = record.get("proposed_settings")
    if not isinstance(proposed, dict) or not proposed:
        return "BLOCKED", "missing proposed_settings"

    has_forbidden, forbidden_hits = contains_forbidden_operator(expr)
    if has_forbidden:
        return "BLOCKED_FORBIDDEN_OPERATOR", "forbidden operator: " + ",".join(forbidden_hits)

    has_blocked_field, field_hits = contains_blocked_field(expr, blocked_fields)
    if has_blocked_field:
        return "SKIP_INVALID_FIELD", "known invalid field in current WQ environment: " + ",".join(field_hits)

    if bool(record.get("auto_submit_allowed")):
        return "BLOCKED", "auto_submit_allowed should not be true"

    return "READY_TO_SIMULATE", "manual simulate only; do not submit yet"


def sort_key(record: Dict[str, Any]) -> Tuple[int, str]:
    # Prefer cleaner known-good groups first.
    expr = expression_text(record).lower()
    qid = str(record.get("queue_id", ""))

    if "fnd44_cashflow_accruals" in expr:
        priority = 90
    elif "anl10_cpsfq1_smart_ests" in expr:
        priority = 10
    elif "anl14_actvalue_cfps" in expr:
        priority = 20
    elif "pred_surps" in expr:
        priority = 30
    elif "anti_pollution" in expr:
        priority = 40
    else:
        priority = 50

    return priority, qid


def build_rows(records: List[Dict[str, Any]], blocked_fields: Iterable[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for i, record in enumerate(sorted(records, key=sort_key), 1):
        proposed = record.get("proposed_settings") or {}
        current = record.get("current_settings") or {}
        status, reason = classify_task(record, blocked_fields)

        rows.append(
            {
                "task_no": i,
                "queue_id": record.get("queue_id", ""),
                "alpha_id": record.get("alpha_id", ""),
                "task_status": status,
                "status_reason": reason,
                "expression": expression_text(record),
                "proposed_decay": settings_value(proposed, "decay"),
                "proposed_neutralization": settings_value(proposed, "neutralization"),
                "proposed_pasteurization": settings_value(proposed, "pasteurization"),
                "proposed_truncation": settings_value(proposed, "truncation"),
                "current_decay": settings_value(current, "decay"),
                "current_neutralization": settings_value(current, "neutralization"),
                "current_pasteurization": settings_value(current, "pasteurization"),
                "current_truncation": settings_value(current, "truncation"),
                "baseline_sharpe": record.get("baseline_sharpe", ""),
                "baseline_fitness": record.get("baseline_fitness", ""),
                "baseline_returns": record.get("baseline_returns", ""),
                "baseline_turnover": record.get("baseline_turnover", ""),
                "baseline_quality_score": record.get("baseline_quality_score", ""),
                "baseline_risk_score": record.get("baseline_risk_score", ""),
                "wq_action": "Simulate only; do not Submit Alpha",
                "submit_rule": (
                    "Only consider manual Submit after simulation result improves Sharpe/Fitness, "
                    "does not create unacceptable turnover/drawdown, and passes WQ Check Submission."
                ),
                "variant_sharpe": "",
                "variant_fitness": "",
                "variant_returns": "",
                "variant_turnover": "",
                "variant_drawdown": "",
                "variant_margin": "",
                "variant_long_count": "",
                "variant_short_count": "",
                "variant_status": "pending_manual_entry" if status == "READY_TO_SIMULATE" else "failed",
                "manual_notes": "" if status == "READY_TO_SIMULATE" else reason,
            }
        )

    return rows


def write_csv(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else [
        "task_no",
        "queue_id",
        "alpha_id",
        "task_status",
        "status_reason",
        "expression",
    ]

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: List[Dict[str, Any]], out_md: Path) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)

    ready = [r for r in rows if r["task_status"] == "READY_TO_SIMULATE"]
    skipped = [r for r in rows if r["task_status"] != "READY_TO_SIMULATE"]

    lines: List[str] = []
    lines.append("# WQ Manual Settings Variant Run Sheet")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Total tasks: {len(rows)}")
    lines.append(f"- Ready to simulate: {len(ready)}")
    lines.append(f"- Skipped / blocked: {len(skipped)}")
    lines.append("")
    lines.append("## Global Rules")
    lines.append("")
    lines.append("- Use WorldQuant Brain **Simulate** only.")
    lines.append("- Do **not** click Submit Alpha during this experiment.")
    lines.append("- Keep Region = USA, Delay = 1, Universe = TOP3000 unless the original alpha requires otherwise.")
    lines.append("- Fill only variant result fields after simulation.")
    lines.append("- If WQ reports invalid data field, mark the row as failed and leave metrics blank.")
    lines.append("- Percent values should be written as decimals: 4.8% -> 0.048.")
    lines.append("")

    if skipped:
        lines.append("## Skipped / Blocked Tasks")
        lines.append("")
        for r in skipped:
            lines.append(f"### {r['queue_id']} / {r['alpha_id']}")
            lines.append("")
            lines.append(f"- Status: `{r['task_status']}`")
            lines.append(f"- Reason: {r['status_reason']}")
            lines.append(f"- Expression: `{r['expression']}`")
            lines.append("")

    lines.append("## Ready Tasks")
    lines.append("")
    for r in ready:
        lines.append(f"### Task {r['task_no']}: {r['queue_id']} / {r['alpha_id']}")
        lines.append("")
        lines.append("Paste this expression into WQ Simulate:")
        lines.append("")
        lines.append("```text")
        lines.append(str(r["expression"]))
        lines.append("```")
        lines.append("")
        lines.append("Settings:")
        lines.append("")
        lines.append(f"- Decay: `{r['proposed_decay']}`")
        lines.append(f"- Neutralization: `{r['proposed_neutralization']}`")
        lines.append(f"- Pasteurization: `{r['proposed_pasteurization']}`")
        lines.append(f"- Truncation: `{r['proposed_truncation']}`")
        lines.append("")
        lines.append("Baseline:")
        lines.append("")
        lines.append(f"- Sharpe: `{r['baseline_sharpe']}`")
        lines.append(f"- Fitness: `{r['baseline_fitness']}`")
        lines.append(f"- Returns: `{r['baseline_returns']}`")
        lines.append(f"- Turnover: `{r['baseline_turnover']}`")
        lines.append("")
        lines.append("After simulation, fill:")
        lines.append("")
        lines.append("- variant_sharpe")
        lines.append("- variant_fitness")
        lines.append("- variant_returns")
        lines.append("- variant_turnover")
        lines.append("- variant_drawdown")
        lines.append("- variant_margin")
        lines.append("- variant_long_count")
        lines.append("- variant_short_count")
        lines.append("- variant_status = completed")
        lines.append("- manual_notes")
        lines.append("")
        lines.append("Submit rule:")
        lines.append("")
        lines.append("> Do not submit unless the variant clearly improves quality and passes WQ Check Submission.")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a WQ manual run sheet for settings variants.")
    parser.add_argument(
        "--queue",
        default="generation_two/memory/settings_variant_manual_sim_queue.jsonl",
        help="Input manual simulation queue JSONL.",
    )
    parser.add_argument(
        "--out-csv",
        default="generation_two/reports/wq_manual_run_sheet.csv",
        help="Output CSV run sheet.",
    )
    parser.add_argument(
        "--out-md",
        default="generation_two/reports/wq_manual_run_sheet.md",
        help="Output Markdown run sheet.",
    )
    parser.add_argument(
        "--blocked-field",
        action="append",
        default=[],
        help="Field known to be unavailable in current WQ environment. Can be repeated.",
    )

    args = parser.parse_args()

    queue_path = Path(args.queue)
    out_csv = Path(args.out_csv)
    out_md = Path(args.out_md)

    blocked_fields = list(dict.fromkeys(DEFAULT_BLOCKED_FIELDS + list(args.blocked_field or [])))

    records = read_jsonl(queue_path)
    rows = build_rows(records, blocked_fields)

    write_csv(rows, out_csv)
    write_markdown(rows, out_md)

    ready_count = sum(1 for r in rows if r["task_status"] == "READY_TO_SIMULATE")
    blocked_count = len(rows) - ready_count

    print(f"Wrote CSV: {out_csv}")
    print(f"Wrote Markdown: {out_md}")
    print(f"Total tasks: {len(rows)}")
    print(f"Ready to simulate: {ready_count}")
    print(f"Skipped / blocked: {blocked_count}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())