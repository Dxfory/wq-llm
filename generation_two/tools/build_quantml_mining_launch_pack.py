"""Build a controlled QuantML mining launch pack.

This sidecar turns QuantML adapted template candidates into a balanced first
experiment pack. It writes memory/report files only. It does not call external
APIs, submit alphas, run simulations, touch databases, or change runtime
generation behavior.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
CONTROLLED_QUEUE_PATH = ROOT / "generation_two" / "tools" / "build_controlled_simulation_queue.py"


def _load_function(path: Path, function_name: str):
    spec = importlib.util.spec_from_file_location(f"_quantml_launch_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {function_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, function_name)


validate_expression = _load_function(CONTROLLED_QUEUE_PATH, "validate_expression")

DEFAULTS = {
    "candidates": ROOT / "generation_two" / "memory" / "quantml_adapted_template_candidates.jsonl",
    "shortlist_out": ROOT / "generation_two" / "memory" / "quantml_controlled_shortlist.jsonl",
    "queue_out": ROOT / "generation_two" / "memory" / "quantml_controlled_simulation_queue.jsonl",
    "policy_out": ROOT / "generation_two" / "memory" / "quantml_controlled_simulation_policy.json",
    "report_out": ROOT / "generation_two" / "reports" / "quantml_mining_launch_report.json",
    "run_sheet_csv": ROOT / "generation_two" / "reports" / "quantml_controlled_run_sheet.csv",
    "run_sheet_md": ROOT / "generation_two" / "reports" / "quantml_controlled_run_sheet.md",
}

DEFAULT_QUEUE_SETTINGS = {
    "language": "Fast Expression",
    "instrument_type": "Equity",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "neutralization": "SECTOR",
    "decay": 0,
    "pasteurization": "On",
    "truncation": 0.08,
}

RUN_SHEET_COLUMNS = [
    "task_no",
    "queue_id",
    "candidate_id",
    "source_template_id",
    "template_family",
    "priority_score",
    "task_status",
    "expression",
    "economic_thesis",
    "region",
    "universe",
    "delay",
    "neutralization",
    "decay",
    "pasteurization",
    "truncation",
    "submit_alpha",
    "result_alpha_id",
    "result_sharpe",
    "result_fitness",
    "result_turnover",
    "result_status",
    "manual_notes",
]


@dataclass(frozen=True)
class QuantMLLaunchPackOutputs:
    shortlist: list[dict[str, Any]]
    queue: list[dict[str, Any]]
    policy: dict[str, Any]
    run_sheet_rows: list[dict[str, Any]]
    report: dict[str, Any]


def safe_read_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = Path(path)
    status = _base_status(path)
    if not path.exists():
        status["status"] = "missing"
        return [], status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return [], status
    records: list[dict[str, Any]] = []
    malformed = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(item, dict):
            malformed += 1
            continue
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = malformed
    return records, status


def build_quantml_mining_launch_pack(
    *,
    candidates_path: str | Path,
    max_items: int = 20,
    max_per_template: int = 4,
    first_execute_batch_size: int = 10,
    seed: int | None = None,
) -> QuantMLLaunchPackOutputs:
    candidates, source_status = safe_read_jsonl(candidates_path)
    eligible, skipped_reasons = _eligible_candidates(candidates)
    shortlist = _select_balanced(eligible, max_items=max_items, max_per_template=max_per_template)
    if len(eligible) > len(shortlist):
        skipped_reasons["not_selected_due_to_limits"] += len(eligible) - len(shortlist)

    generated = generated_at(seed)
    shortlist_rows = [_shortlist_row(row, index, generated) for index, row in enumerate(shortlist, start=1)]
    queue_rows = [_queue_row(row, index, generated) for index, row in enumerate(shortlist_rows, start=1)]
    policy = _policy(first_execute_batch_size=first_execute_batch_size, generated_at_value=generated)
    run_sheet_rows = [_run_sheet_row(row, index) for index, row in enumerate(queue_rows, start=1)]
    report = _report(
        source_status=source_status,
        total_candidates=len(candidates),
        eligible_count=len(eligible),
        shortlist=shortlist_rows,
        queue=queue_rows,
        skipped_reasons=skipped_reasons,
        max_items=max_items,
        max_per_template=max_per_template,
        first_execute_batch_size=first_execute_batch_size,
        generated_at_value=generated,
    )
    return QuantMLLaunchPackOutputs(
        shortlist=shortlist_rows,
        queue=queue_rows,
        policy=policy,
        run_sheet_rows=run_sheet_rows,
        report=report,
    )


def render_markdown(outputs: QuantMLLaunchPackOutputs) -> str:
    report = outputs.report
    lines = [
        "# QuantML Controlled Mining Launch Pack",
        "",
        "## Summary",
        "",
        f"- generated_at: {report.get('generated_at')}",
        f"- selected_count: {report.get('selected_count', 0)}",
        f"- queue_count: {report.get('queue_count', 0)}",
        f"- first_execute_batch_size: {report.get('first_execute_batch_size', 0)}",
        "- Submit Alpha: disabled",
        "- Mode: controlled simulation queue plus manual run sheet",
        "",
        "## Selected Template Distribution",
        "",
    ]
    lines.extend(_markdown_counter(report.get("selected_template_distribution")))
    lines.extend(["", "## How To Start", ""])
    lines.append(
        "- Dry run: python generation_two/tools/run_controlled_simulation_queue.py "
        "--queue generation_two/memory/quantml_controlled_simulation_queue.jsonl "
        "--policy generation_two/memory/quantml_controlled_simulation_policy.json --max-items 10 --seed 42"
    )
    lines.append(
        "- Execute small batch: python generation_two/tools/run_controlled_simulation_queue.py "
        "--queue generation_two/memory/quantml_controlled_simulation_queue.jsonl "
        "--policy generation_two/memory/quantml_controlled_simulation_policy.json "
        "--out generation_two/memory/quantml_controlled_simulation_results.jsonl "
        "--summary-out generation_two/reports/quantml_controlled_simulation_run_summary.md "
        "--execute --max-items 10"
    )
    lines.extend(["", "## Tasks", ""])
    if not outputs.run_sheet_rows:
        lines.append("- No ready QuantML mining tasks.")
    for row in outputs.run_sheet_rows:
        lines.append(f"### Task {row['task_no']}: {row['candidate_id']}")
        lines.append("")
        lines.append(f"- template: {row['source_template_id']}")
        lines.append(f"- priority_score: {row['priority_score']}")
        lines.append("- expression:")
        lines.append("")
        lines.append("```text")
        lines.append(str(row["expression"]))
        lines.append("```")
        lines.append("")
        lines.append(
            f"- settings: region={row['region']}, universe={row['universe']}, delay={row['delay']}, "
            f"neutralization={row['neutralization']}, decay={row['decay']}, "
            f"pasteurization={row['pasteurization']}, truncation={row['truncation']}"
        )
        lines.append("- submit_alpha: NO")
        lines.append("")
    lines.extend(["## Warnings", ""])
    lines.extend(_markdown_bullets(report.get("risk_warnings") or []))
    lines.append("")
    return "\n".join(lines)


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def write_jsonl(path: str | Path, records: Sequence[Mapping[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows([{column: row.get(column, "") for column in RUN_SHEET_COLUMNS} for row in rows])
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build QuantML controlled mining launch pack.")
    parser.add_argument("--candidates", default=str(DEFAULTS["candidates"]))
    parser.add_argument("--shortlist-out", default=str(DEFAULTS["shortlist_out"]))
    parser.add_argument("--queue-out", default=str(DEFAULTS["queue_out"]))
    parser.add_argument("--policy-out", default=str(DEFAULTS["policy_out"]))
    parser.add_argument("--report-out", default=str(DEFAULTS["report_out"]))
    parser.add_argument("--run-sheet-csv", default=str(DEFAULTS["run_sheet_csv"]))
    parser.add_argument("--run-sheet-md", default=str(DEFAULTS["run_sheet_md"]))
    parser.add_argument("--max-items", type=int, default=20)
    parser.add_argument("--max-per-template", type=int, default=4)
    parser.add_argument("--first-execute-batch-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    outputs = build_quantml_mining_launch_pack(
        candidates_path=args.candidates,
        max_items=args.max_items,
        max_per_template=args.max_per_template,
        first_execute_batch_size=args.first_execute_batch_size,
        seed=args.seed,
    )
    write_jsonl(args.shortlist_out, outputs.shortlist)
    write_jsonl(args.queue_out, outputs.queue)
    write_json(args.policy_out, outputs.policy)
    write_json(args.report_out, outputs.report)
    write_csv(args.run_sheet_csv, outputs.run_sheet_rows)
    write_text(args.run_sheet_md, render_markdown(outputs))
    print("QuantML mining launch pack written")
    print(f"Shortlist: {len(outputs.shortlist)} -> {args.shortlist_out}")
    print(f"Queue: {len(outputs.queue)} -> {args.queue_out}")
    print(f"Policy: {args.policy_out}")
    print(f"Report: {args.report_out}")
    print(f"Run sheet CSV: {args.run_sheet_csv}")
    print(f"Run sheet Markdown: {args.run_sheet_md}")
    print("Submit Alpha: disabled")
    return 0


def generated_at(seed: int | None) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _eligible_candidates(records: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], Counter[str]]:
    skipped: Counter[str] = Counter()
    eligible: list[dict[str, Any]] = []
    seen_expressions: set[str] = set()
    for raw in records:
        record = dict(raw)
        reasons = _block_reasons(record)
        expression_key = _normalize_expression(record.get("adapted_expression"))
        if not reasons and expression_key in seen_expressions:
            reasons.append("duplicate_expression")
        if reasons:
            for reason in reasons:
                skipped[reason] += 1
            continue
        seen_expressions.add(expression_key)
        eligible.append(record)
    return eligible, skipped


def _block_reasons(record: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    expression = str(record.get("adapted_expression") or "").strip()
    if not record.get("candidate_id"):
        reasons.append("missing_candidate_id")
    if not record.get("source_template_id"):
        reasons.append("missing_source_template_id")
    if record.get("candidate_status") not in {"planned_only", "review"}:
        reasons.append("candidate_status_not_planned")
    if record.get("auto_submit_allowed") is not False:
        reasons.append("auto_submit_allowed_not_false")
    if record.get("do_not_submit_directly") is not True:
        reasons.append("do_not_submit_directly_not_true")
    if not expression:
        reasons.append("missing_expression")
    if expression:
        reasons.extend(validate_expression(expression))
    return _dedupe_ordered(reasons)


def _select_balanced(records: Sequence[Mapping[str, Any]], *, max_items: int, max_per_template: int) -> list[dict[str, Any]]:
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_template[str(record.get("source_template_id") or "unknown")].append(dict(record))
    for template in by_template:
        by_template[template] = sorted(
            by_template[template],
            key=lambda row: (-_float(row.get("priority_score")), str(row.get("candidate_id") or "")),
        )[: max(0, max_per_template)]

    selected: list[dict[str, Any]] = []
    templates = sorted(
        by_template,
        key=lambda template: (
            -(_float(by_template[template][0].get("priority_score")) if by_template[template] else 0.0),
            template,
        ),
    )
    offset = 0
    while len(selected) < max(0, max_items):
        added = False
        for template in templates:
            rows = by_template[template]
            if offset < len(rows):
                selected.append(rows[offset])
                added = True
                if len(selected) >= max(0, max_items):
                    break
        if not added:
            break
        offset += 1
    return selected


def _shortlist_row(record: Mapping[str, Any], index: int, generated_at_value: str) -> dict[str, Any]:
    return {
        "launch_rank": index,
        "candidate_id": record.get("candidate_id"),
        "source_project": record.get("source_project") or "QuantML-Research/wq-alpha-research",
        "source_template_id": record.get("source_template_id"),
        "template_family": record.get("template_family"),
        "economic_thesis": record.get("economic_thesis"),
        "adapted_expression": record.get("adapted_expression"),
        "field_mapping": record.get("field_mapping") if isinstance(record.get("field_mapping"), dict) else {},
        "priority_score": _float(record.get("priority_score")),
        "candidate_status": "ready_for_controlled_simulation",
        "preferred_neutralization": record.get("preferred_neutralization") or "SECTOR",
        "preferred_decay": _int(record.get("preferred_decay"), 0),
        "preferred_truncation": _float_or_default(record.get("preferred_truncation"), 0.08),
        "manual_review_required": True,
        "sidecar_only": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "do_not_submit_directly": True,
        "generated_at": generated_at_value,
    }


def _queue_row(record: Mapping[str, Any], index: int, generated_at_value: str) -> dict[str, Any]:
    settings = _settings(record)
    return {
        "queue_id": f"quantml_controlled_queue_{index:04d}",
        "candidate_id": record.get("candidate_id"),
        "source_template_id": record.get("source_template_id"),
        "template_family": record.get("template_family"),
        "source_alpha_id": record.get("candidate_id"),
        "safe_queue_id": record.get("candidate_id"),
        "expression": record.get("adapted_expression"),
        "settings": settings,
        "status": "pending_simulation",
        "queue_source": "quantml_mining_launch_pack_v1",
        "priority_score": record.get("priority_score"),
        "economic_thesis": record.get("economic_thesis"),
        "auto_submit_allowed": False,
        "submitted_alpha": False,
        "manual_review_required_before_submit": True,
        "auto_simulate_allowed": True,
        "reason": "QuantML candidate queued for controlled simulation only; Submit Alpha remains disabled",
        "queued_at": generated_at_value,
    }


def _run_sheet_row(row: Mapping[str, Any], task_no: int) -> dict[str, Any]:
    settings = row.get("settings") if isinstance(row.get("settings"), dict) else {}
    return {
        "task_no": task_no,
        "queue_id": row.get("queue_id"),
        "candidate_id": row.get("candidate_id"),
        "source_template_id": row.get("source_template_id"),
        "template_family": row.get("template_family"),
        "priority_score": row.get("priority_score"),
        "task_status": "READY_TO_SIMULATE",
        "expression": row.get("expression"),
        "economic_thesis": row.get("economic_thesis"),
        "region": settings.get("region"),
        "universe": settings.get("universe"),
        "delay": settings.get("delay"),
        "neutralization": settings.get("neutralization"),
        "decay": settings.get("decay"),
        "pasteurization": settings.get("pasteurization"),
        "truncation": settings.get("truncation"),
        "submit_alpha": "NO",
        "result_alpha_id": "",
        "result_sharpe": "",
        "result_fitness": "",
        "result_turnover": "",
        "result_status": "pending",
        "manual_notes": "",
    }


def _policy(*, first_execute_batch_size: int, generated_at_value: str) -> dict[str, Any]:
    return {
        "policy_status": "controlled_simulation",
        "policy_version": "quantml_controlled_simulation_policy_v1",
        "max_batch_size": min(max(1, int(first_execute_batch_size)), 10),
        "max_concurrent_simulations": 1,
        "cooldown_seconds_between_runs": 3,
        "stop_on_error_count": 3,
        "stop_on_rate_limit": True,
        "stop_on_invalid_field": True,
        "auto_submit_allowed": False,
        "submit_alpha_allowed": False,
        "manual_review_required_before_submit": True,
        "generated_at": generated_at_value,
        "risk_warnings": [
            "Controlled simulation only.",
            "Submit Alpha is disabled.",
            "Run the dry-run command before execute mode.",
        ],
    }


def _report(
    *,
    source_status: Mapping[str, Any],
    total_candidates: int,
    eligible_count: int,
    shortlist: Sequence[Mapping[str, Any]],
    queue: Sequence[Mapping[str, Any]],
    skipped_reasons: Counter[str],
    max_items: int,
    max_per_template: int,
    first_execute_batch_size: int,
    generated_at_value: str,
) -> dict[str, Any]:
    return {
        "generated_at": generated_at_value,
        "launch_pack_version": "quantml_mining_launch_pack_v1",
        "source_project": "QuantML-Research/wq-alpha-research",
        "input_file_status": dict(source_status),
        "total_candidates_read": total_candidates,
        "eligible_candidate_count": eligible_count,
        "selected_count": len(shortlist),
        "queue_count": len(queue),
        "max_items": max_items,
        "max_per_template": max_per_template,
        "first_execute_batch_size": min(max(1, int(first_execute_batch_size)), 10),
        "selected_template_distribution": _counter(row.get("source_template_id") for row in shortlist),
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "sidecar_only": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": True,
        "submit_alpha_allowed": False,
        "next_actions": [
            "Review generation_two/reports/quantml_controlled_run_sheet.md.",
            "Run controlled runner dry-run against generation_two/memory/quantml_controlled_simulation_queue.jsonl.",
            "Execute at most the first 10 simulations after account auth and safety checks are ready.",
            "Import results into quality and policy memory before enabling generation consumption.",
        ],
        "risk_warnings": [
            "No external API call was made by this launch-pack builder.",
            "No database was read or modified.",
            "Submit Alpha is disabled in policy and queue records.",
            "Step4, Step5, Step6, GUI, storage schema, and real database files are not modified.",
            "QuantML candidates still need local simulation evidence before Step4 integration.",
        ],
    }


def _settings(record: Mapping[str, Any]) -> dict[str, Any]:
    settings = dict(DEFAULT_QUEUE_SETTINGS)
    neutralization = str(record.get("preferred_neutralization") or settings["neutralization"]).upper()
    if neutralization not in {"MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY", "STATISTICAL", "FAST_FACTORS"}:
        neutralization = settings["neutralization"]
    settings.update(
        {
            "neutralization": neutralization,
            "decay": _int(record.get("preferred_decay"), settings["decay"]),
            "truncation": _float_or_default(record.get("preferred_truncation"), settings["truncation"]),
        }
    )
    return settings


def _base_status(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


def _normalize_expression(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "").lower())


def _counter(values: Sequence[Any]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for value in values:
        if value not in (None, ""):
            counter[str(value)] += 1
    return {key: counter[key] for key in sorted(counter)}


def _dedupe_ordered(values: Sequence[str]) -> list[str]:
    seen = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _float(value: Any) -> float:
    try:
        if value in (None, ""):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _float_or_default(value: Any, default: float) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int) -> int:
    try:
        if value in (None, ""):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _markdown_counter(counter: Any) -> list[str]:
    if not isinstance(counter, Mapping) or not counter:
        return ["- None."]
    return [f"- {key}: {counter[key]}" for key in sorted(counter)]


def _markdown_bullets(items: Sequence[str]) -> list[str]:
    if not items:
        return ["- None."]
    return [f"- {item}" for item in items]


if __name__ == "__main__":
    raise SystemExit(main())
