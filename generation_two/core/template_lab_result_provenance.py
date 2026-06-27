"""P9D Template Lab result provenance audit.

This sidecar module reads local Template Lab artifacts and writes trust indexes
for dashboard/P9 evidence filtering. It does not call APIs, submit, poll, access
credentials, or write databases.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_RESULTS_DIR = Path("generation_two/memory/template_lab_simulation_results")
DEFAULT_STATE_FILE = Path("generation_two/memory/template_lab_simulation_state.jsonl")
DEFAULT_NEXT_BATCH_QUEUE_GLOB = "generation_two/memory/template_lab_next_batch_queue*.jsonl"
DEFAULT_NEXT_BATCH_CHUNKS_DIR = Path("generation_two/memory/template_lab_next_batch_chunks")
DEFAULT_BALANCED_QUEUE = Path("generation_two/memory/template_lab_balanced_queue.jsonl")
DEFAULT_BALANCED_CHUNKS_GLOB = "generation_two/memory/template_lab_balanced_chunks/*.jsonl"
DEFAULT_DEDUPED_CANDIDATES = Path("generation_two/memory/template_lab_deduped_candidates.jsonl")
DEFAULT_NEXT_BATCH_AUDIT = Path("generation_two/memory/template_lab_next_batch_audit.jsonl")
DEFAULT_NEXT_BATCH_REGISTRY = Path("generation_two/memory/template_lab_next_batch_registry.json")

DEFAULT_OUT_AUDIT = Path("generation_two/memory/template_lab_result_provenance_audit.jsonl")
DEFAULT_OUT_QUARANTINE = Path("generation_two/memory/template_lab_collision_quarantine.json")
DEFAULT_OUT_TRUSTED_INDEX = Path("generation_two/memory/template_lab_trusted_result_index.json")
DEFAULT_OUT_REPORT = Path("generation_two/reports/template_lab_result_provenance_report.md")

RESULT_FILE_EXCLUDE_MARKERS = (
    "quality_gate_input",
    "quality_gate_results",
    "quality_rejected_memory",
    "submit_review_pool",
    "template_feedback_results",
    "template_scorecard",
    "template_active",
    "template_cooldown",
    "template_retired",
    "timeout_memory",
)
TERMINAL_SUCCESS = {
    "simulation_succeeded",
    "simulated_success",
    "completed_success",
    "existing_success_skipped_with_metrics",
    "existing_success_skipped",
    "skipped_existing_success_with_metrics",
    "skipped_existing_success",
}
PENDING_MARKERS = {
    "submitted",
    "running",
    "pending",
    "poll_once_pending",
    "pending_or_running_with_progress_url",
    "submitted_pending_monitor",
}
LEGACY_NEXT_BATCH_REUSED_IDS = {
    "template_lab_next_batch_000001",
    "template_lab_next_batch_000002",
    "template_lab_next_batch_000003",
}


def normalize_expression(expression: Any) -> str:
    text = _text(expression)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*([(),])\s*", r"\1", text)
    return text.strip().lower()


def expression_hash(expression: Any) -> str:
    normalized = normalize_expression(expression)
    return f"expr_{hashlib.sha1(normalized.encode('utf-8')).hexdigest()[:20]}" if normalized else ""


def load_trusted_result_index(path: str | Path = DEFAULT_OUT_TRUSTED_INDEX) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        return {
            "schema_version": "p9d_v1_missing",
            "generated_at": "",
            "trusted_queue_ids": [],
            "trusted_expression_hashes": [],
            "trusted_alpha_ids": [],
            "untrusted_queue_ids": [],
            "untrusted_expression_hashes": [],
            "trusted_for_duplicate_exclusion": [],
            "excluded_from_duplicate_exclusion": [],
            "provenance_audit_loaded": False,
            "warning": "trusted_result_index_missing",
        }
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        value = {}
    if not isinstance(value, dict):
        value = {}
    value.setdefault("provenance_audit_loaded", True)
    return value


def load_collision_quarantine(path: str | Path = DEFAULT_OUT_QUARANTINE) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        return {"schema_version": "p9d_v1_missing", "contaminated_queue_ids": [], "contaminated_expression_hashes": []}
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"schema_version": "p9d_v1_invalid", "contaminated_queue_ids": [], "contaminated_expression_hashes": []}
    return value if isinstance(value, dict) else {"schema_version": "p9d_v1_invalid", "contaminated_queue_ids": [], "contaminated_expression_hashes": []}


def is_row_trusted_for_dashboard(row: Mapping[str, Any], trusted_index: Mapping[str, Any]) -> bool:
    if not trusted_index or trusted_index.get("provenance_audit_loaded") is False:
        return True
    queue_id = _text(row.get("queue_id"))
    expr_hash = _text(row.get("expression_hash")) or expression_hash(row.get("expression") or row.get("expression_normalized"))
    if queue_id and queue_id in set(_list(trusted_index.get("untrusted_queue_ids"))):
        return False
    if expr_hash and expr_hash in set(_list(trusted_index.get("untrusted_expression_hashes"))):
        return False
    trusted_queue_ids = set(_list(trusted_index.get("trusted_queue_ids")))
    trusted_hashes = set(_list(trusted_index.get("trusted_expression_hashes")))
    if queue_id and queue_id in trusted_queue_ids:
        return True
    if expr_hash and expr_hash in trusted_hashes:
        return True
    return False


def is_expression_trusted_for_duplicate_exclusion(expression: Any, trusted_index: Mapping[str, Any]) -> bool:
    if not trusted_index or trusted_index.get("provenance_audit_loaded") is False:
        return True
    expr_hash = expression_hash(expression)
    return bool(expr_hash and expr_hash in set(_list(trusted_index.get("trusted_for_duplicate_exclusion"))))


def audit_template_lab_result_provenance(
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    state_file: str | Path = DEFAULT_STATE_FILE,
    next_batch_queue_glob: str = DEFAULT_NEXT_BATCH_QUEUE_GLOB,
    next_batch_chunks_dir: str | Path = DEFAULT_NEXT_BATCH_CHUNKS_DIR,
    balanced_queue: str | Path = DEFAULT_BALANCED_QUEUE,
    balanced_chunks_glob: str = DEFAULT_BALANCED_CHUNKS_GLOB,
    deduped_candidates: str | Path = DEFAULT_DEDUPED_CANDIDATES,
    next_batch_audit: str | Path = DEFAULT_NEXT_BATCH_AUDIT,
    next_batch_registry: str | Path = DEFAULT_NEXT_BATCH_REGISTRY,
    generated_at: str | None = None,
) -> dict[str, Any]:
    generated_at = generated_at or _now()
    rows = _collect_rows(
        results_dir=Path(results_dir),
        state_file=Path(state_file),
        next_batch_queue_glob=next_batch_queue_glob,
        next_batch_chunks_dir=Path(next_batch_chunks_dir),
        balanced_queue=Path(balanced_queue),
        balanced_chunks_glob=balanced_chunks_glob,
        deduped_candidates=Path(deduped_candidates),
        next_batch_audit=Path(next_batch_audit),
        next_batch_registry=Path(next_batch_registry),
    )
    queue_exprs: dict[str, set[str]] = defaultdict(set)
    queue_progress_urls: dict[str, set[str]] = defaultdict(set)
    queue_sources: dict[str, set[str]] = defaultdict(set)
    submit_exprs_by_progress: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        queue_id = _text(row.get("queue_id"))
        expr = _text(row.get("expression_normalized"))
        progress = _progress_url(row)
        source_kind = _text(row.get("source_kind"))
        if queue_id and expr:
            queue_exprs[queue_id].add(expr)
        if queue_id and progress:
            queue_progress_urls[queue_id].add(progress)
        if queue_id:
            queue_sources[queue_id].add(_text(row.get("source_file")))
        if progress and expr and source_kind in {"state", "result", "queue"}:
            submit_exprs_by_progress[progress].add(expr)

    multi_expr_queue_ids = {queue_id for queue_id, exprs in queue_exprs.items() if len(exprs) > 1}
    trusted_recovered_seed_ids = _trusted_recovered_seed_queue_ids(rows, multi_expr_queue_ids)
    audit_rows = [
        _audit_row(row, multi_expr_queue_ids, queue_exprs, submit_exprs_by_progress, trusted_recovered_seed_ids)
        for row in rows
    ]
    contaminated = [row for row in audit_rows if not row.get("trusted_for_dashboard") and _text(row.get("queue_id"))]
    trusted = [row for row in audit_rows if row.get("trusted_for_dashboard")]
    trusted_duplicate = [row for row in audit_rows if row.get("trusted_for_duplicate_exclusion")]
    trusted_recovered = [row for row in audit_rows if row.get("provenance_status") == "trusted_recovered"]

    quarantine = {
        "schema_version": "p9d_v1",
        "generated_at": generated_at,
        "contaminated_queue_ids": sorted({_text(row.get("queue_id")) for row in contaminated if _text(row.get("queue_id"))}),
        "contaminated_result_rows": [_project_contaminated(row) for row in contaminated],
        "contaminated_expression_hashes": sorted({_text(row.get("expression_hash")) for row in contaminated if _text(row.get("expression_hash"))}),
        "trusted_recovered_queue_ids": sorted({_text(row.get("queue_id")) for row in trusted_recovered if _text(row.get("queue_id"))}),
        "notes": [
            "Raw result files were not modified or deleted.",
            "Queue-id-only evidence is not trusted when expression lineage collides.",
        ],
    }
    trusted_index = {
        "schema_version": "p9d_v1",
        "generated_at": generated_at,
        "trusted_queue_ids": sorted({_text(row.get("queue_id")) for row in trusted if _text(row.get("queue_id"))}),
        "trusted_expression_hashes": sorted({_text(row.get("expression_hash")) for row in trusted if _text(row.get("expression_hash"))}),
        "trusted_alpha_ids": sorted({_text(row.get("alpha_id")) for row in trusted if _text(row.get("alpha_id"))}),
        "untrusted_queue_ids": sorted({_text(row.get("queue_id")) for row in contaminated if _text(row.get("queue_id"))}),
        "untrusted_expression_hashes": sorted({_text(row.get("expression_hash")) for row in contaminated if _text(row.get("expression_hash"))}),
        "trusted_for_duplicate_exclusion": sorted({_text(row.get("expression_hash")) for row in trusted_duplicate if _text(row.get("expression_hash"))}),
        "excluded_from_duplicate_exclusion": sorted({_text(row.get("expression_hash")) for row in audit_rows if not row.get("trusted_for_duplicate_exclusion") and _text(row.get("expression_hash"))}),
        "provenance_audit_loaded": True,
    }
    report = render_provenance_report(
        audit_rows=audit_rows,
        quarantine=quarantine,
        trusted_index=trusted_index,
        generated_at=generated_at,
        multi_expr_queue_ids=multi_expr_queue_ids,
    )
    return {
        "audit_rows": audit_rows,
        "quarantine": quarantine,
        "trusted_index": trusted_index,
        "report": report,
        "summary": {
            "rows_scanned": len(rows),
            "audit_rows": len(audit_rows),
            "trusted_rows": len(trusted),
            "quarantined_rows": len(contaminated),
            "collision_contaminated_rows": len([row for row in audit_rows if row.get("provenance_status") == "collision_contaminated"]),
            "contaminated_queue_ids": quarantine["contaminated_queue_ids"],
            "trusted_recovered_queue_ids": quarantine["trusted_recovered_queue_ids"],
            "queue_ids_with_multiple_expressions": sorted(multi_expr_queue_ids),
        },
    }


def write_provenance_outputs(
    result: Mapping[str, Any],
    *,
    out_audit: str | Path = DEFAULT_OUT_AUDIT,
    out_quarantine: str | Path = DEFAULT_OUT_QUARANTINE,
    out_trusted_index: str | Path = DEFAULT_OUT_TRUSTED_INDEX,
    out_report: str | Path = DEFAULT_OUT_REPORT,
) -> dict[str, str]:
    audit_path = Path(out_audit)
    quarantine_path = Path(out_quarantine)
    trusted_path = Path(out_trusted_index)
    report_path = Path(out_report)
    for path in (audit_path, quarantine_path, trusted_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(audit_path, _list(result.get("audit_rows")))
    quarantine_path.write_text(json.dumps(result.get("quarantine", {}), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    trusted_path.write_text(json.dumps(result.get("trusted_index", {}), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(_text(result.get("report")), encoding="utf-8")
    return {
        "audit": str(audit_path),
        "quarantine": str(quarantine_path),
        "trusted_index": str(trusted_path),
        "report": str(report_path),
    }


def render_provenance_report(
    *,
    audit_rows: Sequence[Mapping[str, Any]],
    quarantine: Mapping[str, Any],
    trusted_index: Mapping[str, Any],
    generated_at: str,
    multi_expr_queue_ids: set[str],
) -> str:
    contaminated = [row for row in audit_rows if not row.get("trusted_for_dashboard")]
    trusted = [row for row in audit_rows if row.get("trusted_for_dashboard")]
    manual_false = [
        row
        for row in contaminated
        if "llm" in _text(row.get("candidate_id")).lower() or "llm" in _text(row.get("template_id")).lower()
    ]
    lines = [
        "# Template Lab Result Provenance Report",
        "",
        f"- Generated: {generated_at}",
        f"- Total rows scanned: {len(audit_rows)}",
        f"- Queue ids with multiple expressions: {', '.join(sorted(multi_expr_queue_ids)) if multi_expr_queue_ids else 'none'}",
        f"- Contaminated rows: {len(contaminated)}",
        f"- Trusted rows: {len(trusted)}",
        f"- Trusted recovered queue ids: {', '.join(_list(quarantine.get('trusted_recovered_queue_ids'))) or 'none'}",
        f"- Quarantined queue ids: {', '.join(_list(quarantine.get('contaminated_queue_ids'))) or 'none'}",
        f"- Manual LLM expressions falsely marked as simulated: {len(manual_false)}",
        "",
        "## Contaminated Queue IDs",
        "",
    ]
    if quarantine.get("contaminated_queue_ids"):
        lines.extend(f"- {queue_id}" for queue_id in _list(quarantine.get("contaminated_queue_ids")))
    else:
        lines.append("None.")
    lines.extend(["", "## Trusted Recovered Queue IDs", ""])
    if quarantine.get("trusted_recovered_queue_ids"):
        lines.extend(f"- {queue_id}" for queue_id in _list(quarantine.get("trusted_recovered_queue_ids")))
    else:
        lines.append("None.")
    lines.extend(["", "## Manual LLM Contamination Examples", ""])
    lines.extend(_table(manual_false, ["queue_id", "candidate_id", "template_id", "alpha_id", "expression", "provenance_status", "reason"], 25))
    lines.extend(
        [
            "",
            "## Actions Taken",
            "",
            "- Wrote row-level provenance audit JSONL.",
            "- Wrote collision quarantine JSON.",
            "- Wrote trusted result index JSON.",
            "- Dashboard and P9 can use the trusted index to exclude contaminated evidence.",
            "- Raw result files were not deleted.",
            "",
            "## Next Recommended Commands",
            "",
            "```bash",
            "python generation_two\\tools\\build_template_lab_dashboard.py --verbose",
            "python generation_two\\tools\\build_template_lab_next_batch.py --verbose",
            "```",
            "",
            "## Assurance",
            "",
            "- LLM called: false",
            "- API called: false",
            "- External platform API called: false",
            "- Simulation submit/poll called: false",
            "- Submit Alpha called: false",
            "- DB modified: false",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _collect_rows(
    *,
    results_dir: Path,
    state_file: Path,
    next_batch_queue_glob: str,
    next_batch_chunks_dir: Path,
    balanced_queue: Path,
    balanced_chunks_glob: str,
    deduped_candidates: Path,
    next_batch_audit: Path,
    next_batch_registry: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.extend(_load_jsonl(state_file, source_kind="state"))
    for path in sorted(results_dir.glob("*.jsonl")) if results_dir.exists() else []:
        name = path.name.lower()
        if not name.startswith("template_lab_") or any(marker in name for marker in RESULT_FILE_EXCLUDE_MARKERS):
            continue
        rows.extend(_load_jsonl(path, source_kind="result"))
    for path_text in sorted(glob.glob(next_batch_queue_glob)):
        rows.extend(_load_jsonl(Path(path_text), source_kind="queue"))
    for path in sorted(next_batch_chunks_dir.rglob("*.jsonl")) if next_batch_chunks_dir.exists() else []:
        rows.extend(_load_jsonl(path, source_kind="queue"))
    rows.extend(_load_jsonl(balanced_queue, source_kind="queue"))
    for path_text in sorted(glob.glob(balanced_chunks_glob)):
        rows.extend(_load_jsonl(Path(path_text), source_kind="queue"))
    rows.extend(_load_jsonl(deduped_candidates, source_kind="candidate"))
    rows.extend(_load_jsonl(next_batch_audit, source_kind="audit"))
    rows.extend(_registry_rows(next_batch_registry))
    return [_canonical_row(row) for row in rows]


def _canonical_row(row: Mapping[str, Any]) -> dict[str, Any]:
    raw_summary = _mapping(row.get("raw_result_summary"))
    raw_payload = _mapping(row.get("raw_payload"))
    queue_record = _mapping(raw_payload.get("queue_record"))
    expression = _text(row.get("expression") or row.get("expression_normalized") or queue_record.get("expression"))
    normalized = _text(row.get("expression_normalized")) or normalize_expression(expression)
    return {
        **dict(row),
        "queue_id": _text(row.get("queue_id") or queue_record.get("queue_id")),
        "alpha_id": _text(row.get("alpha_id") or row.get("existing_success_alpha_id") or raw_payload.get("alpha_id")),
        "candidate_id": _text(row.get("candidate_id") or queue_record.get("candidate_id")),
        "template_id": _text(row.get("template_id") or queue_record.get("template_id")),
        "expression": expression,
        "expression_normalized": normalized,
        "expression_hash": _text(row.get("expression_hash")) or expression_hash(normalized),
        "progress_url": _text(row.get("progress_url") or row.get("simulation_url") or raw_summary.get("progress_url") or queue_record.get("progress_url") or queue_record.get("simulation_url")),
        "status": _status(row),
        "bridge_status": _text(row.get("bridge_status") or row.get("normalized_status")),
    }


def _audit_row(
    row: Mapping[str, Any],
    multi_expr_queue_ids: set[str],
    queue_exprs: Mapping[str, set[str]],
    submit_exprs_by_progress: Mapping[str, set[str]],
    trusted_recovered_seed_ids: set[str],
) -> dict[str, Any]:
    queue_id = _text(row.get("queue_id"))
    expression = _text(row.get("expression"))
    normalized = _text(row.get("expression_normalized"))
    progress = _progress_url(row)
    status_blob = _status_blob(row)
    source_kind = _text(row.get("source_kind"))
    terminal = _is_terminal_success(status_blob) or bool(_text(row.get("alpha_id")))
    pending = _is_pending(status_blob, progress)
    reason = "provenance fields consistent"
    provenance_status = "trusted"
    trusted_dashboard = True
    trusted_duplicate = terminal
    trusted_feedback = terminal

    if queue_id in trusted_recovered_seed_ids and source_kind == "registry" and not expression:
        provenance_status = "trusted_recovered"
        reason = "registry summary for trusted recovered queue_id"
        terminal = True
        trusted_dashboard = True
        trusted_duplicate = False
        trusted_feedback = False

    if pending and not terminal:
        provenance_status = "pending"
        trusted_duplicate = False
        trusted_feedback = False
    if not expression and terminal and not (queue_id in trusted_recovered_seed_ids and source_kind == "registry"):
        provenance_status = "missing_expression_unverified"
        reason = "terminal row lacks expression lineage"
        trusted_dashboard = False
        trusted_duplicate = False
        trusted_feedback = False
    if queue_id in multi_expr_queue_ids:
        provenance_status = "collision_contaminated"
        reason = "same queue_id observed with multiple normalized expressions"
        trusted_dashboard = False
        trusted_duplicate = False
        trusted_feedback = False
    if queue_id in LEGACY_NEXT_BATCH_REUSED_IDS and len(queue_exprs.get(queue_id, set())) > 1:
        provenance_status = "queue_id_reused"
        reason = "legacy next-batch queue_id reused across expressions"
        trusted_dashboard = False
        trusted_duplicate = False
        trusted_feedback = False
    if _is_existing_success(status_blob) and progress and normalized:
        progress_exprs = submit_exprs_by_progress.get(progress, set())
        if progress_exprs and normalized not in progress_exprs:
            provenance_status = "expression_mismatch"
            reason = "existing_success progress_url lineage expression mismatch"
            trusted_dashboard = False
            trusted_duplicate = False
            trusted_feedback = False
    if terminal and progress and source_kind in {"result", "state"} and trusted_dashboard:
        provenance_status = "trusted_recovered" if "recovery" in _text(row.get("source_file")).lower() else "trusted"
    if terminal and not trusted_dashboard and provenance_status not in {"collision_contaminated", "expression_mismatch", "queue_id_reused"}:
        provenance_status = "terminal_but_untrusted"

    return {
        "queue_id": queue_id,
        "alpha_id": _text(row.get("alpha_id")),
        "candidate_id": _text(row.get("candidate_id")),
        "template_id": _text(row.get("template_id")),
        "expression": expression,
        "expression_normalized": normalized,
        "expression_hash": _text(row.get("expression_hash")),
        "source_file": _text(row.get("source_file") or row.get("_source_file")),
        "source_kind": source_kind,
        "status": _text(row.get("status")),
        "bridge_status": _text(row.get("bridge_status")),
        "has_progress_url": bool(progress),
        "progress_url": progress,
        "provenance_status": provenance_status,
        "reason": reason,
        "trusted_for_dashboard": bool(trusted_dashboard),
        "trusted_for_duplicate_exclusion": bool(trusted_duplicate and trusted_dashboard),
        "trusted_for_template_feedback": bool(trusted_feedback and trusted_dashboard),
    }


def _trusted_recovered_seed_queue_ids(rows: Sequence[Mapping[str, Any]], multi_expr_queue_ids: set[str]) -> set[str]:
    trusted: set[str] = set()
    for row in rows:
        queue_id = _text(row.get("queue_id"))
        if not queue_id or queue_id in multi_expr_queue_ids:
            continue
        if _text(row.get("source_kind")) not in {"result", "state"}:
            continue
        if "recovery" not in _text(row.get("source_file")).lower():
            continue
        if _text(row.get("expression_normalized")) and _progress_url(row) and (_is_terminal_success(_status_blob(row)) or _text(row.get("alpha_id"))):
            trusted.add(queue_id)
    return trusted


def _project_contaminated(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "queue_id": _text(row.get("queue_id")),
        "alpha_id": _text(row.get("alpha_id")),
        "candidate_id": _text(row.get("candidate_id")),
        "template_id": _text(row.get("template_id")),
        "expression_hash": _text(row.get("expression_hash")),
        "provenance_status": _text(row.get("provenance_status")),
        "reason": _text(row.get("reason")),
        "source_file": _text(row.get("source_file")),
    }


def _registry_rows(path: Path) -> list[dict[str, Any]]:
    data = _load_json(path)
    rows: list[dict[str, Any]] = []
    for batch in _list(data.get("batches")):
        if not isinstance(batch, Mapping):
            continue
        for key, status in (("completed_results", "registry_completed"), ("failed_results", "registry_failed")):
            for result in _list(batch.get(key)):
                if isinstance(result, Mapping):
                    rows.append({**dict(result), "source_kind": "registry", "source_file": str(path), "status": status})
    return rows


def _load_jsonl(path: Path, *, source_kind: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                value.setdefault("source_kind", source_kind)
                value.setdefault("source_file", str(path))
                value.setdefault("_source_file", str(path))
                value.setdefault("_source_line", line_number)
                rows.append(value)
    return rows


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _status(row: Mapping[str, Any]) -> str:
    raw_summary = _mapping(row.get("raw_result_summary"))
    return _text(
        row.get("latest_status")
        or row.get("simulation_status")
        or row.get("bridge_status")
        or row.get("normalized_status")
        or row.get("state_classification")
        or row.get("status")
        or raw_summary.get("state_classification")
        or raw_summary.get("lifecycle_status")
        or raw_summary.get("existing_success_source_status")
    )


def _status_blob(row: Mapping[str, Any]) -> str:
    raw_summary = _mapping(row.get("raw_result_summary"))
    fields = [
        row.get("status"),
        row.get("latest_status"),
        row.get("simulation_status"),
        row.get("bridge_status"),
        row.get("normalized_status"),
        row.get("state_classification"),
        row.get("reason"),
        row.get("error_type"),
        row.get("error_message"),
        row.get("existing_success_source_status"),
        raw_summary.get("state_classification"),
        raw_summary.get("lifecycle_status"),
        raw_summary.get("existing_success_source_status"),
    ]
    return " ".join(_text(item).lower() for item in fields if _text(item))


def _is_terminal_success(blob: str) -> bool:
    return any(status in blob for status in TERMINAL_SUCCESS)


def _is_existing_success(blob: str) -> bool:
    return "existing_success" in blob or "skipped_existing_success" in blob


def _is_pending(blob: str, progress_url: str) -> bool:
    return bool(progress_url and any(status in blob for status in PENDING_MARKERS))


def _progress_url(row: Mapping[str, Any]) -> str:
    return _text(row.get("progress_url") or row.get("simulation_url"))


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"none", "null", "nan"} else text


def _table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], limit: int) -> list[str]:
    if not rows:
        return ["No rows."]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows[:limit]:
        lines.append("| " + " | ".join(_text(row.get(column)).replace("|", "\\|")[:140] for column in columns) + " |")
    if len(rows) > limit:
        lines.append(f"Showing {limit} of {len(rows)} rows.")
    return lines


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
