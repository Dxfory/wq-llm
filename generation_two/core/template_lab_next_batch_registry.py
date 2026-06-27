"""P9B next-batch registry and active-pending recovery helpers."""

from __future__ import annotations

import glob
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_REGISTRY = Path("generation_two/memory/template_lab_next_batch_registry.json")
DEFAULT_REGISTRY_REPORT = Path("generation_two/reports/template_lab_next_batch_registry_report.md")
DEFAULT_SIMULATION_STATE = Path("generation_two/memory/template_lab_simulation_state.jsonl")
DEFAULT_SIMULATION_RESULTS_DIR = Path("generation_two/memory/template_lab_simulation_results")
DEFAULT_NEXT_BATCH_CHUNKS_DIR = Path("generation_two/memory/template_lab_next_batch_chunks")
DEFAULT_RECOVERY_QUEUE = Path("generation_two/memory/template_lab_next_batch_recovery_queue.jsonl")
DEFAULT_RECOVERY_REPORT = Path("generation_two/reports/template_lab_next_batch_recovery_report.md")

TERMINAL_MARKERS = (
    "simulation_succeeded",
    "simulated_success",
    "completed_success",
    "skipped_existing_success",
    "existing_success_skipped_with_metrics",
    "existing_success_skipped",
    "existing_success",
    "completed_missing_metrics",
    "failed_without_progress_url",
    "timeout",
    "failed",
    "lifecycle_error",
    "syntax_error",
    "invalid_expression",
    "quality_reject",
    "poll_later_failed",
)
PENDING_MARKERS = (
    "poll_once_pending",
    "submitted_pending_monitor",
    "submitted",
    "running",
    "pending",
    "pending_or_running_with_progress_url",
    "skipped_existing_pending_running_progress_url",
)
TERMINAL_SUCCESS_MARKERS = (
    "simulation_succeeded",
    "simulated_success",
    "completed_success",
    "skipped_existing_success_with_metrics",
    "skipped_existing_success",
    "existing_success_skipped_with_metrics",
    "existing_success_skipped",
    "existing_success",
    "skipped_existing_success",
)
TERMINAL_FAILURE_MARKERS = (
    "failed",
    "timeout",
    "lifecycle_error",
    "syntax_error",
    "invalid_expression",
    "quality_reject",
    "poll_later_failed",
)


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        return {"schema_version": "p9b_v1", "generated_at": "", "latest_batch_id": "", "batches": []}
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"schema_version": "p9b_v1", "generated_at": "", "latest_batch_id": "", "batches": []}
    return value if isinstance(value, dict) else {"schema_version": "p9b_v1", "generated_at": "", "latest_batch_id": "", "batches": []}


def discover_used_batch_ids(
    *,
    registry_path: str | Path = DEFAULT_REGISTRY,
    state_path: str | Path = Path("generation_two/memory/template_lab_next_batch_state.json"),
    simulation_state_path: str | Path = DEFAULT_SIMULATION_STATE,
    simulation_results_dir: str | Path = DEFAULT_SIMULATION_RESULTS_DIR,
    chunks_dir: str | Path = DEFAULT_NEXT_BATCH_CHUNKS_DIR,
) -> set[str]:
    used: set[str] = set()
    registry = load_registry(registry_path)
    for batch in _list(registry.get("batches")):
        batch_id = _text(_mapping(batch).get("batch_id"))
        if batch_id:
            used.add(batch_id)
    for path in [Path(state_path), Path(simulation_state_path)]:
        if path.exists():
            used.update(_batch_ids_in_text(path.read_text(encoding="utf-8", errors="ignore")))
    results_root = Path(simulation_results_dir)
    if results_root.exists():
        for path_text in glob.glob(str(results_root / "*next_batch*.jsonl")):
            path = Path(path_text)
            used.update(_batch_ids_in_text(path.name))
            used.update(_batch_ids_in_text(path.read_text(encoding="utf-8", errors="ignore")))
    chunk_root = Path(chunks_dir)
    if chunk_root.exists():
        for path in chunk_root.rglob("*next_batch*"):
            used.update(_batch_ids_in_text(str(path)))
    return used


def next_unused_batch_id(used: Iterable[str], requested: str | None = None) -> str:
    used_set = set(used)
    if requested:
        if requested in used_set:
            raise ValueError(f"Requested batch_id already used: {requested}")
        return requested
    max_id = 0
    for item in used_set:
        match = re.fullmatch(r"next_batch_(\d{4})", item)
        if match:
            max_id = max(max_id, int(match.group(1)))
    return f"next_batch_{max_id + 1:04d}"


def batch_number(batch_id: str) -> str:
    match = re.fullmatch(r"next_batch_(\d{4})", _text(batch_id))
    return match.group(1) if match else "0001"


def versioned_queue_id(batch_id: str, ordinal: int) -> str:
    return f"template_lab_next_batch_{batch_number(batch_id)}_{ordinal:06d}"


def versioned_queue_path(batch_id: str) -> Path:
    return Path(f"generation_two/memory/template_lab_next_batch_queue_{batch_id}.jsonl")


def versioned_chunks_dir(batch_id: str) -> Path:
    return DEFAULT_NEXT_BATCH_CHUNKS_DIR / batch_id


def scan_active_pending(
    *,
    simulation_state_path: str | Path = DEFAULT_SIMULATION_STATE,
    simulation_results_dir: str | Path = DEFAULT_SIMULATION_RESULTS_DIR,
) -> list[dict[str, Any]]:
    reconciled = reconcile_next_batch_queue_statuses(
        simulation_state_path=simulation_state_path,
        simulation_results_dir=simulation_results_dir,
    )
    return [row for row in reconciled.values() if row.get("reconciled_status") == "pending"]


def active_pending_from_reconciled(reconciled_statuses: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in reconciled_statuses.values()
        if _text(row.get("reconciled_status")) == "pending"
    ]


def reconcile_next_batch_queue_statuses(
    *,
    simulation_state_path: str | Path = DEFAULT_SIMULATION_STATE,
    simulation_results_dir: str | Path = DEFAULT_SIMULATION_RESULTS_DIR,
) -> dict[str, dict[str, Any]]:
    observations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _load_observed_rows(simulation_state_path=simulation_state_path, simulation_results_dir=simulation_results_dir):
        queue_id = _text(row.get("queue_id"))
        if _is_next_batch_queue_id(queue_id):
            observations[queue_id].append(row)
    return {queue_id: _reconcile_observations(queue_id, rows) for queue_id, rows in observations.items()}


def is_active_pending_row(row: Mapping[str, Any]) -> bool:
    if _text(row.get("reconciled_status")) == "pending":
        return True
    if _text(row.get("alpha_id")):
        return False
    progress = _progress_url(row)
    if not progress:
        return False
    status_blob = " ".join(
        _text(row.get(key)).lower()
        for key in ("latest_status", "simulation_status", "state_classification", "error_message", "reason")
    )
    if any(marker in status_blob for marker in TERMINAL_MARKERS):
        return False
    return bool(any(marker in status_blob for marker in PENDING_MARKERS) or row.get("should_resume_next") is True)


def reconcile_registry(
    registry: Mapping[str, Any],
    *,
    reconciled_statuses: Mapping[str, Mapping[str, Any]],
    generated_at: str | None = None,
) -> dict[str, Any]:
    data = dict(registry)
    false_pending_resolved = {_text(item) for item in _list(data.get("false_pending_resolved_queue_ids")) if _text(item)}
    recovered_completed = {_text(item) for item in _list(data.get("recovered_completed_queue_ids")) if _text(item)}
    batches: list[dict[str, Any]] = []
    for batch in [_mapping(row) for row in _list(data.get("batches"))]:
        pending_ids = {_text(item) for item in _list(batch.get("pending_queue_ids")) if _text(item)}
        completed_ids = {_text(item) for item in _list(batch.get("completed_queue_ids")) if _text(item)}
        failed_ids = {_text(item) for item in _list(batch.get("failed_queue_ids")) if _text(item)}
        completed_details = _list(batch.get("completed_results"))
        failed_details = _list(batch.get("failed_results"))
        for queue_id, status in reconciled_statuses.items():
            if queue_id not in pending_ids and queue_id not in completed_ids and queue_id not in failed_ids:
                continue
            category = _text(status.get("reconciled_status"))
            if category == "completed":
                if queue_id in pending_ids or status.get("had_pending_observation"):
                    false_pending_resolved.add(queue_id)
                pending_ids.discard(queue_id)
                completed_ids.add(queue_id)
                recovered_completed.add(queue_id)
                completed_details = _upsert_result_detail(completed_details, status)
            elif category == "failed":
                if queue_id in pending_ids or status.get("had_pending_observation"):
                    false_pending_resolved.add(queue_id)
                pending_ids.discard(queue_id)
                failed_ids.add(queue_id)
                failed_details = _upsert_result_detail(failed_details, status)
        batch["pending_queue_ids"] = sorted(pending_ids)
        batch["completed_queue_ids"] = sorted(completed_ids)
        batch["failed_queue_ids"] = sorted(failed_ids)
        if completed_details:
            batch["completed_results"] = completed_details
        if failed_details:
            batch["failed_results"] = failed_details
        selected = int(batch.get("selected_candidates") or 0)
        if pending_ids:
            batch["status"] = "pending"
        elif selected == 0 and (completed_ids or failed_ids):
            batch["status"] = "completed"
        elif selected > 0 and len(completed_ids | failed_ids) >= selected:
            batch["status"] = "completed"
        batches.append(batch)
    active_pending = [
        queue_id
        for queue_id, status in reconciled_statuses.items()
        if _text(status.get("reconciled_status")) == "pending"
    ]
    data["batches"] = batches
    data["active_pending_queue_ids"] = sorted(active_pending)
    data["active_pending_queue_ids_after_reconciliation"] = sorted(active_pending)
    data["recovered_completed_queue_ids"] = sorted(recovered_completed)
    data["false_pending_resolved_queue_ids"] = sorted(false_pending_resolved)
    data["recommended_poll_commands"] = recommended_poll_commands([reconciled_statuses[qid] for qid in active_pending])
    if generated_at:
        data["generated_at"] = generated_at
    return data


def write_registry(
    registry: Mapping[str, Any],
    *,
    registry_path: str | Path = DEFAULT_REGISTRY,
    report_path: str | Path = DEFAULT_REGISTRY_REPORT,
) -> dict[str, str]:
    registry_target = Path(registry_path)
    report_target = Path(report_path)
    if report_path == DEFAULT_REGISTRY_REPORT and registry_target != DEFAULT_REGISTRY:
        report_target = registry_target.with_name("template_lab_next_batch_registry_report.md")
    registry_target.parent.mkdir(parents=True, exist_ok=True)
    report_target.parent.mkdir(parents=True, exist_ok=True)
    registry_target.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_target.write_text(render_registry_report(registry), encoding="utf-8")
    return {"registry": str(registry_target), "registry_report": str(report_target)}


def update_registry_with_batch(
    registry: Mapping[str, Any],
    *,
    batch_id: str,
    created_at: str,
    queue_path: str,
    chunks_dir: str,
    chunk_paths: Sequence[str],
    selected_candidates: int,
    source_recommendation: str,
    active_pending: Sequence[Mapping[str, Any]] = (),
    status: str = "created",
) -> dict[str, Any]:
    data = dict(registry)
    batches = [_mapping(row) for row in _list(data.get("batches"))]
    entry = {
        "batch_id": batch_id,
        "created_at": created_at,
        "queue_path": queue_path,
        "chunks_dir": chunks_dir,
        "chunk_paths": list(chunk_paths),
        "selected_candidates": selected_candidates,
        "submitted_queue_ids": [],
        "pending_queue_ids": [_text(row.get("queue_id")) for row in active_pending],
        "completed_queue_ids": [],
        "failed_queue_ids": [],
        "status": status,
        "source_recommendation": source_recommendation or "unknown",
    }
    batches = [row for row in batches if row.get("batch_id") != batch_id]
    batches.append(entry)
    active_pending_ids = [_text(row.get("queue_id")) for row in active_pending if _text(row.get("queue_id"))]
    data.update(
        {
            "schema_version": "p9b_v1",
            "generated_at": created_at,
            "latest_batch_id": batch_id,
            "batches": batches,
            "active_pending_queue_ids": sorted(set(active_pending_ids)),
            "active_pending_queue_ids_after_reconciliation": sorted(set(active_pending_ids)),
            "recommended_poll_commands": recommended_poll_commands(active_pending),
        }
    )
    return data


def build_recovery_queue(
    *,
    simulation_state_path: str | Path = DEFAULT_SIMULATION_STATE,
    simulation_results_dir: str | Path = DEFAULT_SIMULATION_RESULTS_DIR,
    out_queue: str | Path = DEFAULT_RECOVERY_QUEUE,
    out_report: str | Path = DEFAULT_RECOVERY_REPORT,
    generated_at: str | None = None,
) -> dict[str, Any]:
    generated_at = generated_at or _now()
    pending = scan_active_pending(simulation_state_path=simulation_state_path, simulation_results_dir=simulation_results_dir)
    rows = []
    for row in sorted(pending, key=lambda item: _text(item.get("queue_id"))):
        recovered = {
            "queue_id": _text(row.get("queue_id")),
            "progress_url": _progress_url(row),
            "simulation_url": _progress_url(row),
            "candidate_id": _text(row.get("candidate_id")),
            "template_id": _text(row.get("template_id")),
            "expression": _text(row.get("expression")),
            "settings": _mapping(row.get("settings")),
            "status": "pending_simulation",
            "simulation_mode": "poll_recovery_only",
            "auto_simulate_allowed": True,
            "auto_submit_allowed": False,
            "submit_alpha_allowed": False,
            "submitted_alpha": False,
            "safe_to_simulate": True,
            "preflight_status": "safe_to_simulate",
            "source": "p9b_pending_recovery",
            "generated_by": "P9B_PENDING_RECOVERY",
        }
        recovered["recovered_metadata_incomplete"] = not all(
            _text(recovered.get(key)) for key in ("queue_id", "progress_url", "expression", "template_id", "candidate_id")
        )
        rows.append(recovered)
    out_queue_path = Path(out_queue)
    out_report_path = Path(out_report)
    out_queue_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_queue_path, rows)
    report = render_recovery_report(rows, out_queue_path, generated_at)
    out_report_path.write_text(report, encoding="utf-8")
    return {"queue_rows": rows, "queue_path": str(out_queue_path), "report_path": str(out_report_path), "report": report}


def render_registry_report(registry: Mapping[str, Any]) -> str:
    batches = [_mapping(row) for row in _list(registry.get("batches"))]
    active_pending_queue_ids = [_text(item) for item in _list(registry.get("active_pending_queue_ids")) if _text(item)]
    recovered_completed_queue_ids = [_text(item) for item in _list(registry.get("recovered_completed_queue_ids")) if _text(item)]
    false_pending_resolved_queue_ids = [_text(item) for item in _list(registry.get("false_pending_resolved_queue_ids")) if _text(item)]
    recommended_commands = [_text(item) for item in _list(registry.get("recommended_poll_commands")) if _text(item)]
    lines = [
        "# Template Lab Next Batch Registry Report",
        "",
        f"- Generated: {registry.get('generated_at', '')}",
        f"- Latest batch id: {registry.get('latest_batch_id', '')}",
        f"- Batch count: {len(batches)}",
        f"- Active pending detected: {str(bool(active_pending_queue_ids)).lower()}",
        f"- Active pending queue ids: {', '.join(active_pending_queue_ids) if active_pending_queue_ids else 'none'}",
        f"- Active pending queue ids after reconciliation: {', '.join(active_pending_queue_ids) if active_pending_queue_ids else 'none'}",
        f"- Recovered completed queue ids: {', '.join(recovered_completed_queue_ids) if recovered_completed_queue_ids else 'none'}",
        f"- False pending resolved queue ids: {', '.join(false_pending_resolved_queue_ids) if false_pending_resolved_queue_ids else 'none'}",
        "",
        "| batch_id | status | selected | pending | queue_path |",
        "| --- | --- | --- | --- | --- |",
    ]
    for batch in batches:
        lines.append(
            f"| {batch.get('batch_id', '')} | {batch.get('status', '')} | {batch.get('selected_candidates', 0)} | "
            f"{len(_list(batch.get('pending_queue_ids')))} | {batch.get('queue_path', '')} |"
        )
    if recommended_commands:
        lines.extend(["", "## Recommended Pending Poll Command", "", f"```bash\n{recommended_commands[0]}\n```"])
    return "\n".join(lines).rstrip() + "\n"


def render_recovery_report(rows: Sequence[Mapping[str, Any]], queue_path: Path, generated_at: str) -> str:
    command = (
        "python -u generation_two\\tools\\run_template_lab_batch_cycle.py "
        f"--queue {queue_path} --chunk-id next_batch_recovery_0001 --execute-poll --run-bridge --max-poll 5 --verbose"
    )
    lines = [
        "# Template Lab Next Batch Recovery Report",
        "",
        f"- Generated: {generated_at}",
        f"- Recovered pending rows: {len(rows)}",
        f"- Recovery queue: {queue_path}",
        "",
        "## Pending Queue IDs",
        "",
    ]
    lines.extend(f"- {row.get('queue_id')} progress_url={_mask_url(row.get('progress_url'))}" for row in rows) if rows else lines.append("None.")
    lines.extend(["", "## Recovery Poll Command", "", f"```bash\n{command}\n```"])
    return "\n".join(lines).rstrip() + "\n"


def recommended_poll_commands(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        return []
    return [
        "python -u generation_two\\tools\\run_template_lab_batch_cycle.py --queue generation_two\\memory\\template_lab_next_batch_recovery_queue.jsonl --chunk-id next_batch_recovery_0001 --execute-poll --run-bridge --max-poll 5 --verbose"
    ]


def _load_observed_rows(
    *,
    simulation_state_path: str | Path,
    simulation_results_dir: str | Path,
) -> list[dict[str, Any]]:
    rows = []
    for row in _load_jsonl(Path(simulation_state_path)):
        rows.append({**row, "_p9c_source_kind": "simulation_state", "_p9c_source_path": str(simulation_state_path)})
    root = Path(simulation_results_dir)
    if root.exists():
        for path_text in glob.glob(str(root / "*next_batch*.jsonl")):
            for row in _load_jsonl(Path(path_text)):
                rows.append({**row, "_p9c_source_kind": "simulation_result", "_p9c_source_path": path_text})
    return rows


def _reconcile_observations(queue_id: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    classified = [(_classify_observation(row), _mapping(row)) for row in rows]
    # Terminal rows close stale progress-url rows. This intentionally prefers
    # result semantics over fragile filesystem modification time.
    for category in ("completed", "failed", "pending"):
        matching = [row for status, row in classified if status == category]
        if matching:
            row = _best_observation(matching)
            return _status_record(queue_id, category, row, rows)
    row = _best_observation([row for _, row in classified])
    return _status_record(queue_id, "unknown", row, rows)


def _classify_observation(row: Mapping[str, Any]) -> str:
    blob = _status_blob(row)
    alpha_id = _text(row.get("alpha_id") or row.get("existing_success_alpha_id"))
    if any(marker in blob for marker in TERMINAL_SUCCESS_MARKERS):
        return "completed"
    if "completed_missing_metrics" in blob and alpha_id:
        return "completed"
    if alpha_id and any(marker in blob for marker in ("completed", "success")):
        return "completed"
    if any(marker in blob for marker in TERMINAL_FAILURE_MARKERS):
        return "failed"
    if _progress_url(row) and (any(marker in blob for marker in PENDING_MARKERS) or row.get("should_resume_next") is True):
        return "pending"
    if _progress_url(row) and not alpha_id:
        return "pending"
    return "unknown"


def _status_record(queue_id: str, category: str, row: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    classified_rows = [_classify_observation(item) for item in rows]
    return {
        **_mapping(row),
        "queue_id": queue_id,
        "reconciled_status": category,
        "had_pending_observation": "pending" in classified_rows,
        "observed_statuses": sorted({_status_blob(item) for item in rows if _status_blob(item)}),
        "alpha_id": _text(row.get("alpha_id") or row.get("existing_success_alpha_id")),
        "sharpe": row.get("sharpe"),
        "fitness": row.get("fitness"),
        "simulation_url": _progress_url(row),
    }


def _best_observation(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    return max(rows, key=_observation_score)


def _observation_score(row: Mapping[str, Any]) -> tuple[int, int, str]:
    source_kind = 1 if _text(row.get("_p9c_source_kind")) == "simulation_result" else 0
    has_metrics = 1 if row.get("sharpe") is not None or row.get("fitness") is not None else 0
    timestamp = _text(row.get("created_at") or row.get("imported_at_utc") or row.get("last_seen_at_utc") or row.get("submitted_at_utc"))
    return (source_kind, has_metrics, timestamp)


def _status_blob(row: Mapping[str, Any]) -> str:
    raw_summary = _mapping(row.get("raw_result_summary"))
    fields = [
        row.get("latest_status"),
        row.get("simulation_status"),
        row.get("state_classification"),
        row.get("bridge_status"),
        row.get("normalized_status"),
        row.get("status"),
        row.get("error_message"),
        row.get("error_type"),
        row.get("reason"),
        row.get("existing_success_source_status"),
        raw_summary.get("state_classification"),
        raw_summary.get("lifecycle_status"),
        raw_summary.get("existing_success_source_status"),
    ]
    return " ".join(_text(item).lower() for item in fields if _text(item))


def _upsert_result_detail(details: Sequence[Any], status: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = [_mapping(item) for item in details]
    queue_id = _text(status.get("queue_id"))
    detail = {
        "queue_id": queue_id,
        "alpha_id": _text(status.get("alpha_id")),
        "sharpe": status.get("sharpe"),
        "fitness": status.get("fitness"),
        "reconciled_status": _text(status.get("reconciled_status")),
    }
    rows = [row for row in rows if _text(row.get("queue_id")) != queue_id]
    rows.append(detail)
    return rows


def _batch_ids_in_text(text: str) -> set[str]:
    found = {f"next_batch_{match}" for match in re.findall(r"next_batch_(\d{4})", text)}
    if re.search(r"template_lab_next_batch_\d{6}\b", text):
        found.add("next_batch_0001")
    return found


def _is_next_batch_queue_id(queue_id: str) -> bool:
    return bool(re.match(r"template_lab_next_batch_(?:\d{4}_)?\d{6}$", queue_id))


def _progress_url(row: Mapping[str, Any]) -> str:
    raw_summary = _mapping(row.get("raw_result_summary"))
    return _text(row.get("progress_url") or row.get("simulation_url") or raw_summary.get("progress_url"))


def _mask_url(url: Any) -> str:
    text = _text(url)
    if not text:
        return ""
    return text[:42] + "..." if len(text) > 45 else text


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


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


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
