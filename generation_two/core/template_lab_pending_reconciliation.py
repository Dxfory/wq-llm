"""P11B local-only pending reconciliation and readiness checks."""

from __future__ import annotations

import glob
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_SIMULATION_STATE = Path("generation_two/memory/template_lab_simulation_state.jsonl")
DEFAULT_SIMULATION_RESULTS_DIR = Path("generation_two/memory/template_lab_simulation_results")
DEFAULT_REGISTRY = Path("generation_two/memory/template_lab_next_batch_registry.json")
DEFAULT_TRUSTED_RESULT_INDEX = Path("generation_two/memory/template_lab_trusted_result_index.json")
DEFAULT_COLLISION_QUARANTINE = Path("generation_two/memory/template_lab_collision_quarantine.json")
DEFAULT_PROVENANCE_AUDIT = Path("generation_two/memory/template_lab_result_provenance_audit.jsonl")
DEFAULT_NEXT_BATCH_STATE = Path("generation_two/memory/template_lab_next_batch_state.json")
DEFAULT_NEXT_BATCH_MANIFEST = Path("generation_two/memory/template_lab_next_batch_manifest.json")
DEFAULT_RECONCILIATION_STATE = Path("generation_two/memory/template_lab_pending_reconciliation_state.json")
DEFAULT_RECONCILIATION_AUDIT = Path("generation_two/memory/template_lab_pending_reconciliation_audit.jsonl")
DEFAULT_RECONCILIATION_REPORT = Path("generation_two/reports/template_lab_pending_reconciliation_report.md")
DEFAULT_READINESS_STATE = Path("generation_two/memory/template_lab_system_readiness_state.json")
DEFAULT_READINESS_REPORT = Path("generation_two/reports/template_lab_system_readiness_report.md")
DEFAULT_RUNTIME_MODE = Path("generation_two/config/template_lab_runtime_mode.json")
DEFAULT_FULL_DRY_RUN_STATE = Path("generation_two/memory/template_lab_full_system_dry_run_state.json")
DEFAULT_DASHBOARD_STATE = Path("generation_two/memory/template_lab_mining_dashboard.json")
DEFAULT_LLM_MANUAL_RESPONSE = Path("generation_two/memory/template_lab_llm_response_manual.json")
DEFAULT_LLM_VALIDATED_RESPONSE = Path("generation_two/memory/template_lab_llm_response_validated.json")
DEFAULT_LLM_RESPONSE_TEMPLATE = Path("generation_two/memory/template_lab_llm_response_template.json")
DEFAULT_PENDING_DECISIONS_APPLIED = Path("generation_two/memory/template_lab_pending_decisions_applied.json")

SCHEMA_VERSION = "p11b_v1"

TERMINAL_SUCCESS_MARKERS = {
    "simulation_succeeded",
    "simulated_success",
    "completed_success",
    "existing_success_skipped_with_metrics",
    "skipped_existing_success_with_metrics",
    "trusted_recovered",
}
TERMINAL_FAILURE_MARKERS = {
    "failed",
    "timeout",
    "lifecycle_error",
    "poll_later_failed",
    "syntax_error",
    "invalid_expression",
    "failed_without_progress_url",
    "api_submit_hard_timeout",
}
PENDING_MARKERS = {
    "submitted_pending_monitor",
    "pending_or_running_with_progress_url",
    "poll_once_pending",
    "poll_once_running",
    "poll_later_pending",
    "poll_later_running",
    "still_running_with_progress_url",
    "running",
    "pending",
    "submitted",
}
NON_TERMINAL_LOCAL_MARKERS = {
    "poll_only_no_progress_url",
    "skipped_limit",
    "not_submitted_due_to_limit",
    "pending_simulation",
}
RESOLVED_CLASSIFICATIONS = {
    "terminal_success",
    "terminal_failure",
    "stale_pending_resolved",
    "contaminated_pending_ignored",
}
UNRESOLVED_CLASSIFICATIONS = {
    "genuinely_pending_local_only",
    "unknown_needs_human_review",
}


def reconcile_pending_state(
    *,
    simulation_state_path: str | Path = DEFAULT_SIMULATION_STATE,
    simulation_results_dir: str | Path = DEFAULT_SIMULATION_RESULTS_DIR,
    registry_path: str | Path = DEFAULT_REGISTRY,
    trusted_result_index_path: str | Path = DEFAULT_TRUSTED_RESULT_INDEX,
    collision_quarantine_path: str | Path = DEFAULT_COLLISION_QUARANTINE,
    provenance_audit_path: str | Path = DEFAULT_PROVENANCE_AUDIT,
    next_batch_state_path: str | Path = DEFAULT_NEXT_BATCH_STATE,
    next_batch_manifest_path: str | Path = DEFAULT_NEXT_BATCH_MANIFEST,
    update_registry: bool = True,
    generated_at: str | None = None,
) -> dict[str, Any]:
    generated = generated_at or _utc_now()
    registry, registry_status = _read_json_mapping(registry_path)
    trusted_index, trusted_status = _read_json_mapping(trusted_result_index_path)
    quarantine, quarantine_status = _read_json_mapping(collision_quarantine_path)
    next_state, next_state_status = _read_json_mapping(next_batch_state_path)
    manifest, manifest_status = _read_json_mapping(next_batch_manifest_path)
    provenance_rows, provenance_status = _read_jsonl(provenance_audit_path, source_kind="provenance_audit")
    state_rows, state_status = _read_jsonl(simulation_state_path, source_kind="simulation_state")
    result_rows, result_status = _read_result_rows(simulation_results_dir)

    active_before = sorted(
        _active_queue_ids_from_registry(registry)
        | _active_queue_ids_from_mapping(next_state)
        | _active_queue_ids_from_mapping(manifest)
        | _active_pending_queue_ids_from_rows(state_rows + result_rows + provenance_rows)
    )
    observations = _observations_by_queue_id(
        rows=state_rows + result_rows + provenance_rows,
        registry=registry,
        next_state=next_state,
        manifest=manifest,
        active_queue_ids=active_before,
    )
    trusted_queue_ids = _string_set(trusted_index.get("trusted_queue_ids"))
    untrusted_queue_ids = _string_set(trusted_index.get("untrusted_queue_ids"))
    contaminated_queue_ids = _string_set(quarantine.get("contaminated_queue_ids"))
    trusted_recovered_queue_ids = _string_set(quarantine.get("trusted_recovered_queue_ids"))

    audit_rows = [
        _classify_queue_id(
            queue_id,
            observations.get(queue_id, []),
            active_before=True,
            trusted_queue_ids=trusted_queue_ids,
            untrusted_queue_ids=untrusted_queue_ids,
            contaminated_queue_ids=contaminated_queue_ids,
            trusted_recovered_queue_ids=trusted_recovered_queue_ids,
        )
        for queue_id in active_before
    ]
    active_after = sorted(
        row["queue_id"]
        for row in audit_rows
        if row.get("classification") in UNRESOLVED_CLASSIFICATIONS
    )
    counts = Counter(str(row.get("classification") or "unknown_needs_human_review") for row in audit_rows)
    resolved = [row["queue_id"] for row in audit_rows if row.get("classification") in RESOLVED_CLASSIFICATIONS]
    unresolved = [row["queue_id"] for row in audit_rows if row.get("classification") in UNRESOLVED_CLASSIFICATIONS]
    state = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated,
        "local_only": True,
        "worldquant_api_called": False,
        "simulation_submit_called": False,
        "simulation_poll_called": False,
        "submit_alpha_called": False,
        "database_modified": False,
        "active_pending_before_reconciliation": active_before,
        "active_pending_after_reconciliation": active_after,
        "active_pending_count_before": len(active_before),
        "active_pending_count_after": len(active_after),
        "resolved_queue_ids": resolved,
        "unresolved_queue_ids": unresolved,
        "classification_counts": dict(sorted(counts.items())),
        "audit_row_count": len(audit_rows),
        "input_file_status": {
            "simulation_state": state_status,
            "simulation_results": result_status,
            "registry": registry_status,
            "trusted_result_index": trusted_status,
            "collision_quarantine": quarantine_status,
            "provenance_audit": provenance_status,
            "next_batch_state": next_state_status,
            "next_batch_manifest": manifest_status,
        },
        "registry_updated": False,
        "registry_path": str(Path(registry_path)),
    }
    if update_registry:
        updated = update_registry_with_reconciliation(registry, audit_rows, generated_at=generated)
        _write_json(registry_path, updated)
        state["registry_updated"] = True
    return {"state": state, "audit_rows": audit_rows}


def write_pending_reconciliation_outputs(
    result: Mapping[str, Any],
    *,
    state_path: str | Path = DEFAULT_RECONCILIATION_STATE,
    audit_path: str | Path = DEFAULT_RECONCILIATION_AUDIT,
    report_path: str | Path = DEFAULT_RECONCILIATION_REPORT,
) -> dict[str, str]:
    state = _mapping(result.get("state"))
    audit_rows = [_mapping(row) for row in _list(result.get("audit_rows"))]
    state = dict(state)
    state["audit_path"] = str(Path(audit_path))
    state["report_path"] = str(Path(report_path))
    _write_json(state_path, state)
    _write_jsonl(audit_path, audit_rows)
    _write_text(report_path, render_pending_reconciliation_report(state, audit_rows))
    return {"state": str(Path(state_path)), "audit": str(Path(audit_path)), "report": str(Path(report_path))}


def update_registry_with_reconciliation(
    registry: Mapping[str, Any],
    audit_rows: Sequence[Mapping[str, Any]],
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    data = dict(registry)
    rows_by_id = {_text(row.get("queue_id")): dict(row) for row in audit_rows if _text(row.get("queue_id"))}
    resolved_ids = {
        queue_id
        for queue_id, row in rows_by_id.items()
        if _text(row.get("classification")) in RESOLVED_CLASSIFICATIONS
    }
    unresolved_ids = {
        queue_id
        for queue_id, row in rows_by_id.items()
        if _text(row.get("classification")) in UNRESOLVED_CLASSIFICATIONS
    }
    ignored_ids = {
        queue_id
        for queue_id, row in rows_by_id.items()
        if _text(row.get("classification")) in {"stale_pending_resolved", "contaminated_pending_ignored"}
    }
    completed_ids = {
        queue_id
        for queue_id, row in rows_by_id.items()
        if _text(row.get("classification")) == "terminal_success"
    }
    failed_ids = {
        queue_id
        for queue_id, row in rows_by_id.items()
        if _text(row.get("classification")) == "terminal_failure"
    }
    batches: list[dict[str, Any]] = []
    for batch in [_mapping(row) for row in _list(data.get("batches"))]:
        pending = _string_set(batch.get("pending_queue_ids"))
        completed = _string_set(batch.get("completed_queue_ids"))
        failed = _string_set(batch.get("failed_queue_ids"))
        ignored = _string_set(batch.get("ignored_queue_ids"))
        details = [_mapping(row) for row in _list(batch.get("p11b_reconciliation_results"))]
        for queue_id in sorted(rows_by_id):
            if queue_id not in pending and queue_id not in completed and queue_id not in failed and queue_id not in ignored:
                continue
            if queue_id in resolved_ids:
                pending.discard(queue_id)
            if queue_id in completed_ids:
                completed.add(queue_id)
            elif queue_id in failed_ids:
                failed.add(queue_id)
            elif queue_id in ignored_ids:
                ignored.add(queue_id)
            details = _upsert_detail(details, rows_by_id[queue_id])
        batch["pending_queue_ids"] = sorted(pending)
        batch["completed_queue_ids"] = sorted(completed)
        batch["failed_queue_ids"] = sorted(failed)
        if ignored:
            batch["ignored_queue_ids"] = sorted(ignored)
        if details:
            batch["p11b_reconciliation_results"] = details
        selected = _int(batch.get("selected_candidates"), 0)
        if pending:
            batch["status"] = "pending"
        elif selected and len(completed | failed | ignored) >= selected:
            batch["status"] = "completed"
        elif not selected and (completed or failed or ignored):
            batch["status"] = "completed"
        batches.append(batch)
    data["batches"] = batches
    data["active_pending_queue_ids"] = sorted(unresolved_ids)
    data["active_pending_queue_ids_after_reconciliation"] = sorted(unresolved_ids)
    data["p11b_resolved_queue_ids"] = sorted(resolved_ids)
    data["p11b_unresolved_queue_ids"] = sorted(unresolved_ids)
    data["p11b_ignored_queue_ids"] = sorted(ignored_ids)
    data["p11b_pending_reconciliation"] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at or _utc_now(),
        "resolved_queue_ids": sorted(resolved_ids),
        "unresolved_queue_ids": sorted(unresolved_ids),
        "classification_counts": dict(sorted(Counter(_text(row.get("classification")) for row in rows_by_id.values()).items())),
        "local_only": True,
        "worldquant_api_called": False,
        "simulation_submit_called": False,
        "simulation_poll_called": False,
        "submit_alpha_called": False,
    }
    if generated_at:
        data["generated_at"] = generated_at
    return data


def build_system_readiness(
    *,
    runtime_mode_path: str | Path = DEFAULT_RUNTIME_MODE,
    pending_reconciliation_state_path: str | Path = DEFAULT_RECONCILIATION_STATE,
    provenance_audit_path: str | Path = DEFAULT_PROVENANCE_AUDIT,
    registry_path: str | Path = DEFAULT_REGISTRY,
    full_dry_run_state_path: str | Path = DEFAULT_FULL_DRY_RUN_STATE,
    dashboard_state_path: str | Path = DEFAULT_DASHBOARD_STATE,
    trusted_result_index_path: str | Path = DEFAULT_TRUSTED_RESULT_INDEX,
    collision_quarantine_path: str | Path = DEFAULT_COLLISION_QUARANTINE,
    llm_manual_response_path: str | Path = DEFAULT_LLM_MANUAL_RESPONSE,
    llm_validated_response_path: str | Path = DEFAULT_LLM_VALIDATED_RESPONSE,
    llm_response_template_path: str | Path = DEFAULT_LLM_RESPONSE_TEMPLATE,
    pending_decisions_applied_path: str | Path = DEFAULT_PENDING_DECISIONS_APPLIED,
    generated_at: str | None = None,
) -> dict[str, Any]:
    from template_lab_runtime_safety import build_safety_status
    from template_lab_pending_decision import applied_decision_summary

    generated = generated_at or _utc_now()
    safety = build_safety_status(runtime_mode_path=runtime_mode_path)
    pending_state, pending_status = _read_json_mapping(pending_reconciliation_state_path)
    registry, registry_status = _read_json_mapping(registry_path)
    dry_run, dry_run_status = _read_json_mapping(full_dry_run_state_path)
    dashboard, dashboard_status = _read_json_mapping(dashboard_state_path)
    _, provenance_status = _read_jsonl(provenance_audit_path, source_kind="provenance_audit")
    trusted_index, trusted_status = _read_json_mapping(trusted_result_index_path)
    quarantine, quarantine_status = _read_json_mapping(collision_quarantine_path)
    applied_decisions, applied_status = _read_json_mapping(pending_decisions_applied_path)
    decision_summary = applied_decision_summary(applied_decisions)

    active_after = [_text(item) for item in _list(pending_state.get("active_pending_after_reconciliation")) if _text(item)]
    allowed_by_decision = set(_text(item) for item in _list(decision_summary.get("rows_allowed_to_continue_local_readiness")) if _text(item))
    unresolved_blocking_for_local = sorted(queue_id for queue_id in active_after if queue_id not in allowed_by_decision)
    decision_still_blocking = [_text(item) for item in _list(decision_summary.get("still_blocking_queue_ids")) if _text(item)]
    local_blocking_rows = sorted(set(unresolved_blocking_for_local + decision_still_blocking))
    runtime_safety_ready = safety.get("schema_version") == "p11_v1"
    no_simulation_mode_active = safety.get("mode") in {"development_no_simulation", "dry_run_only"}
    submit_blocked = safety.get("submit_allowed") is False
    poll_blocked = safety.get("poll_allowed") is False
    api_blocked = safety.get("worldquant_api_allowed") is False
    submit_alpha_blocked = safety.get("submit_alpha_allowed") is False
    provenance_ready = (
        provenance_status.get("status") == "ok"
        and trusted_status.get("status") == "ok"
        and quarantine_status.get("status") == "ok"
    )
    no_active_pending = pending_status.get("status") == "ok" and not active_after
    no_local_blocking_pending = pending_status.get("status") == "ok" and not local_blocking_rows
    next_batch_versioning_ready = bool(registry.get("latest_batch_id") and _list(registry.get("batches")))
    collision_quarantine_ready = quarantine_status.get("status") == "ok" and "contaminated_queue_ids" in quarantine
    dry_run_orchestrator_ready = (
        dry_run_status.get("status") == "ok"
        and dry_run.get("dry_run_completed") is True
        and dry_run.get("live_api_called") is False
        and dry_run.get("simulation_submit_poll_called") is False
        and dry_run.get("submit_alpha_called") is False
    )
    manual_llm_response_workflow_ready = any(
        Path(path).exists()
        for path in (llm_manual_response_path, llm_validated_response_path, llm_response_template_path)
    )
    dashboard_ready = dashboard_status.get("status") == "ok" and bool(dashboard)
    dimensions = {
        "runtime_safety_ready": runtime_safety_ready,
        "no_simulation_mode_active": no_simulation_mode_active,
        "submit_blocked": submit_blocked,
        "poll_blocked": poll_blocked,
        "worldquant_api_blocked": api_blocked,
        "submit_alpha_blocked": submit_alpha_blocked,
        "provenance_ready": provenance_ready,
        "no_active_pending_after_reconciliation": no_active_pending,
        "no_local_blocking_pending_after_decisions": no_local_blocking_pending,
        "next_batch_versioning_ready": next_batch_versioning_ready,
        "collision_quarantine_ready": collision_quarantine_ready,
        "dry_run_orchestrator_ready": dry_run_orchestrator_ready,
        "manual_llm_response_workflow_ready": manual_llm_response_workflow_ready,
        "dashboard_ready": dashboard_ready,
    }
    local_dimensions = dict(dimensions)
    local_dimensions["no_active_pending_after_reconciliation"] = True
    ready_local = all(local_dimensions.values())
    ready_future = bool(ready_local and safety.get("mode") == "live_simulation_unlocked" and safety.get("live_simulation_allowed") is True and no_active_pending)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated,
        "runtime_safety": safety,
        "readiness_dimensions": dimensions,
        "ready_for_local_system_development": ready_local,
        "ready_for_future_live_simulation": ready_future,
        "active_pending_after_reconciliation": active_after,
        "blocking_rows": local_blocking_rows,
        "deferred_pending_rows": _list(decision_summary.get("deferred_pending_rows")),
        "abandoned_pending_rows": _list(decision_summary.get("abandoned_pending_rows")),
        "manual_review_later_rows": _list(decision_summary.get("manual_review_later_rows")),
        "do_not_use_as_success_evidence_queue_ids": _list(decision_summary.get("do_not_use_as_success_evidence_queue_ids")),
        "do_not_use_for_duplicate_exclusion_queue_ids": _list(decision_summary.get("do_not_use_for_duplicate_exclusion_queue_ids")),
        "pending_decisions_valid": decision_summary.get("valid") is True,
        "blocking_reasons": [key for key, value in dimensions.items() if not value and key != "no_active_pending_after_reconciliation"],
        "future_live_blocking_reasons": (
            [key for key, value in dimensions.items() if not value]
            + ([] if safety.get("mode") == "live_simulation_unlocked" else ["runtime_mode_not_live_simulation_unlocked"])
        ),
        "local_only": True,
        "worldquant_api_called": False,
        "simulation_submit_called": False,
        "simulation_poll_called": False,
        "submit_alpha_called": False,
        "database_modified": False,
        "input_file_status": {
            "pending_reconciliation_state": pending_status,
            "provenance_audit": provenance_status,
            "registry": registry_status,
            "full_dry_run_state": dry_run_status,
            "dashboard_state": dashboard_status,
            "trusted_result_index": trusted_status,
            "collision_quarantine": quarantine_status,
            "pending_decisions_applied": applied_status,
        },
        "recommended_next_safe_command": (
            "python generation_two\\tools\\reconcile_template_lab_pending_state.py --verbose"
            if active_after
            else "python generation_two\\tools\\inspect_template_lab_system_readiness.py --verbose"
        ),
    }


def write_system_readiness_outputs(
    state: Mapping[str, Any],
    *,
    state_path: str | Path = DEFAULT_READINESS_STATE,
    report_path: str | Path = DEFAULT_READINESS_REPORT,
) -> dict[str, str]:
    payload = dict(state)
    payload["report_path"] = str(Path(report_path))
    _write_json(state_path, payload)
    _write_text(report_path, render_system_readiness_report(payload))
    return {"state": str(Path(state_path)), "report": str(Path(report_path))}


def render_pending_reconciliation_report(state: Mapping[str, Any], audit_rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# Template Lab Pending Reconciliation Report",
        "",
        f"- generated_at: {state.get('generated_at')}",
        f"- local only: {state.get('local_only')}",
        f"- WorldQuant API called: {state.get('worldquant_api_called')}",
        f"- simulation submit called: {state.get('simulation_submit_called')}",
        f"- simulation poll called: {state.get('simulation_poll_called')}",
        f"- Submit Alpha called: {state.get('submit_alpha_called')}",
        f"- DB modified: {state.get('database_modified')}",
        f"- active pending before: {state.get('active_pending_count_before')}",
        f"- active pending after: {state.get('active_pending_count_after')}",
        f"- unresolved queue ids: {', '.join(_list(state.get('unresolved_queue_ids'))) or 'none'}",
        f"- resolved queue ids: {', '.join(_list(state.get('resolved_queue_ids'))) or 'none'}",
        "",
        "## Classifications",
        "",
    ]
    for key, value in sorted(_mapping(state.get("classification_counts")).items()):
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Audit", "", "| queue_id | classification | reason | evidence |", "|---|---|---|---|"])
    for row in audit_rows:
        evidence = f"{row.get('evidence_status') or ''} {row.get('evidence_source_file') or ''}".strip()
        lines.append(f"| {row.get('queue_id')} | {row.get('classification')} | {row.get('reason')} | {evidence} |")
    return "\n".join(lines) + "\n"


def render_system_readiness_report(state: Mapping[str, Any]) -> str:
    dimensions = _mapping(state.get("readiness_dimensions"))
    safety = _mapping(state.get("runtime_safety"))
    lines = [
        "# Template Lab System Readiness Report",
        "",
        f"- generated_at: {state.get('generated_at')}",
        f"- runtime mode: {safety.get('mode')}",
        f"- submit allowed: {safety.get('submit_allowed')}",
        f"- poll allowed: {safety.get('poll_allowed')}",
        f"- WorldQuant API allowed: {safety.get('worldquant_api_allowed')}",
        f"- Submit Alpha allowed: {safety.get('submit_alpha_allowed')}",
        f"- ready for local system development: {state.get('ready_for_local_system_development')}",
        f"- ready for future live simulation: {state.get('ready_for_future_live_simulation')}",
        f"- active pending after reconciliation: {', '.join(_list(state.get('active_pending_after_reconciliation'))) or 'none'}",
        f"- blocking rows: {', '.join(_list(state.get('blocking_rows'))) or 'none'}",
        f"- deferred rows: {', '.join(_list(state.get('deferred_pending_rows'))) or 'none'}",
        f"- abandoned rows: {', '.join(_list(state.get('abandoned_pending_rows'))) or 'none'}",
        f"- manual review later rows: {', '.join(_list(state.get('manual_review_later_rows'))) or 'none'}",
        f"- WorldQuant API called: {state.get('worldquant_api_called')}",
        f"- simulation submit called: {state.get('simulation_submit_called')}",
        f"- simulation poll called: {state.get('simulation_poll_called')}",
        f"- Submit Alpha called: {state.get('submit_alpha_called')}",
        f"- DB modified: {state.get('database_modified')}",
        "",
        "## Readiness Dimensions",
        "",
    ]
    for key, value in dimensions.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Blocking Reasons", ""])
    blockers = _list(state.get("blocking_reasons"))
    lines.extend(f"- {item}" for item in blockers) if blockers else lines.append("- none")
    lines.extend(["", "## Future Live Blocking Reasons", ""])
    future_blockers = _list(state.get("future_live_blocking_reasons"))
    lines.extend(f"- {item}" for item in future_blockers) if future_blockers else lines.append("- none")
    return "\n".join(lines) + "\n"


def _classify_queue_id(
    queue_id: str,
    observations: Sequence[Mapping[str, Any]],
    *,
    active_before: bool,
    trusted_queue_ids: set[str],
    untrusted_queue_ids: set[str],
    contaminated_queue_ids: set[str],
    trusted_recovered_queue_ids: set[str],
) -> dict[str, Any]:
    trusted_recovered = queue_id in trusted_recovered_queue_ids or any(_text(row.get("provenance_status")) == "trusted_recovered" for row in observations)
    contaminated = queue_id in contaminated_queue_ids
    terminal_success = _best_terminal_success(observations, queue_id, trusted_queue_ids, untrusted_queue_ids, trusted_recovered)
    terminal_failure = _best_terminal_failure(observations)
    pending = _best_pending(observations)
    non_terminal = _best_non_terminal(observations)
    if contaminated and not trusted_recovered:
        classification = "contaminated_pending_ignored"
        reason = "queue_id appears in collision quarantine and has no trusted recovered row"
        evidence = _first(observations)
    elif terminal_success:
        classification = "terminal_success"
        reason = "trusted terminal success evidence exists locally"
        evidence = terminal_success
    elif terminal_failure:
        classification = "terminal_failure"
        reason = "terminal failure evidence exists locally"
        evidence = terminal_failure
    elif active_before and pending:
        classification = "genuinely_pending_local_only"
        reason = "local pending/running evidence exists and no trusted terminal evidence was found"
        evidence = pending
    elif active_before and non_terminal:
        classification = "stale_pending_resolved"
        reason = "active registry pending has only non-terminal local no-work evidence and no resumable progress"
        evidence = non_terminal
    else:
        classification = "unknown_needs_human_review"
        reason = "active queue_id has insufficient local evidence for automatic reconciliation"
        evidence = _first(observations)
    return {
        "schema_version": SCHEMA_VERSION,
        "queue_id": queue_id,
        "classification": classification,
        "reason": reason,
        "active_before_reconciliation": bool(active_before),
        "active_after_reconciliation": classification in UNRESOLVED_CLASSIFICATIONS,
        "trusted_recovered": bool(trusted_recovered),
        "contaminated": bool(contaminated),
        "trusted_queue_id": queue_id in trusted_queue_ids,
        "untrusted_queue_id": queue_id in untrusted_queue_ids,
        "observation_count": len(observations),
        "has_pending_evidence": bool(pending),
        "has_terminal_success_evidence": bool(terminal_success),
        "has_terminal_failure_evidence": bool(terminal_failure),
        "evidence_status": _status_blob(evidence) if evidence else "",
        "evidence_source_file": _text(evidence.get("source_file")) if evidence else "",
        "evidence_alpha_id": _text(evidence.get("alpha_id")) if evidence else "",
        "evidence_progress_url_present": bool(_progress_url(evidence)) if evidence else False,
    }


def _best_terminal_success(
    observations: Sequence[Mapping[str, Any]],
    queue_id: str,
    trusted_queue_ids: set[str],
    untrusted_queue_ids: set[str],
    trusted_recovered: bool,
) -> Mapping[str, Any] | None:
    if trusted_recovered:
        for row in observations:
            if _text(row.get("provenance_status")) == "trusted_recovered":
                return row
    for row in observations:
        blob = _direct_status_blob(row)
        trusted = _row_is_trusted(row, queue_id, trusted_queue_ids, untrusted_queue_ids)
        if trusted and any(marker in blob for marker in TERMINAL_SUCCESS_MARKERS):
            return row
        if trusted and _text(row.get("alpha_id")) and _has_terminal_metrics(row):
            return row
    return None


def _best_terminal_failure(observations: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    for row in observations:
        blob = _direct_status_blob(row)
        if any(marker in blob for marker in TERMINAL_FAILURE_MARKERS) and not any(marker in blob for marker in NON_TERMINAL_LOCAL_MARKERS):
            return row
    return None


def _best_pending(observations: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    for row in observations:
        blob = _status_blob(row)
        if row.get("should_resume_next") is True or _progress_url(row):
            if any(marker in blob for marker in PENDING_MARKERS):
                return row
    for row in observations:
        blob = _status_blob(row)
        if any(marker in blob for marker in PENDING_MARKERS) and not any(marker in blob for marker in TERMINAL_SUCCESS_MARKERS | TERMINAL_FAILURE_MARKERS):
            return row
    return None


def _best_non_terminal(observations: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    for row in observations:
        if any(marker in _status_blob(row) for marker in NON_TERMINAL_LOCAL_MARKERS):
            return row
    return None


def _observations_by_queue_id(
    *,
    rows: Sequence[Mapping[str, Any]],
    registry: Mapping[str, Any],
    next_state: Mapping[str, Any],
    manifest: Mapping[str, Any],
    active_queue_ids: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        queue_id = _text(row.get("queue_id"))
        if queue_id:
            result[queue_id].append(dict(row))
    for queue_id in active_queue_ids:
        for source_name, source in (("registry", registry), ("next_batch_state", next_state), ("next_batch_manifest", manifest)):
            if queue_id in _active_queue_ids_from_mapping(source):
                result[queue_id].append({"queue_id": queue_id, "status": "pending_simulation", "source_file": source_name, "source_kind": source_name})
    return result


def _active_queue_ids_from_registry(registry: Mapping[str, Any]) -> set[str]:
    ids = _active_queue_ids_from_mapping(registry)
    for batch in [_mapping(row) for row in _list(registry.get("batches"))]:
        ids.update(_string_set(batch.get("pending_queue_ids")))
    return {queue_id for queue_id in ids if _is_next_batch_queue_id(queue_id)}


def _active_queue_ids_from_mapping(value: Mapping[str, Any]) -> set[str]:
    ids = _string_set(value.get("active_pending_queue_ids"))
    ids.update(_string_set(value.get("active_pending_queue_ids_after_reconciliation")))
    return {queue_id for queue_id in ids if _is_next_batch_queue_id(queue_id)}


def _active_pending_queue_ids_from_rows(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    ids: set[str] = set()
    for row in rows:
        queue_id = _text(row.get("queue_id"))
        if not _is_next_batch_queue_id(queue_id):
            continue
        if _best_pending([row]):
            ids.add(queue_id)
    return ids


def _read_result_rows(results_dir: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = Path(results_dir)
    if not root.exists():
        return [], {"path": str(root), "status": "missing", "record_count": 0, "file_count": 0}
    rows: list[dict[str, Any]] = []
    files = sorted(glob.glob(str(root / "*.jsonl")))
    malformed = 0
    for file_name in files:
        loaded, status = _read_jsonl(file_name, source_kind="simulation_result")
        rows.extend(loaded)
        malformed += int(status.get("malformed_lines") or 0)
    return rows, {"path": str(root), "status": "ok", "record_count": len(rows), "file_count": len(files), "malformed_lines": malformed}


def _read_jsonl(path: str | Path, *, source_kind: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return [], {"path": str(source), "status": "missing", "record_count": 0, "malformed_lines": 0}
    rows: list[dict[str, Any]] = []
    malformed = 0
    for line_number, line in enumerate(source.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(value, dict):
            malformed += 1
            continue
        value.setdefault("source_file", str(source))
        value.setdefault("_source_file", str(source))
        value.setdefault("_source_line", line_number)
        value.setdefault("source_kind", source_kind)
        rows.append(value)
    return rows, {"path": str(source), "status": "ok", "record_count": len(rows), "malformed_lines": malformed}


def _read_json_mapping(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return {}, {"path": str(source), "status": "missing", "record_count": 0}
    try:
        value = json.loads(source.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return {}, {"path": str(source), "status": "malformed", "record_count": 0, "error": str(exc)}
    if not isinstance(value, dict):
        return {}, {"path": str(source), "status": "invalid", "record_count": 0}
    return value, {"path": str(source), "status": "ok", "record_count": 1}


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


def _row_is_trusted(row: Mapping[str, Any], queue_id: str, trusted_queue_ids: set[str], untrusted_queue_ids: set[str]) -> bool:
    if queue_id in untrusted_queue_ids:
        return False
    if row.get("trusted_for_dashboard") is True:
        return True
    if _text(row.get("provenance_status")) in {"trusted", "trusted_recovered"}:
        return True
    return queue_id in trusted_queue_ids


def _has_terminal_metrics(row: Mapping[str, Any]) -> bool:
    return any(row.get(key) not in (None, "") for key in ("sharpe", "fitness", "returns", "drawdown", "margin", "turnover"))


def _status_blob(row: Mapping[str, Any] | None) -> str:
    if not row:
        return ""
    values: list[str] = []
    for key in (
        "simulation_status",
        "normalized_status",
        "bridge_status",
        "state_classification",
        "status",
        "provenance_status",
        "gate_decision",
        "gate_reason",
        "error_type",
        "error_message",
        "reason",
    ):
        values.append(_text(row.get(key)).lower())
    raw = row.get("raw_result_summary")
    if isinstance(raw, Mapping):
        values.extend(_text(value).lower() for value in raw.values() if not isinstance(value, (dict, list)))
    return " ".join(value for value in values if value)


def _direct_status_blob(row: Mapping[str, Any] | None) -> str:
    if not row:
        return ""
    keys = (
        "simulation_status",
        "normalized_status",
        "bridge_status",
        "state_classification",
        "status",
        "provenance_status",
        "gate_decision",
        "gate_reason",
        "error_type",
        "error_message",
        "reason",
    )
    return " ".join(_text(row.get(key)).lower() for key in keys if _text(row.get(key)))


def _progress_url(row: Mapping[str, Any] | None) -> str:
    if not row:
        return ""
    raw = row.get("raw_result_summary")
    return _text(row.get("simulation_url") or row.get("progress_url") or (raw.get("progress_url") if isinstance(raw, Mapping) else ""))


def _upsert_detail(details: Sequence[Mapping[str, Any]], row: Mapping[str, Any]) -> list[dict[str, Any]]:
    queue_id = _text(row.get("queue_id"))
    payload = {
        "queue_id": queue_id,
        "classification": _text(row.get("classification")),
        "reason": _text(row.get("reason")),
        "evidence_status": _text(row.get("evidence_status")),
        "evidence_source_file": _text(row.get("evidence_source_file")),
    }
    output = [dict(item) for item in details if _text(item.get("queue_id")) != queue_id]
    output.append(payload)
    return sorted(output, key=lambda item: _text(item.get("queue_id")))


def _string_set(value: Any) -> set[str]:
    return {_text(item) for item in _list(value) if _text(item)}


def _list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _first(values: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    return values[0] if values else None


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _is_next_batch_queue_id(value: str) -> bool:
    return _text(value).startswith("template_lab_next_batch_")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
