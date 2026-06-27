"""P9 Template Lab next-batch selector sidecar.

This module packages P10-ready candidates into simulation queue/chunk files for
the existing batch-cycle runner. It does not call LLMs, APIs, WorldQuant,
simulation submit/poll, Submit Alpha, credentials, or databases, and it does
not modify GUI/Step4/Step5/Step6 or alpha_factory runtime code.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_DEDUPED_CANDIDATES = Path("generation_two/memory/template_lab_deduped_candidates.jsonl")
DEFAULT_FACTOR_FAMILY_INDEX = Path("generation_two/memory/template_lab_factor_family_index.json")
DEFAULT_DEDUP_STATE = Path("generation_two/memory/template_lab_dedup_state.json")
DEFAULT_GLOBAL_RESULTS = Path("generation_two/memory/template_lab_global_results.csv")
DEFAULT_DASHBOARD_JSON = Path("generation_two/memory/template_lab_mining_dashboard.json")
DEFAULT_TEMPLATE_LEADERBOARD = Path("generation_two/memory/template_lab_template_leaderboard.csv")
DEFAULT_FIELD_LEADERBOARD = Path("generation_two/memory/template_lab_field_leaderboard.csv")
DEFAULT_TRANSFORM_LEADERBOARD = Path("generation_two/memory/template_lab_transform_leaderboard.csv")
DEFAULT_LLM_RECOMMENDATIONS = Path("generation_two/memory/template_lab_llm_recommendations.json")
DEFAULT_LLM_CONTEXT = Path("generation_two/memory/template_lab_llm_context.json")
DEFAULT_BALANCED_QUEUE = Path("generation_two/memory/template_lab_balanced_queue.jsonl")
DEFAULT_SIMULATION_RESULTS_DIR = Path("generation_two/memory/template_lab_simulation_results")
DEFAULT_SIMULATION_STATE = Path("generation_two/memory/template_lab_simulation_state.jsonl")
DEFAULT_OUT_QUEUE = Path("generation_two/memory/template_lab_next_batch_queue.jsonl")
DEFAULT_OUT_CHUNKS_DIR = Path("generation_two/memory/template_lab_next_batch_chunks")
DEFAULT_OUT_STATE = Path("generation_two/memory/template_lab_next_batch_state.json")
DEFAULT_OUT_REPORT = Path("generation_two/reports/template_lab_next_batch_report.md")
DEFAULT_OUT_MANIFEST = Path("generation_two/memory/template_lab_next_batch_manifest.json")
DEFAULT_OUT_AUDIT = Path("generation_two/memory/template_lab_next_batch_audit.jsonl")
DEFAULT_REGISTRY = Path("generation_two/memory/template_lab_next_batch_registry.json")
DEFAULT_TRUSTED_RESULT_INDEX = Path("generation_two/memory/template_lab_trusted_result_index.json")
DEFAULT_COLLISION_QUARANTINE = Path("generation_two/memory/template_lab_collision_quarantine.json")

ELIGIBLE_STATUSES = {"keep", "weak_family_keep_cautious"}
UNSAFE_FLAGS = {"unsafe", "unsafe_removed", "do_not_submit_directly_to_submit_alpha", "submit_alpha"}
CONFIDENCE_SCORE = {"high": 1.0, "medium": 0.65, "low": 0.35}
WEAK_FLAGS = {
    "weak_template_history",
    "weak_field_history",
    "weak_transform_history",
    "repeated_low_sharpe_family",
    "weak_evidence",
    "low_fitness_or_low_sharpe",
    "low_evidence_family",
    "missing_metrics_family",
}


class NextBatchSelectorError(ValueError):
    """Raised when P9 cannot safely build the next batch."""


def build_template_lab_next_batch(
    *,
    deduped_candidates: str | Path = DEFAULT_DEDUPED_CANDIDATES,
    factor_family_index: str | Path = DEFAULT_FACTOR_FAMILY_INDEX,
    dedup_state: str | Path = DEFAULT_DEDUP_STATE,
    global_results: str | Path = DEFAULT_GLOBAL_RESULTS,
    dashboard_json: str | Path = DEFAULT_DASHBOARD_JSON,
    template_leaderboard: str | Path = DEFAULT_TEMPLATE_LEADERBOARD,
    field_leaderboard: str | Path = DEFAULT_FIELD_LEADERBOARD,
    transform_leaderboard: str | Path = DEFAULT_TRANSFORM_LEADERBOARD,
    llm_recommendations: str | Path = DEFAULT_LLM_RECOMMENDATIONS,
    llm_context: str | Path = DEFAULT_LLM_CONTEXT,
    balanced_queue: str | Path = DEFAULT_BALANCED_QUEUE,
    simulation_state: str | Path = DEFAULT_SIMULATION_STATE,
    simulation_results_dir: str | Path = DEFAULT_SIMULATION_RESULTS_DIR,
    next_batch_state: str | Path = DEFAULT_OUT_STATE,
    next_batch_chunks_dir: str | Path = DEFAULT_OUT_CHUNKS_DIR,
    target_size: int = 20,
    chunk_size: int = 5,
    exploration_share: float = 0.40,
    mutation_share: float = 0.40,
    control_share: float = 0.20,
    max_per_template: int = 3,
    max_per_field_family: int = 3,
    max_per_transform_signature: int = 4,
    max_weak_family_cautious_share: float = 0.50,
    allow_retry_failed_family: bool = False,
    batch_id: str | None = None,
    registry_path: str | Path = DEFAULT_REGISTRY,
    force_new_batch: bool = False,
    trusted_result_index: str | Path = DEFAULT_TRUSTED_RESULT_INDEX,
    collision_quarantine: str | Path = DEFAULT_COLLISION_QUARANTINE,
    generated_at: str | None = None,
) -> dict[str, Any]:
    from template_lab_next_batch_registry import (
        active_pending_from_reconciled,
        discover_used_batch_ids,
        load_registry,
        next_unused_batch_id,
        reconcile_next_batch_queue_statuses,
        reconcile_registry,
        recommended_poll_commands,
        update_registry_with_batch,
        versioned_chunks_dir,
        versioned_queue_path,
    )
    from template_lab_result_provenance import load_collision_quarantine, load_trusted_result_index

    generated_at = generated_at or _now()
    paths = {
        "deduped_candidates": str(deduped_candidates),
        "factor_family_index": str(factor_family_index),
        "dedup_state": str(dedup_state),
        "global_results": str(global_results),
        "dashboard_json": str(dashboard_json),
        "template_leaderboard": str(template_leaderboard),
        "field_leaderboard": str(field_leaderboard),
        "transform_leaderboard": str(transform_leaderboard),
        "llm_recommendations": str(llm_recommendations),
        "llm_context": str(llm_context),
        "balanced_queue": str(balanced_queue),
        "simulation_state": str(simulation_state),
        "simulation_results_dir": str(simulation_results_dir),
        "next_batch_state": str(next_batch_state),
        "next_batch_chunks_dir": str(next_batch_chunks_dir),
        "trusted_result_index": str(trusted_result_index),
        "collision_quarantine": str(collision_quarantine),
    }
    if Path(trusted_result_index) == DEFAULT_TRUSTED_RESULT_INDEX and Path(simulation_results_dir) != DEFAULT_SIMULATION_RESULTS_DIR:
        trusted_result_index = Path(simulation_results_dir).parent / DEFAULT_TRUSTED_RESULT_INDEX.name
    if Path(collision_quarantine) == DEFAULT_COLLISION_QUARANTINE and Path(simulation_results_dir) != DEFAULT_SIMULATION_RESULTS_DIR:
        collision_quarantine = Path(simulation_results_dir).parent / DEFAULT_COLLISION_QUARANTINE.name
    trusted_index = load_trusted_result_index(trusted_result_index)
    quarantine = load_collision_quarantine(collision_quarantine)
    candidates = _load_jsonl(Path(deduped_candidates))
    family_index = _load_json(Path(factor_family_index))
    dedup_state_data = _load_json(Path(dedup_state))
    global_rows = _load_csv(Path(global_results))
    dashboard = _load_json(Path(dashboard_json))
    template_rows = _load_csv(Path(template_leaderboard))
    field_rows = _load_csv(Path(field_leaderboard))
    transform_rows = _load_csv(Path(transform_leaderboard))
    recommendations = _load_json(Path(llm_recommendations))
    context = _load_json(Path(llm_context))
    balanced_rows = _load_jsonl(Path(balanced_queue))
    simulation_rows = _load_simulation_result_rows(Path(simulation_results_dir))
    reconciled_statuses = reconcile_next_batch_queue_statuses(
        simulation_state_path=simulation_state,
        simulation_results_dir=simulation_results_dir,
    )
    active_pending = active_pending_from_reconciled(reconciled_statuses)
    used_batch_ids = discover_used_batch_ids(
        registry_path=registry_path,
        state_path=next_batch_state,
        simulation_state_path=simulation_state,
        simulation_results_dir=simulation_results_dir,
        chunks_dir=next_batch_chunks_dir,
    )
    resolved_batch_id = next_unused_batch_id(used_batch_ids, requested=batch_id)
    versioned_queue = versioned_queue_path(resolved_batch_id)
    versioned_chunks = versioned_chunks_dir(resolved_batch_id)
    reconciled_registry = reconcile_registry(
        load_registry(registry_path),
        reconciled_statuses=reconciled_statuses,
        generated_at=generated_at,
    )
    if active_pending and not force_new_batch:
        state = _state(
            generated_at=generated_at,
            source_files=paths,
            input_candidates=len(candidates),
            eligible_candidates=0,
            excluded_candidates=0,
            selected_candidates=0,
            chunks_written=0,
            target_size=max(0, target_size),
            chunk_size=max(1, chunk_size),
            next_recommended_command="",
        )
        state.update(
            {
                "batch_id": resolved_batch_id,
                "queue_id_prefix": f"template_lab_next_batch_{resolved_batch_id[-4:]}",
                "active_pending_detected": True,
                "should_wait_for_pending": True,
                "recovered_completed_queue_ids": sorted(_list(reconciled_registry.get("recovered_completed_queue_ids"))),
                "false_pending_resolved_queue_ids": sorted(_list(reconciled_registry.get("false_pending_resolved_queue_ids"))),
                "active_pending_queue_ids": [_text(row.get("queue_id")) for row in active_pending],
                "active_pending_queue_ids_after_reconciliation": [_text(row.get("queue_id")) for row in active_pending],
                "active_pending_progress_urls": [_mask_url(row.get("simulation_url") or row.get("progress_url")) for row in active_pending],
                "recommended_poll_commands": recommended_poll_commands(active_pending),
                "versioned_queue_path": str(versioned_queue),
                "versioned_chunks_dir": str(versioned_chunks),
                "legacy_aliases_updated": False,
                "provenance_audit_loaded": bool(trusted_index.get("provenance_audit_loaded")),
                "quarantined_queue_ids": sorted(_list(quarantine.get("contaminated_queue_ids"))),
            }
        )
        registry = update_registry_with_batch(
            reconciled_registry,
            batch_id=resolved_batch_id,
            created_at=generated_at,
            queue_path=str(versioned_queue),
            chunks_dir=str(versioned_chunks),
            chunk_paths=[],
            selected_candidates=0,
            source_recommendation=_recommendation_source(recommendations, context),
            active_pending=active_pending,
            status="blocked_overwrite",
        )
        return {
            "queue_rows": [],
            "audit_rows": [],
            "chunk_paths": [],
            "manifest": {
                "generated_at": generated_at,
                "batch_id": resolved_batch_id,
                "queue_path": str(versioned_queue),
                "chunk_paths": [],
                "active_pending_queue_ids": state["active_pending_queue_ids"],
                "recommended_poll_commands": state["recommended_poll_commands"],
            },
            "state": state,
            "report": render_next_batch_report(state, [], [], [], dashboard),
            "registry": registry,
        }

    exclusion_index = _build_exclusion_index(
        global_rows,
        balanced_rows,
        simulation_rows,
        allow_retry_failed_family=allow_retry_failed_family,
        trusted_index=trusted_index,
    )
    family_recommendations = _family_recommendation_index(family_index)
    recommendation_source = _recommendation_source(recommendations, context)
    history = _history_indexes(template_rows, field_rows, transform_rows)

    annotated: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    for candidate in candidates:
        row = _annotate_candidate(
            candidate,
            exclusion_index=exclusion_index,
            family_recommendations=family_recommendations,
            recommendation_source=recommendation_source,
            history=history,
        )
        annotated.append(row)
        if row.get("_exclude_reason"):
            audit.append(_audit_row(row, row["_exclude_reason"]))

    eligible = [row for row in annotated if not row.get("_exclude_reason")]
    selected, selection_exclusions = _select_with_caps(
        eligible,
        target_size=max(0, target_size),
        max_per_template=max(1, max_per_template),
        max_per_field_family=max(1, max_per_field_family),
        max_per_transform_signature=max(1, max_per_transform_signature),
        max_weak_family_cautious_share=max(0.0, min(1.0, max_weak_family_cautious_share)),
    )
    audit.extend(_audit_row(row, row["_exclude_reason"]) for row in selection_exclusions)
    queue_rows = [_queue_row(row, idx, generated_at, batch_id=resolved_batch_id) for idx, row in enumerate(selected, start=1)]
    chunk_paths = _chunk_paths(versioned_chunks, len(queue_rows), max(1, chunk_size))
    next_command = _next_submit_command(chunk_paths[0]) if chunk_paths else ""
    poll_command = _next_poll_command(chunk_paths[0]) if chunk_paths else ""
    state = _state(
        generated_at=generated_at,
        source_files=paths,
        input_candidates=len(candidates),
        eligible_candidates=len(eligible),
        excluded_candidates=len(audit),
        selected_candidates=len(queue_rows),
        chunks_written=len(chunk_paths),
        target_size=max(0, target_size),
        chunk_size=max(1, chunk_size),
        next_recommended_command=next_command,
    )
    state.update(
        {
            "batch_id": resolved_batch_id,
            "queue_id_prefix": f"template_lab_next_batch_{resolved_batch_id[-4:]}",
            "active_pending_detected": bool(active_pending),
            "should_wait_for_pending": False,
            "recovered_completed_queue_ids": sorted(_list(reconciled_registry.get("recovered_completed_queue_ids"))),
            "false_pending_resolved_queue_ids": sorted(_list(reconciled_registry.get("false_pending_resolved_queue_ids"))),
            "active_pending_queue_ids": [_text(row.get("queue_id")) for row in active_pending],
            "active_pending_queue_ids_after_reconciliation": [_text(row.get("queue_id")) for row in active_pending],
            "active_pending_progress_urls": [_mask_url(row.get("simulation_url") or row.get("progress_url")) for row in active_pending],
            "recommended_poll_commands": recommended_poll_commands(active_pending),
            "versioned_queue_path": str(versioned_queue),
            "versioned_chunks_dir": str(versioned_chunks),
            "legacy_aliases_updated": False,
            "provenance_audit_loaded": bool(trusted_index.get("provenance_audit_loaded")),
            "quarantined_queue_ids": sorted(_list(quarantine.get("contaminated_queue_ids"))),
        }
    )
    registry = update_registry_with_batch(
        reconciled_registry,
        batch_id=resolved_batch_id,
        created_at=generated_at,
        queue_path=str(versioned_queue),
        chunks_dir=str(versioned_chunks),
        chunk_paths=[str(path) for path in chunk_paths],
        selected_candidates=len(queue_rows),
        source_recommendation=recommendation_source,
        active_pending=active_pending,
        status="created",
    )
    return {
        "queue_rows": queue_rows,
        "audit_rows": audit,
        "chunk_paths": [str(path) for path in chunk_paths],
        "manifest": {
            "generated_at": generated_at,
            "batch_id": resolved_batch_id,
            "queue_path": str(versioned_queue),
            "chunk_paths": [str(path) for path in chunk_paths],
            "submit_first_chunk_command": next_command,
            "poll_first_chunk_command": poll_command,
            "source_dedup_state": dedup_state_data,
        },
        "state": state,
        "report": render_next_batch_report(state, queue_rows, audit, chunk_paths, dashboard),
        "registry": registry,
        "selection_config": {
            "exploration_share": exploration_share,
            "mutation_share": mutation_share,
            "control_share": control_share,
            "max_per_template": max_per_template,
            "max_per_field_family": max_per_field_family,
            "max_per_transform_signature": max_per_transform_signature,
            "max_weak_family_cautious_share": max_weak_family_cautious_share,
        },
    }


def write_template_lab_next_batch_outputs(
    result: Mapping[str, Any],
    *,
    out_queue: str | Path = DEFAULT_OUT_QUEUE,
    out_chunks_dir: str | Path = DEFAULT_OUT_CHUNKS_DIR,
    out_state: str | Path = DEFAULT_OUT_STATE,
    out_report: str | Path = DEFAULT_OUT_REPORT,
    out_manifest: str | Path = DEFAULT_OUT_MANIFEST,
    out_audit: str | Path = DEFAULT_OUT_AUDIT,
    registry_path: str | Path = DEFAULT_REGISTRY,
    update_legacy_aliases: bool = True,
) -> dict[str, Any]:
    from template_lab_next_batch_registry import write_registry

    queue_path = Path(out_queue)
    chunks_dir = Path(out_chunks_dir)
    state_path = Path(out_state)
    report_path = Path(out_report)
    manifest_path = Path(out_manifest)
    audit_path = Path(out_audit)
    for path in (queue_path, chunks_dir, state_path, report_path, manifest_path, audit_path):
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)
    state = dict(result.get("state", {}))
    should_wait = bool(state.get("should_wait_for_pending"))
    batch_id = _text(state.get("batch_id")) or "next_batch_0001"
    versioned_queue_path = Path(_text(state.get("versioned_queue_path")) or out_queue)
    versioned_chunks_dir = Path(_text(state.get("versioned_chunks_dir")) or out_chunks_dir)
    if Path(out_queue) != DEFAULT_OUT_QUEUE:
        versioned_queue_path = Path(out_queue).with_name(f"template_lab_next_batch_queue_{batch_id}.jsonl")
    if Path(out_chunks_dir) != DEFAULT_OUT_CHUNKS_DIR:
        versioned_chunks_dir = Path(out_chunks_dir) / batch_id
    state["versioned_queue_path"] = str(versioned_queue_path)
    state["versioned_chunks_dir"] = str(versioned_chunks_dir)
    queue_rows = list(result.get("queue_rows", []))
    chunk_paths: list[Path] = []
    if not should_wait:
        versioned_queue_path.parent.mkdir(parents=True, exist_ok=True)
        versioned_chunks_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(versioned_queue_path, queue_rows)
        chunk_paths = _write_chunks(queue_rows, versioned_chunks_dir, int(state.get("chunk_size") or 5))
        if update_legacy_aliases:
            _write_jsonl(queue_path, queue_rows)
            legacy_chunk_paths = _write_chunks(queue_rows, chunks_dir, int(state.get("chunk_size") or 5))
            state["legacy_queue_path"] = str(queue_path)
            state["legacy_chunk_paths"] = [str(path) for path in legacy_chunk_paths]
            state["legacy_aliases_updated"] = True
        else:
            state["legacy_aliases_updated"] = False
    if not should_wait:
        state["legacy_aliases_updated"] = bool(update_legacy_aliases)
    state["chunks_written"] = len(chunk_paths)
    state["chunk_paths"] = [str(path) for path in chunk_paths]
    manifest = dict(result.get("manifest", {}))
    manifest["queue_path"] = str(versioned_queue_path)
    manifest["chunk_paths"] = [str(path) for path in chunk_paths]
    if chunk_paths:
        manifest["submit_first_chunk_command"] = _next_submit_command(chunk_paths[0])
        manifest["poll_first_chunk_command"] = _next_poll_command(chunk_paths[0])
        state["next_recommended_command"] = manifest["submit_first_chunk_command"]
    _write_jsonl(audit_path, result.get("audit_rows", []))
    state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(render_next_batch_report(state, queue_rows, result.get("audit_rows", []), chunk_paths, {}), encoding="utf-8")
    registry_outputs = {}
    if result.get("registry"):
        registry_outputs = write_registry(result["registry"], registry_path=registry_path)
    return {
        "queue": str(versioned_queue_path),
        "chunks_dir": str(versioned_chunks_dir),
        "legacy_queue": str(queue_path),
        "legacy_chunks_dir": str(chunks_dir),
        "chunk_paths": [str(path) for path in chunk_paths],
        "state": str(state_path),
        "report": str(report_path),
        "manifest": str(manifest_path),
        "audit": str(audit_path),
        "legacy_aliases_updated": bool(state.get("legacy_aliases_updated")),
        **registry_outputs,
    }


def render_next_batch_report(
    state: Mapping[str, Any],
    queue_rows: Sequence[Mapping[str, Any]],
    audit_rows: Sequence[Mapping[str, Any]],
    chunk_paths: Sequence[str | Path],
    dashboard: Mapping[str, Any],
) -> str:
    bucket_counts = Counter(_text(row.get("p9_bucket")) for row in queue_rows)
    risk_counts = Counter(flag for row in queue_rows for flag in _list(row.get("p9_risk_flags")))
    exclude_counts = Counter(_text(row.get("exclude_reason")) for row in audit_rows)
    dashboard_summary = _mapping(dashboard.get("executive_summary"))
    if state.get("should_wait_for_pending"):
        submit_command = "No submit command: active pending next-batch rows must be recovered or polled first."
        poll_command = ""
    elif not chunk_paths:
        submit_command = "No submit command: no selected candidates or next-batch chunks were written."
        poll_command = ""
    else:
        submit_command = _text(state.get("next_recommended_command")) or _next_submit_command(Path(str(chunk_paths[0])))
        poll_command = _next_poll_command(Path(str(chunk_paths[0])))
    lines = [
        "# Template Lab Next Batch Report",
        "",
        "## Executive Summary",
        "",
        f"- Generated: {state.get('generated_at', '')}",
        f"- Batch ID: {state.get('batch_id', '')}",
        f"- Queue ID prefix: {state.get('queue_id_prefix', '')}",
        f"- Active pending detected: {str(state.get('active_pending_detected', False)).lower()}",
        f"- Should wait for pending: {str(state.get('should_wait_for_pending', False)).lower()}",
        f"- Input candidates: {state.get('input_candidates', 0)}",
        f"- Eligible candidates: {state.get('eligible_candidates', 0)}",
        f"- Excluded candidates: {state.get('excluded_candidates', 0)}",
        f"- Selected candidates: {state.get('selected_candidates', 0)}",
        f"- Chunks written: {state.get('chunks_written', 0)}",
        f"- Target size: {state.get('target_size', 0)}",
        f"- Chunk size: {state.get('chunk_size', 0)}",
        f"- Dashboard best Sharpe: {_fmt(dashboard_summary.get('best_sharpe'))}",
        "",
        "## Input / Output Paths",
        "",
        f"- Versioned queue: {state.get('versioned_queue_path', DEFAULT_OUT_QUEUE)}",
        f"- Versioned chunks dir: {state.get('versioned_chunks_dir', DEFAULT_OUT_CHUNKS_DIR)}",
        f"- Legacy queue: {state.get('legacy_queue_path', DEFAULT_OUT_QUEUE)}",
        f"- Legacy aliases updated: {str(state.get('legacy_aliases_updated', False)).lower()}",
        f"- State: {DEFAULT_OUT_STATE}",
        f"- Audit: {DEFAULT_OUT_AUDIT}",
        "",
        "## Candidate Counts",
        "",
        f"- selected bucket distribution: {', '.join(f'{key}={value}' for key, value in sorted(bucket_counts.items())) or 'none'}",
        f"- excluded reasons: {', '.join(f'{key}={value}' for key, value in sorted(exclude_counts.items())) or 'none'}",
        "",
        "## Top Selected Candidates",
        "",
    ]
    lines.extend(_table(queue_rows, ["queue_id", "candidate_id", "p9_rank", "p9_score", "p9_bucket", "expression", "p9_selection_reason"], 30))
    lines.extend(["", "## Excluded Candidates And Reasons", ""])
    lines.extend(_table(audit_rows, ["candidate_id", "expression", "exclude_reason", "detail"], 50))
    lines.extend(["", "## Active Pending", ""])
    pending_ids = _list(state.get("active_pending_queue_ids"))
    if pending_ids:
        for queue_id, url in zip(pending_ids, _list(state.get("active_pending_progress_urls"))):
            lines.append(f"- {queue_id}: {url}")
    else:
        lines.append("None.")
    lines.extend(["", "## Reconciliation", ""])
    recovered_completed = _list(state.get("recovered_completed_queue_ids"))
    false_pending = _list(state.get("false_pending_resolved_queue_ids"))
    lines.append(
        "- Recovered completed queue ids: "
        + (", ".join(_text(item) for item in recovered_completed if _text(item)) or "none")
    )
    lines.append(
        "- False pending resolved queue ids: "
        + (", ".join(_text(item) for item in false_pending if _text(item)) or "none")
    )
    active_after = _list(state.get("active_pending_queue_ids_after_reconciliation"))
    lines.append(
        "- Active pending queue ids after reconciliation: "
        + (", ".join(_text(item) for item in active_after if _text(item)) or "none")
    )
    lines.append(f"- Provenance audit loaded: {str(state.get('provenance_audit_loaded', False)).lower()}")
    lines.append(
        "- Quarantined queue ids: "
        + (", ".join(_text(item) for item in _list(state.get("quarantined_queue_ids")) if _text(item)) or "none")
    )
    lines.extend(
        [
            "",
            "## Diversity Summary",
            "",
            f"- Field families: {', '.join(f'{k}={v}' for k, v in Counter(_text(row.get('field_family_signature')) for row in queue_rows).most_common()) or 'none'}",
            f"- Transform signatures: {', '.join(f'{k}={v}' for k, v in Counter(_text(row.get('transform_signature')) for row in queue_rows).most_common()) or 'none'}",
            f"- Templates: {', '.join(f'{k}={v}' for k, v in Counter(_text(row.get('template_id')) for row in queue_rows).most_common()) or 'none'}",
            "",
            "## Risk Flags Summary",
            "",
            f"- {', '.join(f'{key}={value}' for key, value in risk_counts.most_common(12)) or 'none'}",
            "",
            "## Chunk List",
            "",
        ]
    )
    if chunk_paths:
        lines.extend(f"- {path}" for path in chunk_paths)
    else:
        lines.append("No chunks written.")
    lines.extend(
        [
            "",
            "## Exact Next Commands",
            "",
            "Submit first next-batch chunk:",
            "",
            f"```bash\n{submit_command}\n```",
            "",
            "Then poll and bridge:",
            "",
            f"```bash\n{poll_command}\n```",
            "",
            "Recovery / active pending poll command:",
            "",
            f"```bash\n{(_list(state.get('recommended_poll_commands')) or [''])[0]}\n```",
            "",
            "## Safety Checklist",
            "",
            "- LLM called: false",
            "- API called: false",
            "- WorldQuant API called: false",
            "- Simulation submit/poll called: false",
            "- Submit Alpha called: false",
            "- DB modified: false",
            "- GUI/Step4/Step5/Step6 modified: false",
            "- alpha_factory runtime modified: false",
            "",
            "## Next Phase",
            "",
            "P6 run next-batch chunk, then P7/P8 feedback refresh",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def normalize_expression(expression: Any) -> str:
    text = _text(expression)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*([(),])\s*", r"\1", text)
    return text.strip().lower()


def _annotate_candidate(
    candidate: Mapping[str, Any],
    *,
    exclusion_index: Mapping[str, str],
    family_recommendations: Mapping[str, str],
    recommendation_source: str,
    history: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    row = dict(candidate)
    expression = _text(row.get("expression"))
    normalized = normalize_expression(expression)
    row["expression_normalized"] = _text(row.get("expression_normalized")) or normalized
    row["expression_hash"] = _text(row.get("expression_hash")) or _sha1(normalized)
    row["p9_risk_flags"] = _p9_risk_flags(row, family_recommendations, recommendation_source, history)
    row["p9_bucket"] = _bucket(row, recommendation_source)
    row["p9_score"] = _p9_score(row)
    row["p9_selection_reason"] = _selection_reason(row)
    row["_exclude_reason"] = _eligibility_exclusion(row, exclusion_index)
    return row


def _eligibility_exclusion(row: Mapping[str, Any], exclusion_index: Mapping[str, str]) -> str:
    if row.get("ready_for_p9") is not True:
        return "not_ready_for_p9"
    if row.get("safe_to_simulate") is not True:
        return "not_safe_to_simulate"
    if _text(row.get("dedup_status")) not in ELIGIBLE_STATUSES:
        return "ineligible_dedup_status"
    if not _text(row.get("expression")):
        return "missing_expression"
    if UNSAFE_FLAGS.intersection(set(_list(row.get("p9_risk_flags")))):
        return "unsafe_risk_flag"
    existing_reason = exclusion_index.get(normalize_expression(row.get("expression")))
    if existing_reason:
        return existing_reason
    return ""


def _p9_risk_flags(
    row: Mapping[str, Any],
    family_recommendations: Mapping[str, str],
    recommendation_source: str,
    history: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> list[str]:
    flags = set(_list(row.get("p10_risk_flags")) + _list(row.get("risk_flags")))
    family_recommendation = family_recommendations.get(_text(row.get("factor_family_id")), "")
    if family_recommendation in {"reduce", "avoid_for_now", "cautious_explore"}:
        flags.add(f"family_recommendation_{family_recommendation}")
    if recommendation_source == "rule_based_fallback":
        flags.add("rule_based_fallback_source")
    template_history = history.get("template", {}).get(_text(row.get("parent_template_id"))) or history.get("template", {}).get(_text(row.get("template_id")))
    if _is_low_sharpe_history(template_history):
        flags.add("historical_low_sharpe")
    for field in _list(row.get("fields") or row.get("field_list")):
        if _is_low_sharpe_history(history.get("field", {}).get(_text(field))):
            flags.add("historical_low_sharpe")
    return sorted(_text(flag) for flag in flags if _text(flag))


def _bucket(row: Mapping[str, Any], recommendation_source: str) -> str:
    flags = set(_list(row.get("p9_risk_flags")))
    score = _number(row.get("p10_score")) or 0.0
    if recommendation_source == "rule_based_fallback" or flags.intersection(WEAK_FLAGS):
        return "cautious_mutation"
    if score >= 70:
        return "exploit_promising"
    if "missing_metrics_family" in flags or "low_evidence_family" in flags:
        return "exploration"
    return "control"


def _p9_score(row: Mapping[str, Any]) -> float:
    score = _number(row.get("p10_score")) or 0.0
    priority = _number(row.get("priority")) or 10.0
    confidence = CONFIDENCE_SCORE.get(_text(row.get("confidence")), 0.35)
    flags = set(_list(row.get("p9_risk_flags")))
    score += max(0.0, 10.0 - priority) * 1.5
    score += confidence * 8.0
    if "missing_metrics_family" in flags or "low_evidence_family" in flags:
        score += 3.0
    if flags.intersection(WEAK_FLAGS):
        score -= 8.0
    if "rule_based_fallback_source" in flags:
        score -= 4.0
    if "historical_low_sharpe" in flags:
        score -= 5.0
    return round(max(0.0, min(100.0, score)), 6)


def _selection_reason(row: Mapping[str, Any]) -> str:
    reasons = ["p10_ready", f"bucket={row.get('p9_bucket')}"]
    if set(_list(row.get("p9_risk_flags"))).intersection(WEAK_FLAGS):
        reasons.append("cautious_due_to_weak_family_or_low_evidence")
    if "rule_based_fallback_source" in _list(row.get("p9_risk_flags")):
        reasons.append("rule_based_fallback_penalty_applied")
    return "; ".join(reasons)


def _select_with_caps(
    rows: Sequence[dict[str, Any]],
    *,
    target_size: int,
    max_per_template: int,
    max_per_field_family: int,
    max_per_transform_signature: int,
    max_weak_family_cautious_share: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    selected: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    counters = {"template": Counter(), "field_family": Counter(), "transform": Counter()}
    weak_limit = int(target_size * max_weak_family_cautious_share) if target_size else 0
    weak_count = 0
    for row in sorted(rows, key=lambda item: (-(_number(item.get("p9_score")) or 0.0), _number(item.get("priority")) or 999.0, _text(item.get("candidate_id")))):
        if target_size and len(selected) >= target_size:
            row["_exclude_reason"] = "target_size_limit"
            excluded.append(row)
            continue
        template_key = _text(row.get("template_id"))
        family_key = _text(row.get("field_family_signature"))
        transform_key = _text(row.get("transform_signature"))
        reason = ""
        if counters["template"][template_key] >= max_per_template:
            reason = "template_cap_exceeded"
        elif counters["field_family"][family_key] >= max_per_field_family:
            reason = "field_family_cap_exceeded"
        elif counters["transform"][transform_key] >= max_per_transform_signature:
            reason = "transform_cap_exceeded"
        elif _is_weak_cautious(row) and weak_limit and weak_count >= weak_limit:
            reason = "weak_family_cautious_share_exceeded"
        if reason:
            row["_exclude_reason"] = reason
            excluded.append(row)
            continue
        counters["template"][template_key] += 1
        counters["field_family"][family_key] += 1
        counters["transform"][transform_key] += 1
        if _is_weak_cautious(row):
            weak_count += 1
        selected.append(row)
    for rank, row in enumerate(selected, start=1):
        row["p9_rank"] = rank
    return selected, excluded


def _queue_row(row: Mapping[str, Any], rank: int, generated_at: str, *, batch_id: str = "next_batch_0001") -> dict[str, Any]:
    from template_lab_next_batch_registry import versioned_queue_id

    queue_id = versioned_queue_id(batch_id, rank)
    settings = {
        "region": "USA",
        "universe": "TOP3000",
        "delay": 1,
        "neutralization": "SECTOR",
        "decay": 4,
        "truncation": 0.08,
        "pasteurization": "On",
        "nan_handling": "Off",
        "unit_handling": "Verify",
        "instrument_type": "Equity",
        "language": "Fast Expression",
    }
    return {
        "queue_id": queue_id,
        "batch_id": batch_id,
        "candidate_id": row.get("candidate_id", ""),
        "template_id": row.get("template_id", ""),
        "parent_template_id": row.get("parent_template_id", ""),
        "expression": row.get("expression", ""),
        "expression_normalized": row.get("expression_normalized", ""),
        "expression_hash": row.get("expression_hash", ""),
        "factor_family_id": row.get("factor_family_id", ""),
        "field_list": _list(row.get("fields") or row.get("field_list")),
        "transform_list": _list(row.get("operators") or row.get("transform_list")),
        "window_list": _list(row.get("windows") or row.get("window_list")),
        "p10_score": row.get("p10_score", 0.0),
        "p9_score": row.get("p9_score", 0.0),
        "priority_score": row.get("p9_score", 0.0),
        "p9_rank": row.get("p9_rank", rank),
        "p9_bucket": row.get("p9_bucket", ""),
        "p9_selection_reason": row.get("p9_selection_reason", ""),
        "p9_risk_flags": _list(row.get("p9_risk_flags")),
        "field_family": row.get("field_family_signature", ""),
        "field_family_signature": row.get("field_family_signature", ""),
        "transform_signature": row.get("transform_signature", ""),
        "provenance": {**_mapping(row.get("provenance")), "selected_by": "P9_NEXT_BATCH_SELECTOR"},
        "source": "p9_next_batch",
        "selected_by": "p9_next_batch_selector",
        "safe_to_simulate": True,
        "preflight_status": "safe_to_simulate",
        "generated_by": "P9_NEXT_BATCH_SELECTOR",
        "created_at_utc": generated_at,
        "status": "pending_simulation",
        "simulation_mode": "simulate_only",
        "auto_simulate_allowed": True,
        "auto_submit_allowed": False,
        "submit_alpha_allowed": False,
        "submitted_alpha": False,
        "manual_review_required_before_submit": True,
        "queue_reason": "P9 next-batch sidecar queue; Submit Alpha disabled",
        "language": "Fast Expression",
        "region": settings["region"],
        "universe": settings["universe"],
        "delay": settings["delay"],
        "neutralization": settings["neutralization"],
        "decay": settings["decay"],
        "truncation": settings["truncation"],
        "pasteurization": settings["pasteurization"],
        "nan_handling": settings["nan_handling"],
        "unit_handling": settings["unit_handling"],
        "settings": settings,
        "warnings": _list(row.get("p9_risk_flags")),
    }


def _build_exclusion_index(
    global_rows: Sequence[Mapping[str, Any]],
    balanced_rows: Sequence[Mapping[str, Any]],
    simulation_rows: Sequence[Mapping[str, Any]],
    *,
    allow_retry_failed_family: bool,
    trusted_index: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    from template_lab_result_provenance import expression_hash

    trusted_index = trusted_index or {}
    provenance_loaded = bool(trusted_index.get("provenance_audit_loaded"))
    trusted_duplicate_hashes = set(_list(trusted_index.get("trusted_for_duplicate_exclusion")))
    untrusted_hashes = set(_list(trusted_index.get("untrusted_expression_hashes")))
    excluded: dict[str, str] = {}
    for row in global_rows:
        expression = normalize_expression(row.get("expression"))
        if not expression:
            continue
        expr_hash = _text(row.get("expression_hash")) or expression_hash(expression)
        if provenance_loaded and expr_hash in untrusted_hashes:
            continue
        status = _text(row.get("simulation_status") or row.get("bridge_status") or row.get("quality_decision")).lower()
        if ("success" in status or _text(row.get("alpha_id"))) and (not provenance_loaded or expr_hash in trusted_duplicate_hashes):
            excluded.setdefault(expression, "already_simulated_success")
        elif "pending" in status or _text(row.get("progress_url") or row.get("simulation_url")):
            excluded.setdefault(expression, "already_pending_progress")
        elif "poll_later_failed" in status and not allow_retry_failed_family:
            excluded.setdefault(expression, "poll_later_failed_blocked")
    for row in balanced_rows:
        expression = normalize_expression(row.get("expression"))
        if expression:
            excluded.setdefault(expression, "duplicate_existing_balanced_queue")
    for row in simulation_rows:
        expression = normalize_expression(row.get("expression"))
        if not expression:
            continue
        expr_hash = _text(row.get("expression_hash")) or expression_hash(expression)
        if provenance_loaded and expr_hash in untrusted_hashes:
            continue
        status = _text(row.get("simulation_status") or row.get("status")).lower()
        if ("success" in status or _text(row.get("alpha_id"))) and (not provenance_loaded or expr_hash in trusted_duplicate_hashes):
            excluded.setdefault(expression, "already_simulated_success")
        elif "pending" in status or _text(row.get("progress_url") or row.get("simulation_url")):
            excluded.setdefault(expression, "already_pending_progress")
        elif "poll_later_failed" in status and not allow_retry_failed_family:
            excluded.setdefault(expression, "poll_later_failed_blocked")
    return excluded


def _family_recommendation_index(family_index: Mapping[str, Any]) -> dict[str, str]:
    return {
        _text(row.get("family_id")): _text(row.get("recommendation"))
        for row in _list(family_index.get("families"))
        if _text(_mapping(row).get("family_id"))
    }


def _history_indexes(
    template_rows: Sequence[Mapping[str, Any]],
    field_rows: Sequence[Mapping[str, Any]],
    transform_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Mapping[str, Any]]]:
    return {
        "template": {_text(row.get("template_id")): row for row in template_rows if _text(row.get("template_id"))},
        "field": {_text(row.get("name") or row.get("field")): row for row in field_rows if _text(row.get("name") or row.get("field"))},
        "transform": {_text(row.get("name")): row for row in transform_rows if _text(row.get("name"))},
    }


def _is_low_sharpe_history(row: Mapping[str, Any] | None) -> bool:
    if not row:
        return False
    mean_sharpe = _number(row.get("mean_sharpe"))
    recommendation = _text(row.get("recommendation"))
    return recommendation in {"cool_down", "retire_candidate", "reduce", "avoid_for_now"} or bool(mean_sharpe is not None and mean_sharpe < 0)


def _is_weak_cautious(row: Mapping[str, Any]) -> bool:
    return _text(row.get("dedup_status")) == "weak_family_keep_cautious" or bool(set(_list(row.get("p9_risk_flags"))).intersection(WEAK_FLAGS))


def _audit_row(row: Mapping[str, Any], reason: str) -> dict[str, Any]:
    return {
        "candidate_id": row.get("candidate_id", ""),
        "expression": row.get("expression", ""),
        "exclude_reason": reason,
        "detail": row.get("p9_selection_reason", ""),
        "p9_risk_flags": _list(row.get("p9_risk_flags")),
    }


def _state(
    *,
    generated_at: str,
    source_files: Mapping[str, str],
    input_candidates: int,
    eligible_candidates: int,
    excluded_candidates: int,
    selected_candidates: int,
    chunks_written: int,
    target_size: int,
    chunk_size: int,
    next_recommended_command: str,
) -> dict[str, Any]:
    return {
        "generated_at": generated_at,
        "input_candidates": input_candidates,
        "eligible_candidates": eligible_candidates,
        "excluded_candidates": excluded_candidates,
        "selected_candidates": selected_candidates,
        "chunks_written": chunks_written,
        "target_size": target_size,
        "chunk_size": chunk_size,
        "source_files": dict(source_files),
        "next_phase": "P6_AUTO_LOOP_ON_NEXT_BATCH",
        "next_recommended_command": next_recommended_command,
        "assurance": {
            "llm_called": False,
            "api_called": False,
            "worldquant_api_called": False,
            "simulation_submit_poll_called": False,
            "submit_alpha_called": False,
            "db_modified": False,
            "gui_step4_step5_step6_modified": False,
            "alpha_factory_runtime_modified": False,
        },
    }


def _chunk_paths(chunks_dir: Path, row_count: int, chunk_size: int) -> list[Path]:
    count = (row_count + chunk_size - 1) // chunk_size if row_count else 0
    return [chunks_dir / f"template_lab_next_batch_chunk_{idx:04d}.jsonl" for idx in range(1, count + 1)]


def _write_chunks(rows: Sequence[Mapping[str, Any]], chunks_dir: Path, chunk_size: int) -> list[Path]:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    paths = _chunk_paths(chunks_dir, len(rows), max(1, chunk_size))
    for index, path in enumerate(paths):
        start = index * chunk_size
        _write_jsonl(path, rows[start : start + chunk_size])
    return paths


def _next_submit_command(chunk_path: str | Path) -> str:
    chunk = _chunk_id_from_path(chunk_path)
    return (
        "python -u generation_two\\tools\\run_template_lab_batch_cycle.py "
        f"--queue {chunk_path} --chunk-id {chunk} --execute-submit --max-submit 2 "
        "--submit-timeout-seconds 60 --verbose"
    )


def _next_poll_command(chunk_path: str | Path) -> str:
    chunk = _chunk_id_from_path(chunk_path)
    return (
        "python -u generation_two\\tools\\run_template_lab_batch_cycle.py "
        f"--queue {chunk_path} --chunk-id {chunk} --execute-poll --run-bridge --max-poll 5 --verbose"
    )


def _chunk_id_from_path(chunk_path: str | Path) -> str:
    text = str(chunk_path)
    batch = re.search(r"next_batch_(\d{4})", text)
    chunk = re.search(r"chunk_(\d{4})", text)
    if batch and chunk:
        return f"next_batch_{batch.group(1)}_{chunk.group(1)}"
    if chunk:
        return f"next_batch_{chunk.group(1)}"
    return "next_batch_0001"


def _mask_url(url: Any) -> str:
    text = _text(url)
    if not text:
        return ""
    return text[:42] + "..." if len(text) > 45 else text


def _load_simulation_result_rows(directory: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not directory.exists():
        return rows
    for path_text in glob.glob(str(directory / "*.jsonl")):
        rows.extend(_load_jsonl(Path(path_text)))
    return rows


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise NextBatchSelectorError(f"Invalid JSON file: {path}: {exc}") from exc
    return value if isinstance(value, dict) else {}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _load_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _recommendation_source(recommendations: Mapping[str, Any], context: Mapping[str, Any]) -> str:
    metadata = _mapping(recommendations.get("metadata"))
    source = _text(metadata.get("source") or metadata.get("llm_provider"))
    if source:
        return source
    return _text(_mapping(context.get("metadata")).get("source")) or "unknown"


def _table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], limit: int) -> list[str]:
    if not rows:
        return ["No rows."]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows[:limit]:
        lines.append("| " + " | ".join(_cell(row.get(column)) for column in columns) + " |")
    if len(rows) > limit:
        lines.append(f"Showing {limit} of {len(rows)} rows.")
    return lines


def _cell(value: Any) -> str:
    if isinstance(value, list):
        text = ", ".join(str(item) for item in value)
    elif isinstance(value, dict):
        text = json.dumps(value, sort_keys=True)
    else:
        text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")[:180]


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


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = _text(value)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _sha1(value: Any) -> str:
    return hashlib.sha1(_text(value).encode("utf-8")).hexdigest()


def _fmt(value: Any) -> str:
    number = _number(value)
    return "" if number is None else f"{number:.4f}"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
