"""P12 unified Template Lab research state report builder.

This module is local-only. It reads sidecar JSON/JSONL/CSV artifacts and writes
research summaries. It does not call WorldQuant, submit or poll simulations,
call Submit Alpha, access credentials, write databases, or call an LLM.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = "p12_v1"

DEFAULT_PATHS: dict[str, Path] = {
    "runtime_mode": Path("generation_two/config/template_lab_runtime_mode.json"),
    "readiness_state": Path("generation_two/memory/template_lab_system_readiness_state.json"),
    "dry_run_state": Path("generation_two/memory/template_lab_full_system_dry_run_state.json"),
    "pending_reconciliation": Path("generation_two/memory/template_lab_pending_reconciliation_state.json"),
    "pending_decisions": Path("generation_two/memory/template_lab_pending_decisions_applied.json"),
    "next_batch_registry": Path("generation_two/memory/template_lab_next_batch_registry.json"),
    "provenance_audit": Path("generation_two/memory/template_lab_result_provenance_audit.jsonl"),
    "collision_quarantine": Path("generation_two/memory/template_lab_collision_quarantine.json"),
    "trusted_index": Path("generation_two/memory/template_lab_trusted_result_index.json"),
    "dashboard_json": Path("generation_two/memory/template_lab_mining_dashboard.json"),
    "global_results": Path("generation_two/memory/template_lab_global_results.csv"),
    "template_leaderboard": Path("generation_two/memory/template_lab_template_leaderboard.csv"),
    "field_leaderboard": Path("generation_two/memory/template_lab_field_leaderboard.csv"),
    "transform_leaderboard": Path("generation_two/memory/template_lab_transform_leaderboard.csv"),
    "llm_context": Path("generation_two/memory/template_lab_llm_context.json"),
    "llm_recommendations": Path("generation_two/memory/template_lab_llm_recommendations.json"),
    "evolution_state": Path("generation_two/memory/template_lab_evolution_state.json"),
    "dedup_state": Path("generation_two/memory/template_lab_dedup_state.json"),
    "next_batch_state": Path("generation_two/memory/template_lab_next_batch_state.json"),
    "factor_family_index": Path("generation_two/memory/template_lab_factor_family_index.json"),
    "field_family_summary": Path("generation_two/memory/template_lab_field_family_summary.json"),
    "field_family_index": Path("generation_two/memory/template_lab_field_family_index.json"),
    "similarity_audit": Path("generation_two/memory/template_lab_similarity_audit.jsonl"),
    "pending_decision_audit": Path("generation_two/memory/template_lab_pending_decision_audit.jsonl"),
}

DEFAULT_OUT_JSON = Path("generation_two/memory/template_lab_research_state.json")
DEFAULT_OUT_SUMMARY_JSON = Path("generation_two/memory/template_lab_research_state_summary.json")
DEFAULT_OUT_MD = Path("generation_two/reports/template_lab_research_state_report.md")
DEFAULT_OUT_TODO = Path("generation_two/reports/template_lab_research_state_todo.md")

REQUIRED_RISK_IDS = (
    "queue_id_collision_risk",
    "provenance_contamination_risk",
    "stale_pending_risk",
    "fallback_generation_quality_risk",
    "field_family_concentration_risk",
    "low_sharpe_dominance_risk",
    "unsafe_live_execution_risk",
    "missing_metrics_risk",
)


def build_template_lab_research_state(
    *,
    paths: Mapping[str, str | Path] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    resolved_paths = _resolve_paths(paths)
    generated = generated_at or _utc_now()
    inputs = _load_inputs(resolved_paths)

    runtime_safety = _runtime_safety(inputs)
    system_readiness = _system_readiness(inputs)
    pending_state = _pending_state(inputs)
    provenance_state = _provenance_state(inputs)
    simulation_evidence_summary = _simulation_evidence_summary(inputs)
    quality_gate_summary = _quality_gate_summary(inputs)
    template_feedback_summary = _template_feedback_summary(inputs)
    llm_context_summary = _llm_context_summary(inputs)
    llm_recommendation_summary = _llm_recommendation_summary(inputs)
    evolution_summary = _evolution_summary(inputs)
    dedup_summary = _dedup_summary(inputs)
    next_batch_summary = _next_batch_summary(inputs)
    factor_family_summary = _factor_family_summary(inputs)
    risk_register = _risk_register(
        runtime_safety=runtime_safety,
        pending_state=pending_state,
        provenance_state=provenance_state,
        simulation_evidence_summary=simulation_evidence_summary,
        llm_recommendation_summary=llm_recommendation_summary,
        factor_family_summary=factor_family_summary,
    )
    open_issues = _open_issues()
    recommended_phase = "P13 Unified Field Family Classifier"
    safety_confirmations = {
        "local_only": True,
        "worldquant_api_called": False,
        "llm_called": False,
        "simulation_submit_called": False,
        "simulation_poll_called": False,
        "submit_alpha_called": False,
        "database_modified": False,
        "gui_modified": False,
        "step4_modified": False,
        "step5_modified": False,
        "step6_modified": False,
        "alpha_factory_runtime_modified": False,
    }
    local_development_status = {
        "ready": bool(system_readiness.get("ready_for_local_system_development")),
        "blocking_reasons": _list(system_readiness.get("blocking_reasons")),
        "safe_next_command": "python generation_two\\tools\\build_template_lab_research_state_report.py --verbose",
    }
    future_live_simulation_status = {
        "ready": bool(system_readiness.get("ready_for_future_live_simulation")),
        "blocking_reasons": _list(system_readiness.get("future_live_blocking_reasons")),
        "safe_mode_note": "Do not unlock live simulation until the explicit future checklist is complete.",
    }
    state = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated,
        "input_status": inputs["status"],
        "missing_inputs": inputs["missing_inputs"],
        "runtime_safety": runtime_safety,
        "system_readiness": system_readiness,
        "pending_state": pending_state,
        "provenance_state": provenance_state,
        "simulation_evidence_summary": simulation_evidence_summary,
        "quality_gate_summary": quality_gate_summary,
        "template_feedback_summary": template_feedback_summary,
        "llm_context_summary": llm_context_summary,
        "llm_recommendation_summary": llm_recommendation_summary,
        "evolution_summary": evolution_summary,
        "dedup_summary": dedup_summary,
        "next_batch_summary": next_batch_summary,
        "factor_family_summary": factor_family_summary,
        "risk_register": risk_register,
        "open_issues": open_issues,
        "local_development_status": local_development_status,
        "future_live_simulation_status": future_live_simulation_status,
        "recommended_next_development_phase": recommended_phase,
        "safety_confirmations": safety_confirmations,
    }
    return state


def write_template_lab_research_state_outputs(
    state: Mapping[str, Any],
    *,
    out_json: str | Path = DEFAULT_OUT_JSON,
    out_summary_json: str | Path = DEFAULT_OUT_SUMMARY_JSON,
    out_md: str | Path = DEFAULT_OUT_MD,
    out_todo: str | Path = DEFAULT_OUT_TODO,
) -> dict[str, str]:
    summary = build_research_state_summary(state)
    _write_json(out_json, state)
    _write_json(out_summary_json, summary)
    _write_text(out_md, render_research_state_markdown(state))
    _write_text(out_todo, render_research_state_todo(state))
    return {
        "json": str(Path(out_json)),
        "summary_json": str(Path(out_summary_json)),
        "markdown": str(Path(out_md)),
        "todo": str(Path(out_todo)),
    }


def build_research_state_summary(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": state.get("generated_at"),
        "runtime_mode": _mapping(state.get("runtime_safety")).get("runtime_mode"),
        "ready_for_local_system_development": _mapping(state.get("system_readiness")).get("ready_for_local_system_development"),
        "ready_for_future_live_simulation": _mapping(state.get("system_readiness")).get("ready_for_future_live_simulation"),
        "unresolved_pending_rows": _mapping(state.get("pending_state")).get("unresolved_pending_rows", []),
        "deferred_pending_rows": _mapping(state.get("pending_state")).get("deferred_pending_rows", []),
        "abandoned_pending_rows": _mapping(state.get("pending_state")).get("abandoned_pending_rows", []),
        "risk_count": len(_list(state.get("risk_register"))),
        "recommended_next_development_phase": state.get("recommended_next_development_phase"),
        "missing_inputs": _list(state.get("missing_inputs")),
        "safety_confirmations": _mapping(state.get("safety_confirmations")),
    }


def render_research_state_markdown(state: Mapping[str, Any]) -> str:
    runtime = _mapping(state.get("runtime_safety"))
    readiness = _mapping(state.get("system_readiness"))
    pending = _mapping(state.get("pending_state"))
    provenance = _mapping(state.get("provenance_state"))
    evidence = _mapping(state.get("simulation_evidence_summary"))
    llm = _mapping(state.get("llm_recommendation_summary"))
    evolution = _mapping(state.get("evolution_summary"))
    dedup = _mapping(state.get("dedup_summary"))
    next_batch = _mapping(state.get("next_batch_summary"))
    factor = _mapping(state.get("factor_family_summary"))
    safety = _mapping(state.get("safety_confirmations"))
    lines = [
        "# Template Lab Unified Research State Report",
        "",
        "## Executive Summary",
        "",
        f"- Runtime mode: {runtime.get('runtime_mode')}",
        f"- Ready for local system development: {readiness.get('ready_for_local_system_development')}",
        f"- Ready for future live simulation: {readiness.get('ready_for_future_live_simulation')}",
        f"- Recommended next phase: {state.get('recommended_next_development_phase')}",
        f"- Missing optional inputs: {', '.join(_list(state.get('missing_inputs'))) or 'none'}",
        "",
        "## Current Safety Mode",
        "",
        f"- Submit allowed: {runtime.get('submit_allowed')}",
        f"- Poll allowed: {runtime.get('poll_allowed')}",
        f"- WorldQuant API allowed: {runtime.get('worldquant_api_allowed')}",
        f"- Submit Alpha allowed: {runtime.get('submit_alpha_allowed')}",
        f"- Live unlock required: {runtime.get('live_unlock_required')}",
        f"- Explanation: {runtime.get('current_safe_mode_explanation')}",
        "",
        "## System Readiness",
        "",
        f"- Local development ready: {readiness.get('ready_for_local_system_development')}",
        f"- Future live ready: {readiness.get('ready_for_future_live_simulation')}",
        f"- Blocking rows: {', '.join(_list(readiness.get('blocking_rows'))) or 'none'}",
        "",
        "## Pending State",
        "",
        f"- Unresolved pending rows: {', '.join(_list(pending.get('unresolved_pending_rows'))) or 'none'}",
        f"- Deferred rows: {', '.join(_list(pending.get('deferred_pending_rows'))) or 'none'}",
        f"- Abandoned rows: {', '.join(_list(pending.get('abandoned_pending_rows'))) or 'none'}",
        f"- Manual review later rows: {', '.join(_list(pending.get('manual_review_later_rows'))) or 'none'}",
        f"- Still blocking rows: {', '.join(_list(pending.get('still_blocking_rows'))) or 'none'}",
        "",
        "## Provenance / Quarantine",
        "",
        f"- Audit rows scanned: {provenance.get('audit_rows_scanned')}",
        f"- Trusted rows: {provenance.get('trusted_rows')}",
        f"- Quarantined rows: {provenance.get('quarantined_rows')}",
        f"- Contaminated queue IDs: {', '.join(_list(provenance.get('contaminated_queue_ids'))) or 'none'}",
        f"- Trusted recovered queue IDs: {', '.join(_list(provenance.get('trusted_recovered_queue_ids'))) or 'none'}",
        "",
        "## Simulation Evidence",
        "",
        f"- Total candidates observed: {evidence.get('total_candidates_observed')}",
        f"- Trusted simulation successes: {evidence.get('trusted_simulation_successes')}",
        f"- Quality rejects: {evidence.get('quality_rejects')}",
        f"- Submit review count: {evidence.get('submit_review_count')}",
        f"- Unknown review count: {evidence.get('unknown_review_count')}",
        f"- Best Sharpe: {evidence.get('best_sharpe')}",
        f"- Best Fitness: {evidence.get('best_fitness')}",
        f"- Evidence limitations: {evidence.get('current_evidence_limitations')}",
        "",
        "## LLM Recommendation State",
        "",
        f"- Recommendation source: {llm.get('current_recommendation_source')}",
        f"- Template actions: {llm.get('template_actions')}",
        f"- Field actions: {llm.get('field_actions')}",
        f"- Transform actions: {llm.get('transform_actions')}",
        f"- Candidate template ideas: {llm.get('candidate_template_ideas')}",
        "",
        "## Candidate Evolution / Dedup / Next Batch",
        "",
        f"- Evolution candidates generated: {evolution.get('evolution_candidates_generated')}",
        f"- Dedup input candidates: {dedup.get('dedup_input_candidates')}",
        f"- Dedup kept candidates: {dedup.get('dedup_kept_candidates')}",
        f"- Next batch selected candidates: {next_batch.get('selected_candidates')}",
        f"- Next batch exists: {next_batch.get('next_batch_exists')}",
        f"- Safe only in future live mode: {next_batch.get('safe_only_in_future_live_mode')}",
        "",
        "## Field Family State",
        "",
        f"- Families detected: {factor.get('families_detected', factor.get('family_count'))}",
        f"- Top used families: {', '.join(_list(factor.get('top_used_families'))) or factor.get('top_family') or 'none'}",
        f"- Overconcentrated families: {', '.join(_list(factor.get('overconcentrated_families'))) or 'none'}",
        f"- Positive evidence families: {', '.join(_list(factor.get('families_with_positive_evidence'))) or 'none'}",
        f"- Negative evidence families: {', '.join(_list(factor.get('families_with_negative_evidence'))) or 'none'}",
        f"- Unknown family count: {factor.get('unknown_family_count', 0)}",
        "",
        "## Risk Register",
        "",
        "| risk_id | severity | status | evidence | next mitigation |",
        "|---|---|---|---|---|",
    ]
    for risk in _list(state.get("risk_register")):
        row = _mapping(risk)
        lines.append(
            f"| {row.get('risk_id')} | {row.get('severity')} | {row.get('status')} | "
            f"{row.get('evidence')} | {row.get('next_mitigation_step')} |"
        )
    lines.extend(["", "## Open Issues", ""])
    for issue in _list(state.get("open_issues")):
        item = _mapping(issue)
        lines.append(f"- {item.get('issue_id')}: {item.get('title')} ({item.get('priority')})")
    lines.extend(
        [
            "",
            "## Recommended Next Development Phase",
            "",
            f"- {state.get('recommended_next_development_phase')}",
            "",
            "## Safety Checklist",
            "",
        ]
    )
    for key in (
        "worldquant_api_called",
        "llm_called",
        "simulation_submit_called",
        "simulation_poll_called",
        "submit_alpha_called",
        "database_modified",
        "gui_modified",
        "step4_modified",
        "step5_modified",
        "step6_modified",
    ):
        lines.append(f"- {key}: {safety.get(key)}")
    return "\n".join(lines) + "\n"


def render_research_state_todo(state: Mapping[str, Any]) -> str:
    modules = [
        (
            "P13 Unified Field Family Classifier",
            "Centralize field-family inference across diagnosis, quality, policy, and reports.",
            "Current field lists, dashboard rows, factor family index, provenance audit.",
            "generation_two/core/field_family_classifier.py and classifier audit report.",
            "Prevents inconsistent family labels and improves controlled generation policy.",
            "Local-only; do not alter generation behavior until later feature-flagged integration.",
        ),
        (
            "P14 Memory-Aware Generation Policy",
            "Convert research evidence into a non-runtime generation policy.",
            "P12 research state, dashboard, LLM recommendations, dedup state, pending decisions.",
            "generation_two/memory/generation_policy.json",
            "Guides future controlled generation without random expansion.",
            "Planning-only; no Step4/Step5/Step6 runtime changes.",
        ),
        (
            "P15 Local-only Orchestrator Dashboard",
            "Expose dry-run, readiness, pending decisions, and research state in one local dashboard.",
            "P11/P11B/P11C/P12 state files and reports.",
            "Local report/dashboard artifacts under generation_two/reports and memory.",
            "Improves operator visibility while live simulation remains locked.",
            "No GUI changes unless explicitly requested; no API/LLM calls.",
        ),
        (
            "P16 Live Simulation Unlock Checklist",
            "Define explicit preconditions for any future live simulation unlock.",
            "Runtime safety, readiness, pending decisions, provenance, DB backup status.",
            "Checklist report and manual signoff artifact.",
            "Prevents accidental live submits/polls during system construction.",
            "Must not enable live mode or credentials access by itself.",
        ),
        (
            "P17 Experiment Comparison Report",
            "Compare manual LLM, fallback, evolved, deduped, and selected candidates.",
            "LLM recommendations, evolved candidates, dedup state, next batch audit, dashboard.",
            "Comparison JSON/Markdown report.",
            "Identifies which local planning source is producing useful candidates.",
            "No live simulation; use only existing local evidence.",
        ),
        (
            "P18 Cleanup / Archive Policy",
            "Define how old quarantined, stale, and superseded sidecar rows are archived.",
            "Provenance audit, quarantine, registry, pending decisions, simulation result manifests.",
            "Archive policy report and optional sidecar archive manifest.",
            "Reduces confusion from reused queue IDs and stale local pending rows.",
            "Do not delete raw files; archive by manifest first.",
        ),
    ]
    lines = ["# Template Lab Research State TODO", ""]
    for title, purpose, inputs, outputs, why, safety in modules:
        lines.extend(
            [
                f"## {title}",
                "",
                f"- Purpose: {purpose}",
                f"- Inputs: {inputs}",
                f"- Outputs: {outputs}",
                f"- Why it matters: {why}",
                f"- Safety constraints: {safety}",
                "",
            ]
        )
    return "\n".join(lines)


def _runtime_safety(inputs: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _mapping(inputs["json"].get("runtime_mode"))
    readiness = _mapping(inputs["json"].get("readiness_state"))
    safety = _mapping(readiness.get("runtime_safety"))
    mode = _text(safety.get("mode") or runtime.get("mode") or "development_no_simulation")
    return {
        "runtime_mode": mode,
        "submit_allowed": bool(safety.get("submit_allowed", runtime.get("allow_simulation_submit", False))),
        "poll_allowed": bool(safety.get("poll_allowed", runtime.get("allow_simulation_poll", False))),
        "worldquant_api_allowed": bool(safety.get("worldquant_api_allowed", runtime.get("allow_worldquant_api", False))),
        "submit_alpha_allowed": bool(safety.get("submit_alpha_allowed", runtime.get("allow_submit_alpha", False))),
        "ready_for_local_system_development": bool(readiness.get("ready_for_local_system_development")),
        "ready_for_future_live_simulation": bool(readiness.get("ready_for_future_live_simulation")),
        "live_unlock_required": bool(runtime.get("requires_explicit_live_unlock", True)),
        "live_unlock_conditions": [
            "runtime mode must be live_simulation_unlocked",
            "--allow-live-simulation must be passed",
            "WQ_ALLOW_LIVE_SIMULATION=YES_I_UNDERSTAND must be set",
            "P16 live unlock checklist must pass",
        ],
        "current_safe_mode_explanation": (
            "development_no_simulation blocks API, submit, poll, and Submit Alpha while local system modules are built."
            if mode == "development_no_simulation"
            else "runtime remains constrained by P11 safety settings."
        ),
    }


def _system_readiness(inputs: Mapping[str, Any]) -> dict[str, Any]:
    readiness = dict(_mapping(inputs["json"].get("readiness_state")))
    readiness.setdefault("ready_for_local_system_development", False)
    readiness.setdefault("ready_for_future_live_simulation", False)
    readiness.setdefault("blocking_rows", [])
    return readiness


def _pending_state(inputs: Mapping[str, Any]) -> dict[str, Any]:
    reconciliation = _mapping(inputs["json"].get("pending_reconciliation"))
    decisions = _mapping(inputs["json"].get("pending_decisions"))
    readiness = _mapping(inputs["json"].get("readiness_state"))
    unresolved = _list(reconciliation.get("unresolved_queue_ids")) or _list(reconciliation.get("active_pending_after_reconciliation"))
    return {
        "unresolved_pending_rows": unresolved,
        "deferred_pending_rows": _list(decisions.get("deferred_pending_rows")) or _list(readiness.get("deferred_pending_rows")),
        "abandoned_pending_rows": _list(decisions.get("abandoned_pending_rows")) or _list(readiness.get("abandoned_pending_rows")),
        "manual_review_later_rows": _list(decisions.get("manual_review_later_rows")) or _list(readiness.get("manual_review_later_rows")),
        "still_blocking_rows": _list(decisions.get("still_blocking_queue_ids")) or _list(readiness.get("blocking_rows")),
        "decisions_applied": int(decisions.get("decisions_applied") or len(_list(decisions.get("decisions")))),
        "local_development_blocked": bool(_list(decisions.get("still_blocking_queue_ids")) or _list(readiness.get("blocking_rows"))),
        "future_live_simulation_blocked": bool(unresolved) or not bool(readiness.get("ready_for_future_live_simulation")),
    }


def _provenance_state(inputs: Mapping[str, Any]) -> dict[str, Any]:
    rows = _list(inputs["jsonl"].get("provenance_audit"))
    quarantine = _mapping(inputs["json"].get("collision_quarantine"))
    trusted = _mapping(inputs["json"].get("trusted_index"))
    trusted_rows = [row for row in rows if _mapping(row).get("trusted_for_dashboard") is True]
    quarantined_rows = [row for row in rows if _mapping(row).get("trusted_for_dashboard") is False]
    return {
        "audit_rows_scanned": len(rows),
        "trusted_rows": len(trusted_rows),
        "quarantined_rows": len(quarantined_rows),
        "contaminated_queue_ids": _list(quarantine.get("contaminated_queue_ids")),
        "trusted_recovered_queue_ids": _list(quarantine.get("trusted_recovered_queue_ids")),
        "untrusted_expression_hashes": _list(quarantine.get("contaminated_expression_hashes")) or _list(trusted.get("untrusted_expression_hashes")),
        "trusted_expression_hashes": _list(trusted.get("trusted_expression_hashes")),
        "provenance_files_present": inputs["status"].get("provenance_audit", {}).get("status") == "ok",
        "dashboard_using_trusted_index": inputs["status"].get("trusted_index", {}).get("status") == "ok",
        "p9_using_trusted_index": inputs["status"].get("trusted_index", {}).get("status") == "ok",
    }


def _simulation_evidence_summary(inputs: Mapping[str, Any]) -> dict[str, Any]:
    dashboard = _mapping(inputs["json"].get("dashboard_json"))
    executive = _mapping(dashboard.get("executive_summary"))
    hygiene = _mapping(dashboard.get("risk_hygiene"))
    rows = _list(inputs["csv"].get("global_results"))
    best_sharpe = _max_float(rows, "sharpe", executive.get("best_sharpe"))
    best_fitness = _max_float(rows, "fitness", executive.get("best_fitness"))
    statuses = Counter(_status(row) for row in rows)
    return {
        "total_candidates_observed": _int(executive.get("total_unique_queue_ids_observed"), len(rows)),
        "trusted_simulation_successes": _int(executive.get("simulation_successes"), statuses.get("simulation_succeeded", 0)),
        "quality_rejects": _int(executive.get("quality_reject_count"), statuses.get("quality_reject", 0)),
        "submit_review_count": _int(executive.get("submit_review_count"), statuses.get("submit_review", 0)),
        "unknown_review_count": _int(executive.get("unknown_review_count"), statuses.get("unknown_review", 0)),
        "best_sharpe": best_sharpe,
        "best_fitness": best_fitness,
        "latest_completed_batch_or_chunk": _latest_completed_batch(inputs),
        "rows_with_alpha_id_but_missing_metrics": _int(hygiene.get("rows_with_alpha_id_but_missing_metrics"), 0),
        "current_evidence_limitations": "Live simulation is locked; evidence is limited to local sidecar files and existing results.",
    }


def _quality_gate_summary(inputs: Mapping[str, Any]) -> dict[str, Any]:
    rows = _list(inputs["csv"].get("global_results"))
    statuses = Counter(_text(row.get("gate_decision") or row.get("quality_decision") or row.get("bridge_status")) for row in rows)
    return {
        "quality_rejects": statuses.get("quality_reject", 0) + statuses.get("rejected", 0),
        "submit_review": statuses.get("submit_review", 0),
        "unknown_review": statuses.get("unknown_review", 0),
        "insufficient_data": statuses.get("insufficient_data", 0),
    }


def _template_feedback_summary(inputs: Mapping[str, Any]) -> dict[str, Any]:
    template_rows = _list(inputs["csv"].get("template_leaderboard"))
    field_rows = _list(inputs["csv"].get("field_leaderboard"))
    transform_rows = _list(inputs["csv"].get("transform_leaderboard"))
    return {
        "template_leaderboard_rows": len(template_rows),
        "field_leaderboard_rows": len(field_rows),
        "transform_leaderboard_rows": len(transform_rows),
        "top_template_id": _text(template_rows[0].get("template_id") if template_rows else ""),
        "top_field_family": _text(field_rows[0].get("field_family") if field_rows else ""),
        "top_transform": _text(transform_rows[0].get("transform") if transform_rows else ""),
    }


def _llm_context_summary(inputs: Mapping[str, Any]) -> dict[str, Any]:
    context = _mapping(inputs["json"].get("llm_context"))
    return {
        "context_present": bool(context),
        "source_dashboard_path": _text(context.get("source_dashboard_path")),
        "global_results_rows_in_context": _int(context.get("global_results_rows"), 0),
        "prompt_budget_mode": _text(context.get("prompt_budget_mode") or context.get("mode")),
    }


def _llm_recommendation_summary(inputs: Mapping[str, Any]) -> dict[str, Any]:
    rec = _mapping(inputs["json"].get("llm_recommendations"))
    metadata = _mapping(rec.get("metadata"))
    recommendations = _mapping(rec.get("recommendations"))
    return {
        "current_recommendation_source": _text(metadata.get("source") or rec.get("source") or "unknown"),
        "template_actions": len(_list(recommendations.get("template_actions") or rec.get("template_actions"))),
        "field_actions": len(_list(recommendations.get("field_actions") or rec.get("field_actions"))),
        "transform_actions": len(_list(recommendations.get("transform_actions") or rec.get("transform_actions"))),
        "candidate_template_ideas": len(_list(recommendations.get("candidate_template_ideas") or rec.get("candidate_template_ideas"))),
        "recommendations_present": bool(rec),
    }


def _evolution_summary(inputs: Mapping[str, Any]) -> dict[str, Any]:
    state = _mapping(inputs["json"].get("evolution_state"))
    return {
        "evolution_candidates_generated": _int(
            state.get("evolved_candidates") or state.get("candidate_count") or state.get("output_rows"),
            len(_list(state.get("candidates"))),
        ),
        "source": _text(state.get("source") or state.get("recommendation_source")),
        "state_present": bool(state),
    }


def _dedup_summary(inputs: Mapping[str, Any]) -> dict[str, Any]:
    state = _mapping(inputs["json"].get("dedup_state"))
    return {
        "dedup_input_candidates": _int(state.get("input_candidates") or state.get("input_rows"), 0),
        "dedup_kept_candidates": _int(state.get("kept_candidates") or state.get("kept_rows"), 0),
        "dedup_removed_candidates": _int(state.get("removed_candidates") or state.get("removed_rows"), 0),
        "state_present": bool(state),
    }


def _next_batch_summary(inputs: Mapping[str, Any]) -> dict[str, Any]:
    registry = _mapping(inputs["json"].get("next_batch_registry"))
    state = _mapping(inputs["json"].get("next_batch_state"))
    batches = [_mapping(row) for row in _list(registry.get("batches"))]
    latest = _text(registry.get("latest_batch_id") or state.get("batch_id"))
    latest_batch = next((batch for batch in batches if _text(batch.get("batch_id")) == latest), batches[-1] if batches else {})
    selected = _int(latest_batch.get("selected_candidates") or state.get("selected_candidates"), 0)
    return {
        "next_batch_exists": bool(latest or batches),
        "latest_batch_id": latest,
        "selected_candidates": selected,
        "active_pending_queue_ids": _list(registry.get("active_pending_queue_ids_after_reconciliation")) or _list(state.get("active_pending_queue_ids_after_reconciliation")),
        "safe_only_in_future_live_mode": True,
        "recommended_poll_commands_suppressed_by_p11": bool(_list(registry.get("recommended_poll_commands"))),
    }


def _factor_family_summary(inputs: Mapping[str, Any]) -> dict[str, Any]:
    p13_summary = _mapping(inputs["json"].get("field_family_summary"))
    p13_index = _mapping(inputs["json"].get("field_family_index"))
    if p13_summary:
        top_used = _list(p13_summary.get("top_used_families"))
        return {
            "factor_family_index_present": bool(p13_index),
            "family_count": _int(p13_summary.get("families_detected"), 0),
            "families_detected": _int(p13_summary.get("families_detected"), 0),
            "top_used_families": top_used,
            "overconcentrated_families": _list(p13_summary.get("overconcentrated_families")),
            "families_with_positive_evidence": _list(p13_summary.get("families_with_positive_evidence")),
            "families_with_negative_evidence": _list(p13_summary.get("families_with_negative_evidence")),
            "unknown_family_count": _int(p13_summary.get("unknown_family_count"), 0),
            "recommended_family_actions": _mapping(p13_summary.get("recommended_family_actions")),
            "similarity_audit_rows": len(_list(inputs["jsonl"].get("similarity_audit"))),
            "top_family": _text(top_used[0] if top_used else ""),
        }
    index = _mapping(inputs["json"].get("factor_family_index"))
    families = _list(index.get("families"))
    if not families and isinstance(index.get("family_index"), Mapping):
        families = list(_mapping(index.get("family_index")).values())
    similarity_rows = _list(inputs["jsonl"].get("similarity_audit"))
    return {
        "factor_family_index_present": bool(index),
        "family_count": _int(index.get("family_count"), len(families)),
        "similarity_audit_rows": len(similarity_rows),
        "top_family": _text(_mapping(families[0]).get("family_id") if families else index.get("top_family")),
    }


def _risk_register(**sections: Any) -> list[dict[str, Any]]:
    pending = _mapping(sections.get("pending_state"))
    provenance = _mapping(sections.get("provenance_state"))
    runtime = _mapping(sections.get("runtime_safety"))
    evidence = _mapping(sections.get("simulation_evidence_summary"))
    llm = _mapping(sections.get("llm_recommendation_summary"))
    factor = _mapping(sections.get("factor_family_summary"))
    return [
        _risk("queue_id_collision_risk", "medium", "monitoring", f"contaminated_queue_ids={len(_list(provenance.get('contaminated_queue_ids')))}", "P9B versioned queue IDs and P9D provenance audit", "Implement cleanup/archive policy for old queue IDs."),
        _risk("provenance_contamination_risk", "medium", "monitoring", f"quarantined_rows={provenance.get('quarantined_rows')}", "Trusted index and collision quarantine are active", "Keep dashboard/P9 restricted to trusted rows."),
        _risk("stale_pending_risk", "medium", "mitigated" if not _list(pending.get("still_blocking_rows")) else "open", f"unresolved={len(_list(pending.get('unresolved_pending_rows')))} deferred={len(_list(pending.get('deferred_pending_rows')))}", "P11B reconciliation and P11C manual decisions", "Revisit deferred rows only after explicit live unlock."),
        _risk("fallback_generation_quality_risk", "medium", "monitoring", f"recommendation_source={llm.get('current_recommendation_source')}", "Manual/validated recommendation workflow exists", "Compare manual LLM versus fallback candidates in P17."),
        _risk("field_family_concentration_risk", "medium", "open", f"family_count={factor.get('family_count')}", "P10 factor-family dedup exists", "Build P13 unified field family classifier."),
        _risk("low_sharpe_dominance_risk", "high", "monitoring", f"best_sharpe={evidence.get('best_sharpe')}", "Quality gate and dashboard track weak evidence", "Use memory-aware policy to reduce weak families."),
        _risk("unsafe_live_execution_risk", "low", "mitigated", f"mode={runtime.get('runtime_mode')} api_allowed={runtime.get('worldquant_api_allowed')}", "P11 runtime safety lock blocks live actions", "Create P16 live unlock checklist before any live mode."),
        _risk("missing_metrics_risk", "medium", "monitoring", f"rows_with_alpha_id_but_missing_metrics={evidence.get('rows_with_alpha_id_but_missing_metrics')}", "Dashboard hygiene tracks missing metrics", "Separate metric-fetch plan after live unlock."),
    ]


def _risk(risk_id: str, severity: str, status: str, evidence: str, mitigation: str, next_step: str) -> dict[str, str]:
    return {
        "risk_id": risk_id,
        "severity": severity,
        "status": status,
        "evidence": evidence,
        "mitigation_already_implemented": mitigation,
        "next_mitigation_step": next_step,
    }


def _open_issues() -> list[dict[str, str]]:
    titles = [
        ("unified_field_family_classifier", "Need unified field family classifier.", "high"),
        ("memory_aware_generation_policy", "Need memory-aware generation policy.", "high"),
        ("local_orchestrator_dashboard", "Need local-only orchestrator dashboard.", "medium"),
        ("candidate_diversity_controls", "Need stronger candidate diversity controls.", "medium"),
        ("live_unlock_checklist", "Need live simulation unlock checklist, later.", "medium"),
        ("manual_vs_fallback_report", "Need report comparing manual LLM vs fallback candidates.", "medium"),
        ("quarantine_cleanup_policy", "Need cleanup policy for old quarantined rows.", "low"),
    ]
    return [{"issue_id": issue_id, "title": title, "priority": priority, "status": "open"} for issue_id, title, priority in titles]


def _load_inputs(paths: Mapping[str, Path]) -> dict[str, Any]:
    data = {"json": {}, "jsonl": {}, "csv": {}, "status": {}, "missing_inputs": []}
    json_keys = {
        "runtime_mode",
        "readiness_state",
        "dry_run_state",
        "pending_reconciliation",
        "pending_decisions",
        "next_batch_registry",
        "collision_quarantine",
        "trusted_index",
        "dashboard_json",
        "llm_context",
        "llm_recommendations",
        "evolution_state",
        "dedup_state",
        "next_batch_state",
        "factor_family_index",
        "field_family_summary",
        "field_family_index",
    }
    jsonl_keys = {"provenance_audit", "similarity_audit", "pending_decision_audit"}
    csv_keys = {"global_results", "template_leaderboard", "field_leaderboard", "transform_leaderboard"}
    for key, path in paths.items():
        if key in json_keys:
            value, status = _read_json(path)
            data["json"][key] = value
        elif key in jsonl_keys:
            value, status = _read_jsonl(path)
            data["jsonl"][key] = value
        elif key in csv_keys:
            value, status = _read_csv(path)
            data["csv"][key] = value
        else:
            continue
        data["status"][key] = status
        if status["status"] == "missing":
            data["missing_inputs"].append(key)
    return data


def _resolve_paths(paths: Mapping[str, str | Path] | None) -> dict[str, Path]:
    resolved = dict(DEFAULT_PATHS)
    if paths:
        for key, value in paths.items():
            if key in resolved:
                resolved[key] = Path(value)
    return resolved


def _read_json(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if not path.exists():
        return {}, {"path": str(path), "status": "missing", "record_count": 0}
    try:
        value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return {}, {"path": str(path), "status": "malformed", "record_count": 0, "error": str(exc)}
    if not isinstance(value, dict):
        return {}, {"path": str(path), "status": "invalid", "record_count": 0}
    return value, {"path": str(path), "status": "ok", "record_count": 1}


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not path.exists():
        return [], {"path": str(path), "status": "missing", "record_count": 0, "malformed_lines": 0}
    rows: list[dict[str, Any]] = []
    malformed = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if isinstance(value, dict):
            rows.append(value)
        else:
            malformed += 1
    return rows, {"path": str(path), "status": "ok", "record_count": len(rows), "malformed_lines": malformed}


def _read_csv(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not path.exists():
        return [], {"path": str(path), "status": "missing", "record_count": 0}
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = [dict(row) for row in csv.DictReader(handle)]
    except Exception as exc:
        return [], {"path": str(path), "status": "malformed", "record_count": 0, "error": str(exc)}
    return rows, {"path": str(path), "status": "ok", "record_count": len(rows)}


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")


def _latest_completed_batch(inputs: Mapping[str, Any]) -> str:
    registry = _mapping(inputs["json"].get("next_batch_registry"))
    batches = [_mapping(row) for row in _list(registry.get("batches"))]
    completed = [_text(row.get("batch_id")) for row in batches if _text(row.get("status")) == "completed"]
    return completed[-1] if completed else ""


def _max_float(rows: Sequence[Mapping[str, Any]], key: str, fallback: Any = None) -> float | None:
    values = [_float(row.get(key)) for row in rows]
    values = [value for value in values if value is not None]
    if values:
        return max(values)
    return _float(fallback)


def _status(row: Mapping[str, Any]) -> str:
    return _text(row.get("normalized_status") or row.get("simulation_status") or row.get("bridge_status"))


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _int(value: Any, default: int = 0) -> int:
    try:
        if value in (None, ""):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _float(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
