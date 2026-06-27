"""P11C manual local decisions for unresolved Template Lab pending rows."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = "p11c_v1"
ALLOWED_DECISIONS = {
    "defer_until_live_simulation_resumes",
    "abandon_local_pending",
    "manual_review_later",
    "keep_blocking",
}

DEFAULT_RECONCILIATION_STATE = Path("generation_two/memory/template_lab_pending_reconciliation_state.json")
DEFAULT_RECONCILIATION_AUDIT = Path("generation_two/memory/template_lab_pending_reconciliation_audit.jsonl")
DEFAULT_DECISIONS = Path("generation_two/memory/template_lab_pending_decisions.json")
DEFAULT_APPLIED = Path("generation_two/memory/template_lab_pending_decisions_applied.json")
DEFAULT_AUDIT = Path("generation_two/memory/template_lab_pending_decision_audit.jsonl")
DEFAULT_REPORT = Path("generation_two/reports/template_lab_pending_decision_report.md")
DEFAULT_RUNTIME_MODE = Path("generation_two/config/template_lab_runtime_mode.json")


def create_pending_decision_template(
    *,
    reconciliation_state_path: str | Path = DEFAULT_RECONCILIATION_STATE,
    reconciliation_audit_path: str | Path = DEFAULT_RECONCILIATION_AUDIT,
    runtime_mode_path: str | Path = DEFAULT_RUNTIME_MODE,
    created_at: str | None = None,
) -> dict[str, Any]:
    state = _read_json(reconciliation_state_path)
    audit_rows = _read_jsonl(reconciliation_audit_path)
    audit_by_id = {_text(row.get("queue_id")): row for row in audit_rows if _text(row.get("queue_id"))}
    unresolved = [_text(item) for item in _list(state.get("unresolved_queue_ids")) if _text(item)]
    if not unresolved:
        unresolved = [_text(item) for item in _list(state.get("active_pending_after_reconciliation")) if _text(item)]
    runtime = _read_json(runtime_mode_path)
    decisions = []
    for queue_id in unresolved:
        evidence = audit_by_id.get(queue_id, {})
        has_progress_url = bool(evidence.get("evidence_progress_url_present"))
        decision = "defer_until_live_simulation_resumes" if has_progress_url else "abandon_local_pending"
        reason = (
            "Unresolved local pending row; live poll intentionally paused during system development."
            if has_progress_url
            else "Not submitted or not locally verifiable; keep raw files but do not block system development."
        )
        decisions.append(
            {
                "queue_id": queue_id,
                "decision": decision,
                "reason": reason,
                "allow_readiness_to_continue": True,
                "treat_as_terminal_for_local_readiness": True,
                "do_not_use_as_success_evidence": True,
                "do_not_use_for_duplicate_exclusion": True,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": created_at or _utc_now(),
        "mode": _text(runtime.get("mode")) or "development_no_simulation",
        "notes": "Manual local decisions only. Does not call API or modify raw results.",
        "decisions": decisions,
        "local_only": True,
        "worldquant_api_called": False,
        "simulation_submit_called": False,
        "simulation_poll_called": False,
        "submit_alpha_called": False,
        "llm_called": False,
        "database_modified": False,
    }


def write_pending_decision_template(template: Mapping[str, Any], *, out_path: str | Path = DEFAULT_DECISIONS) -> Path:
    _write_json(out_path, template)
    return Path(out_path)


def apply_pending_decisions(
    *,
    decisions_path: str | Path = DEFAULT_DECISIONS,
    reconciliation_state_path: str | Path = DEFAULT_RECONCILIATION_STATE,
    applied_at: str | None = None,
) -> dict[str, Any]:
    payload = _read_json(decisions_path)
    reconciliation = _read_json(reconciliation_state_path)
    unresolved = {_text(item) for item in _list(reconciliation.get("unresolved_queue_ids")) if _text(item)}
    unresolved.update(_text(item) for item in _list(reconciliation.get("active_pending_after_reconciliation")) if _text(item))
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    seen: set[str] = set()
    for raw in _list(payload.get("decisions")):
        row = dict(raw) if isinstance(raw, Mapping) else {}
        queue_id = _text(row.get("queue_id"))
        decision = _text(row.get("decision"))
        if not queue_id:
            errors.append("missing_queue_id")
            continue
        if queue_id in seen:
            errors.append(f"duplicate_queue_id:{queue_id}")
            continue
        seen.add(queue_id)
        if decision not in ALLOWED_DECISIONS:
            errors.append(f"unknown_decision:{queue_id}:{decision}")
        if unresolved and queue_id not in unresolved:
            errors.append(f"queue_id_not_unresolved:{queue_id}")
        applied = {
            "schema_version": SCHEMA_VERSION,
            "queue_id": queue_id,
            "decision": decision,
            "reason": _text(row.get("reason")),
            "allow_readiness_to_continue": bool(row.get("allow_readiness_to_continue")),
            "treat_as_terminal_for_local_readiness": bool(row.get("treat_as_terminal_for_local_readiness")),
            "do_not_use_as_success_evidence": row.get("do_not_use_as_success_evidence") is not False,
            "do_not_use_for_duplicate_exclusion": row.get("do_not_use_for_duplicate_exclusion") is not False,
            "applied": decision in ALLOWED_DECISIONS,
            "still_blocks_local_readiness": not _decision_allows_local_readiness(row),
        }
        rows.append(applied)
    missing = sorted(unresolved - seen)
    for queue_id in missing:
        errors.append(f"missing_decision_for_unresolved_queue_id:{queue_id}")
    counts = Counter(row["decision"] for row in rows)
    still_blocking = [row["queue_id"] for row in rows if row["still_blocks_local_readiness"]]
    applied = {
        "schema_version": SCHEMA_VERSION,
        "applied_at": applied_at or _utc_now(),
        "source_decisions_path": str(Path(decisions_path)),
        "valid": not errors,
        "errors": errors,
        "total_unresolved_pending_rows": len(unresolved),
        "decisions_applied": len(rows),
        "classification_counts": dict(sorted(counts.items())),
        "deferred_pending_rows": [row["queue_id"] for row in rows if row["decision"] == "defer_until_live_simulation_resumes"],
        "abandoned_pending_rows": [row["queue_id"] for row in rows if row["decision"] == "abandon_local_pending"],
        "manual_review_later_rows": [row["queue_id"] for row in rows if row["decision"] == "manual_review_later"],
        "still_blocking_queue_ids": still_blocking + missing,
        "rows_allowed_to_continue_local_readiness": [
            row["queue_id"] for row in rows if not row["still_blocks_local_readiness"]
        ],
        "decisions": rows,
        "local_only": True,
        "worldquant_api_called": False,
        "simulation_submit_called": False,
        "simulation_poll_called": False,
        "submit_alpha_called": False,
        "llm_called": False,
        "database_modified": False,
    }
    return applied


def write_pending_decision_outputs(
    applied: Mapping[str, Any],
    *,
    applied_path: str | Path = DEFAULT_APPLIED,
    audit_path: str | Path = DEFAULT_AUDIT,
    report_path: str | Path = DEFAULT_REPORT,
) -> dict[str, str]:
    rows = [_audit_row(row) for row in _list(applied.get("decisions"))]
    _write_json(applied_path, applied)
    _write_jsonl(audit_path, rows)
    _write_text(report_path, render_pending_decision_report(applied))
    return {"applied": str(Path(applied_path)), "audit": str(Path(audit_path)), "report": str(Path(report_path))}


def load_applied_pending_decisions(path: str | Path = DEFAULT_APPLIED) -> dict[str, Any]:
    return _read_json(path)


def applied_decision_summary(applied: Mapping[str, Any]) -> dict[str, Any]:
    decisions = [_mapping(row) for row in _list(applied.get("decisions"))]
    allowed = {
        _text(row.get("queue_id"))
        for row in decisions
        if _decision_allows_local_readiness(row)
    }
    return {
        "valid": applied.get("valid") is True,
        "deferred_pending_rows": _list(applied.get("deferred_pending_rows")),
        "abandoned_pending_rows": _list(applied.get("abandoned_pending_rows")),
        "manual_review_later_rows": _list(applied.get("manual_review_later_rows")),
        "still_blocking_queue_ids": _list(applied.get("still_blocking_queue_ids")),
        "rows_allowed_to_continue_local_readiness": sorted(item for item in allowed if item),
        "do_not_use_as_success_evidence_queue_ids": [
            _text(row.get("queue_id")) for row in decisions if row.get("do_not_use_as_success_evidence") is True
        ],
        "do_not_use_for_duplicate_exclusion_queue_ids": [
            _text(row.get("queue_id")) for row in decisions if row.get("do_not_use_for_duplicate_exclusion") is True
        ],
    }


def render_pending_decision_report(applied: Mapping[str, Any]) -> str:
    lines = [
        "# Template Lab Pending Decision Report",
        "",
        f"- applied_at: {applied.get('applied_at')}",
        f"- valid: {applied.get('valid')}",
        f"- total unresolved pending rows: {applied.get('total_unresolved_pending_rows')}",
        f"- decisions applied: {applied.get('decisions_applied')}",
        f"- rows allowed to continue local readiness: {', '.join(_list(applied.get('rows_allowed_to_continue_local_readiness'))) or 'none'}",
        f"- rows still blocking: {', '.join(_list(applied.get('still_blocking_queue_ids'))) or 'none'}",
        f"- deferred rows: {', '.join(_list(applied.get('deferred_pending_rows'))) or 'none'}",
        f"- abandoned rows: {', '.join(_list(applied.get('abandoned_pending_rows'))) or 'none'}",
        f"- manual review later rows: {', '.join(_list(applied.get('manual_review_later_rows'))) or 'none'}",
        "",
        "## Safety Checklist",
        "",
        f"- WorldQuant API called: {applied.get('worldquant_api_called')}",
        f"- simulation submit called: {applied.get('simulation_submit_called')}",
        f"- simulation poll called: {applied.get('simulation_poll_called')}",
        f"- Submit Alpha called: {applied.get('submit_alpha_called')}",
        f"- LLM called: {applied.get('llm_called')}",
        f"- DB modified: {applied.get('database_modified')}",
        "",
        "## Decisions",
        "",
        "| queue_id | decision | local readiness | reason |",
        "|---|---|---|---|",
    ]
    for row in _list(applied.get("decisions")):
        item = _mapping(row)
        local = "blocked" if item.get("still_blocks_local_readiness") else "allowed"
        lines.append(f"| {item.get('queue_id')} | {item.get('decision')} | {local} | {item.get('reason')} |")
    lines.extend(
        [
            "",
            "## Next Recommended Phase",
            "",
            "- Continue local system development with live simulation locked. Revisit deferred rows only when live simulation is explicitly unlocked.",
            "",
        ]
    )
    return "\n".join(lines)


def _decision_allows_local_readiness(row: Mapping[str, Any]) -> bool:
    decision = _text(row.get("decision"))
    return bool(
        decision in {"defer_until_live_simulation_resumes", "abandon_local_pending", "manual_review_later"}
        and row.get("allow_readiness_to_continue") is True
        and row.get("treat_as_terminal_for_local_readiness") is True
        and row.get("do_not_use_as_success_evidence") is not False
        and row.get("do_not_use_for_duplicate_exclusion") is not False
    )


def _audit_row(row: Any) -> dict[str, Any]:
    item = _mapping(row)
    return {
        "schema_version": SCHEMA_VERSION,
        "queue_id": _text(item.get("queue_id")),
        "decision": _text(item.get("decision")),
        "allow_readiness_to_continue": bool(item.get("allow_readiness_to_continue")),
        "treat_as_terminal_for_local_readiness": bool(item.get("treat_as_terminal_for_local_readiness")),
        "do_not_use_as_success_evidence": item.get("do_not_use_as_success_evidence") is True,
        "do_not_use_for_duplicate_exclusion": item.get("do_not_use_for_duplicate_exclusion") is True,
        "still_blocks_local_readiness": bool(item.get("still_blocks_local_readiness")),
        "reason": _text(item.get("reason")),
    }


def _read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        return {}
    try:
        value = json.loads(source.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    rows = []
    for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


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


def _list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
