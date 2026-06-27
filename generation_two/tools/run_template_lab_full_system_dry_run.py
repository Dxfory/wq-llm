"""Run the Template Lab local-only full-system dry-run workflow."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_next_batch_registry import (  # noqa: E402
    active_pending_from_reconciled,
    load_registry,
    reconcile_next_batch_queue_statuses,
)
from template_lab_pending_reconciliation import (  # noqa: E402
    DEFAULT_RECONCILIATION_STATE,
    DEFAULT_READINESS_STATE,
)
from template_lab_runtime_safety import (  # noqa: E402
    DEFAULT_RUNTIME_MODE_PATH,
    build_safety_status,
)


DEFAULT_STATE_OUT = ROOT / "generation_two" / "memory" / "template_lab_full_system_dry_run_state.json"
DEFAULT_REPORT_OUT = ROOT / "generation_two" / "reports" / "template_lab_full_system_dry_run_report.md"
DEFAULT_MANUAL_RESPONSE = ROOT / "generation_two" / "memory" / "template_lab_llm_response_manual.json"
DEFAULT_REGISTRY = ROOT / "generation_two" / "memory" / "template_lab_next_batch_registry.json"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Template Lab full-system local dry-run orchestrator.")
    parser.add_argument("--runtime-mode", default=str(DEFAULT_RUNTIME_MODE_PATH))
    parser.add_argument("--manual-response-file", default=str(DEFAULT_MANUAL_RESPONSE))
    parser.add_argument("--registry-path", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--out-state", default=str(DEFAULT_STATE_OUT))
    parser.add_argument("--out-report", default=str(DEFAULT_REPORT_OUT))
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_template_lab_full_system_dry_run(
        runtime_mode_path=args.runtime_mode,
        manual_response_file=args.manual_response_file,
        registry_path=args.registry_path,
        out_state=args.out_state,
        out_report=args.out_report,
        verbose=bool(args.verbose),
    )
    print(f"Full-system dry-run state: {result['state_path']}")
    print(f"Full-system dry-run report: {result['report_path']}")
    print(f"Dry-run completed: {result['dry_run_completed']}")
    print(f"Runtime mode: {result['runtime_safety']['mode']}")
    print(f"WorldQuant API called: false")
    print(f"Simulation submit/poll called: false")
    print(f"Submit Alpha called: false")
    print(f"DB modified: false")
    return 0 if result["dry_run_completed"] else 1


def run_template_lab_full_system_dry_run(
    *,
    runtime_mode_path: str | Path = DEFAULT_RUNTIME_MODE_PATH,
    manual_response_file: str | Path = DEFAULT_MANUAL_RESPONSE,
    registry_path: str | Path = DEFAULT_REGISTRY,
    out_state: str | Path = DEFAULT_STATE_OUT,
    out_report: str | Path = DEFAULT_REPORT_OUT,
    verbose: bool = False,
    runner=None,
) -> dict[str, Any]:
    generated_at = datetime.now(timezone.utc).isoformat()
    safety = build_safety_status(runtime_mode_path=runtime_mode_path)
    commands = _commands(manual_response_file=Path(manual_response_file))
    steps: list[dict[str, Any]] = []
    live_api_blocked = not bool(safety["worldquant_api_allowed"])
    command_runner = runner or _run_command

    for step in commands:
        if verbose:
            print(f"[template-lab-full-dry-run] {step['name']}", flush=True)
        completed = command_runner(step["command"], cwd=ROOT)
        step_result = {
            "name": step["name"],
            "command": " ".join(step["command"]),
            "status": "passed" if completed["returncode"] == 0 else "failed",
            "returncode": completed["returncode"],
            "stdout_tail": _tail(completed.get("stdout", "")),
            "stderr_tail": _tail(completed.get("stderr", "")),
            "inputs": step.get("inputs", []),
            "outputs": step.get("outputs", []),
            "live_api_called": False,
            "simulation_submit_poll_called": False,
            "submit_alpha_called": False,
        }
        steps.append(step_result)

    registry_summary = _registry_summary(registry_path)
    state = {
        "schema_version": "p11_full_system_dry_run_v1",
        "generated_at": generated_at,
        "runtime_safety": safety,
        "steps": steps,
        "dry_run_completed": all(step["status"] == "passed" for step in steps),
        "live_api_blocked": live_api_blocked,
        "live_api_called": False,
        "simulation_submit_poll_called": False,
        "submit_alpha_called": False,
        "database_modified": False,
        "next_batch_exists": registry_summary["next_batch_exists"],
        "latest_batch_id": registry_summary["latest_batch_id"],
        "active_pending_exists": registry_summary["active_pending_exists"],
        "active_pending_queue_ids": registry_summary["active_pending_queue_ids"],
        "ready_for_future_live_simulation": bool(
            all(step["status"] == "passed" for step in steps)
            and registry_summary["next_batch_exists"]
            and not registry_summary["active_pending_exists"]
        ),
        "ready_for_local_system_development": _readiness_value("ready_for_local_system_development"),
        "remaining_modules_to_implement": [
            "Unified Research State Report v1",
            "Unified Field Family Classifier v1",
            "Memory-Aware Generation Policy v1",
            "Controlled Generation Integration behind flags",
        ],
    }
    state_path = _write_json(out_state, state)
    report_path = _write_text(out_report, _render_report(state))
    return {
        **state,
        "state_path": str(state_path),
        "report_path": str(report_path),
    }


def _commands(*, manual_response_file: Path) -> list[dict[str, Any]]:
    commands: list[dict[str, Any]] = [
        {
            "name": "provenance_audit",
            "command": [sys.executable, "generation_two\\tools\\audit_template_lab_result_provenance.py", "--verbose"],
            "outputs": [
                "generation_two/memory/template_lab_result_provenance_audit.jsonl",
                "generation_two/memory/template_lab_collision_quarantine.json",
                "generation_two/memory/template_lab_trusted_result_index.json",
            ],
        },
        {
            "name": "dashboard",
            "command": [sys.executable, "generation_two\\tools\\build_template_lab_dashboard.py", "--verbose"],
            "outputs": [
                "generation_two/memory/template_lab_mining_dashboard.json",
                "generation_two/reports/template_lab_mining_dashboard.md",
            ],
        },
        {
            "name": "llm_context",
            "command": [sys.executable, "generation_two\\tools\\build_template_lab_llm_context.py", "--verbose"],
            "outputs": [
                "generation_two/memory/template_lab_llm_context.json",
                "generation_two/reports/template_lab_llm_context.md",
            ],
        },
        {
            "name": "llm_prompt_export",
            "command": [sys.executable, "generation_two\\tools\\run_template_lab_llm_brain.py", "--export-prompt", "--verbose"],
            "outputs": [
                "generation_two/reports/template_lab_llm_brain_prompt.md",
                "generation_two/memory/template_lab_llm_brain_prompt.json",
            ],
        },
    ]
    if manual_response_file.exists():
        commands.append(
            {
                "name": "manual_llm_response_validation",
                "command": [
                    sys.executable,
                    "generation_two\\tools\\run_template_lab_llm_brain.py",
                    "--llm-response-file",
                    str(manual_response_file),
                    "--verbose",
                ],
                "inputs": [str(manual_response_file)],
                "outputs": [
                    "generation_two/memory/template_lab_llm_response_validated.json",
                    "generation_two/reports/template_lab_llm_recommendations.md",
                ],
            }
        )
    commands.extend(
        [
            {
                "name": "evolved_candidates",
                "command": [sys.executable, "generation_two\\tools\\build_template_lab_evolved_candidates.py", "--verbose"],
                "outputs": ["generation_two/memory/template_lab_evolved_candidates.jsonl"],
            },
            {
                "name": "deduped_candidates",
                "command": [sys.executable, "generation_two\\tools\\build_template_lab_deduped_candidates.py", "--verbose"],
                "outputs": ["generation_two/memory/template_lab_deduped_candidates.jsonl"],
            },
            {
                "name": "next_batch",
                "command": [sys.executable, "generation_two\\tools\\build_template_lab_next_batch.py", "--verbose"],
                "outputs": [
                    "generation_two/reports/template_lab_next_batch_report.md",
                    "generation_two/memory/template_lab_next_batch_registry.json",
                ],
            },
            {
                "name": "next_batch_registry_inspect",
                "command": [sys.executable, "generation_two\\tools\\inspect_template_lab_next_batch_runs.py", "--verbose"],
                "outputs": ["generation_two/reports/template_lab_next_batch_registry_report.md"],
            },
            {
                "name": "pending_reconciliation",
                "command": [sys.executable, "generation_two\\tools\\reconcile_template_lab_pending_state.py", "--verbose"],
                "outputs": [
                    "generation_two/memory/template_lab_pending_reconciliation_state.json",
                    "generation_two/memory/template_lab_pending_reconciliation_audit.jsonl",
                    "generation_two/reports/template_lab_pending_reconciliation_report.md",
                ],
            },
            {
                "name": "pending_decision_template_exists",
                "command": [sys.executable, "generation_two\\tools\\create_template_lab_pending_decision_template.py", "--verbose"],
                "outputs": ["generation_two/memory/template_lab_pending_decisions.json"],
            },
            {
                "name": "pending_decisions_applied",
                "command": [sys.executable, "generation_two\\tools\\apply_template_lab_pending_decisions.py", "--verbose"],
                "outputs": [
                    "generation_two/memory/template_lab_pending_decisions_applied.json",
                    "generation_two/memory/template_lab_pending_decision_audit.jsonl",
                    "generation_two/reports/template_lab_pending_decision_report.md",
                ],
            },
            {
                "name": "system_readiness",
                "command": [sys.executable, "generation_two\\tools\\inspect_template_lab_system_readiness.py", "--verbose"],
                "outputs": [
                    "generation_two/memory/template_lab_system_readiness_state.json",
                    "generation_two/reports/template_lab_system_readiness_report.md",
                ],
            },
            {
                "name": "field_family_index",
                "command": [sys.executable, "generation_two\\tools\\build_template_lab_field_family_index.py", "--verbose"],
                "outputs": [
                    "generation_two/memory/template_lab_field_family_index.json",
                    "generation_two/memory/template_lab_field_family_audit.jsonl",
                    "generation_two/memory/template_lab_field_family_summary.json",
                    "generation_two/reports/template_lab_field_family_report.md",
                ],
            },
            {
                "name": "research_state_report",
                "command": [sys.executable, "generation_two\\tools\\build_template_lab_research_state_report.py", "--verbose"],
                "outputs": [
                    "generation_two/memory/template_lab_research_state.json",
                    "generation_two/memory/template_lab_research_state_summary.json",
                    "generation_two/reports/template_lab_research_state_report.md",
                    "generation_two/reports/template_lab_research_state_todo.md",
                ],
            },
        ]
    )
    return commands


def _run_command(command: Sequence[str], *, cwd: Path) -> dict[str, Any]:
    completed = subprocess.run(
        list(command),
        cwd=str(cwd),
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def _registry_summary(registry_path: str | Path) -> dict[str, Any]:
    p11b_state = _read_json(DEFAULT_RECONCILIATION_STATE)
    if p11b_state:
        registry = _read_json(registry_path)
        active = [str(item) for item in p11b_state.get("active_pending_after_reconciliation", []) if str(item or "").strip()]
        return {
            "next_batch_exists": bool(registry.get("latest_batch_id") or registry.get("batches")),
            "latest_batch_id": str(registry.get("latest_batch_id") or ""),
            "active_pending_exists": bool(active),
            "active_pending_queue_ids": active,
        }
    try:
        registry = load_registry(registry_path)
    except Exception:
        registry = {}
    try:
        reconciled = reconcile_next_batch_queue_statuses()
        pending = active_pending_from_reconciled(reconciled)
    except Exception:
        pending = []
    batches = registry.get("batches") if isinstance(registry, Mapping) else []
    latest = str(registry.get("latest_batch_id") or "") if isinstance(registry, Mapping) else ""
    return {
        "next_batch_exists": bool(latest or batches),
        "latest_batch_id": latest,
        "active_pending_exists": bool(pending),
        "active_pending_queue_ids": [str(row.get("queue_id") or "") for row in pending if isinstance(row, Mapping)],
    }


def _readiness_value(key: str) -> Any:
    state = _read_json(DEFAULT_READINESS_STATE)
    return state.get(key)


def _read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        return {}
    try:
        value = json.loads(source.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _render_report(state: Mapping[str, Any]) -> str:
    safety = state.get("runtime_safety") if isinstance(state.get("runtime_safety"), Mapping) else {}
    lines = [
        "# Template Lab Full-System Dry-Run Report",
        "",
        f"- generated_at: {state.get('generated_at')}",
        f"- runtime mode: {safety.get('mode')}",
        f"- submit allowed: {safety.get('submit_allowed')}",
        f"- poll allowed: {safety.get('poll_allowed')}",
        f"- WorldQuant API allowed: {safety.get('worldquant_api_allowed')}",
        f"- Submit Alpha allowed: {safety.get('submit_alpha_allowed')}",
        f"- dry-run completed: {state.get('dry_run_completed')}",
        f"- ready for local system development: {state.get('ready_for_local_system_development')}",
        f"- live API blocked: {state.get('live_api_blocked')}",
        f"- live API called: {state.get('live_api_called')}",
        f"- simulation submit/poll called: {state.get('simulation_submit_poll_called')}",
        f"- Submit Alpha called: {state.get('submit_alpha_called')}",
        f"- DB modified: {state.get('database_modified')}",
        "",
        "## Steps",
        "",
    ]
    for step in state.get("steps", []):
        if not isinstance(step, Mapping):
            continue
        lines.append(f"- {step.get('name')}: {step.get('status')} (exit {step.get('returncode')})")
    lines.extend(
        [
            "",
            "## Registry",
            "",
            f"- next batch exists: {state.get('next_batch_exists')}",
            f"- latest batch id: {state.get('latest_batch_id') or 'none'}",
            f"- active pending exists: {state.get('active_pending_exists')}",
            f"- active pending queue_ids: {', '.join(state.get('active_pending_queue_ids') or []) or 'none'}",
            f"- ready for future live simulation: {state.get('ready_for_future_live_simulation')}",
            "",
            "## Remaining Modules",
            "",
        ]
    )
    for item in state.get("remaining_modules_to_implement", []):
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## Next Safe Command",
            "",
            "```cmd",
            "python generation_two\\tools\\run_template_lab_full_system_dry_run.py --verbose",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return out


def _write_text(path: str | Path, text: str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


def _tail(value: str, limit: int = 1200) -> str:
    text = str(value or "").strip()
    return text[-limit:] if len(text) > limit else text


if __name__ == "__main__":
    raise SystemExit(main())
