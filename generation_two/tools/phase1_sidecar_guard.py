"""Guardrails for Phase 1 sidecar-only implementation tasks.

This module is intentionally conservative. It validates planned file paths,
planned commands, and stage manifests before a Phase 1 task is implemented.
It does not execute workflow commands and does not inspect real databases.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ALLOWED_EXACT_PATHS = {
    "generation_two/core/semantic_alpha_validator.py",
    "generation_two/tools/validate_semantic_alpha_candidates.py",
    "generation_two/tests/test_semantic_alpha_validator.py",
    "generation_two/tools/build_new_candidate_pool.py",
    "generation_two/tests/test_build_new_candidate_pool.py",
    "generation_two/tools/refresh_field_family_labels.py",
    "generation_two/tests/test_refresh_field_family_labels.py",
    "generation_two/tools/import_headless_simulation_results.py",
    "generation_two/tests/test_import_headless_simulation_results.py",
    "generation_two/tools/build_research_state_report.py",
    "generation_two/tests/test_build_research_state_report.py",
    "generation_two/tools/build_generation_policy.py",
    "generation_two/tests/test_build_generation_policy.py",
    "generation_two/tools/phase1_sidecar_guard.py",
    "generation_two/tests/test_phase1_sidecar_guard.py",
    "generation_two/tools/run_phase1_sidecar_workflow.py",
    "generation_two/tests/test_run_phase1_sidecar_workflow.py",
    "generation_two/memory/semantic_alpha_validation_results.jsonl",
    "generation_two/reports/semantic_alpha_validation_summary.md",
    "generation_two/memory/new_candidate_pool.jsonl",
    "generation_two/reports/new_candidate_pool_summary.md",
    "generation_two/memory/field_family_label_refresh.jsonl",
    "generation_two/reports/field_family_label_refresh_summary.md",
    "generation_two/memory/headless_simulation_results_normalized.jsonl",
    "generation_two/reports/headless_simulation_import_summary.md",
    "generation_two/memory/phase1_sidecar_workflow_plan.json",
    "generation_two/reports/phase1_sidecar_workflow_plan.md",
    "docs/superpowers/plans/phase1_sidecar_workflow_plan.md",
    "generation_two/reports/research_state_report.json",
    "generation_two/reports/research_state_summary.md",
    "generation_two/memory/generation_policy.json",
}

ALLOWED_PREFIXES = (
    "docs/superpowers/specs/",
    "docs/superpowers/plans/",
)

PROTECTED_PREFIXES = (
    "generation_two/gui/",
    "generation_two/storage/",
    "generation_two/wqg2/",
    "generation_two_backup_before_codex/",
)

PROTECTED_EXACT_PATHS = {
    "generation_two/core/template_validator.py",
    "generation_two/core/compiler_knowledge.json",
    "generation_two/core/simulator_tester.py",
    "generation_two/storage/backtest_storage.py",
    "generation_two_backtests.db",
}

DATABASE_SUFFIXES = (".db", ".sqlite", ".sqlite3")
SENSITIVE_PATH_PARTS = (
    "credentials",
    "credential",
    "tokens",
    "token",
    "cookies",
    "cookie",
    "sessions",
    "session",
    ".env",
    "__pycache__",
    ".pyc",
    "cache/",
    "logs/",
)

BLOCKED_COMMAND_MARKERS = (
    "--execute",
    "--submit",
    "submit_alpha",
    "run_controlled_simulation_queue",
    "run_batch_chunk_headless",
    "invoke-restmethod",
    "curl ",
    "wget ",
    "gh api",
    "test-netconnection",
    "docker ",
    "credential",
    "credentials",
    "token",
    "cookie",
    "session",
    ".env",
    ".db",
    ".sqlite",
    ".sqlite3",
)


def generated_at(seed: int | None = None) -> str:
    if seed is not None:
        return datetime.fromtimestamp(seed, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_path(value: str | Path) -> str:
    text = str(value).replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    return text


def _path_block_reason(path: str) -> str | None:
    lowered = path.lower()
    if lowered.endswith(DATABASE_SUFFIXES):
        return "database_file"
    if path in PROTECTED_EXACT_PATHS:
        return "protected_runtime_path"
    if any(path.startswith(prefix) for prefix in PROTECTED_PREFIXES):
        return "protected_runtime_path"
    if any(part in lowered for part in SENSITIVE_PATH_PARTS):
        return "sensitive_or_generated_runtime_path"
    if path in ALLOWED_EXACT_PATHS:
        return None
    if any(path.startswith(prefix) for prefix in ALLOWED_PREFIXES):
        return None
    return "not_in_phase1_allowlist"


def evaluate_changed_paths(paths: Iterable[str | Path], seed: int | None = None) -> dict[str, Any]:
    allowed_paths: list[str] = []
    blocked_paths: list[dict[str, str]] = []

    for raw_path in paths:
        path = normalize_path(raw_path)
        reason = _path_block_reason(path)
        if reason:
            blocked_paths.append({"path": path, "reason": reason})
        else:
            allowed_paths.append(path)

    return {
        "status": "blocked" if blocked_paths else "pass",
        "generated_at": generated_at(seed),
        "allowed_paths": allowed_paths,
        "blocked_paths": blocked_paths,
        "warnings": [],
    }


def evaluate_command(command: str) -> dict[str, Any]:
    lowered = command.lower()
    blocked_reasons = [marker for marker in BLOCKED_COMMAND_MARKERS if marker in lowered]
    return {
        "status": "blocked" if blocked_reasons else "pass",
        "command": command,
        "blocked_reasons": blocked_reasons,
    }


def evaluate_stage_manifest(manifest: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    blocked_reasons: list[str] = []

    if manifest.get("sidecar_only") is not True:
        blocked_reasons.append("sidecar_only_required")
    if manifest.get("allow_api_calls") is not False:
        blocked_reasons.append("api_calls_must_be_disabled")
    if manifest.get("allow_db_writes") is not False:
        blocked_reasons.append("db_writes_must_be_disabled")
    if manifest.get("touches_runtime_generation") is not False:
        blocked_reasons.append("runtime_generation_changes_disallowed")

    path_report = evaluate_changed_paths(manifest.get("planned_paths", []), seed=seed)
    if path_report["status"] != "pass":
        blocked_reasons.append("planned_path_guard_failed")

    command_reports = [evaluate_command(command) for command in manifest.get("commands", [])]
    if any(report["status"] != "pass" for report in command_reports):
        blocked_reasons.append("command_guard_failed")

    return {
        "status": "blocked" if blocked_reasons else "pass",
        "generated_at": generated_at(seed),
        "stage": manifest.get("stage", "unknown"),
        "blocked_reasons": blocked_reasons,
        "path_report": path_report,
        "command_reports": command_reports,
        "sidecar_only": manifest.get("sidecar_only"),
        "allow_api_calls": manifest.get("allow_api_calls"),
        "allow_db_writes": manifest.get("allow_db_writes"),
        "touches_runtime_generation": manifest.get("touches_runtime_generation"),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 1 Sidecar Guard Report",
        "",
        f"- generated_at: {report.get('generated_at')}",
        f"- stage: {report.get('stage')}",
        f"- status: {report.get('status')}",
        "",
        "## Blocked Reasons",
    ]
    blocked_reasons = report.get("blocked_reasons", [])
    if blocked_reasons:
        lines.extend(f"- {reason}" for reason in blocked_reasons)
    else:
        lines.append("- none")

    lines.extend(["", "## Planned Paths"])
    path_report = report.get("path_report", {})
    for path in path_report.get("allowed_paths", []):
        lines.append(f"- allowed: {path}")
    for item in path_report.get("blocked_paths", []):
        lines.append(f"- blocked: {item['path']} ({item['reason']})")

    lines.extend(["", "## Planned Commands"])
    for command_report in report.get("command_reports", []):
        reason_text = ", ".join(command_report.get("blocked_reasons", [])) or "none"
        lines.append(f"- {command_report['status']}: {command_report['command']} | blocked_reasons={reason_text}")
    return "\n".join(lines) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"manifest must be a JSON object: {path}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Phase 1 sidecar-only task manifests.")
    parser.add_argument("--manifest", required=True, help="Path to a stage manifest JSON file.")
    parser.add_argument("--out", help="Optional JSON report output path.")
    parser.add_argument("--summary-out", help="Optional Markdown summary output path.")
    parser.add_argument("--seed", type=int, help="Deterministic timestamp seed.")
    args = parser.parse_args(argv)

    manifest = _read_json(Path(args.manifest))
    report = evaluate_stage_manifest(manifest, seed=args.seed)

    if args.out:
        _atomic_write_text(Path(args.out), json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.summary_out:
        _atomic_write_text(Path(args.summary_out), render_markdown(report))

    print(f"status={report['status']} stage={report['stage']}")
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
