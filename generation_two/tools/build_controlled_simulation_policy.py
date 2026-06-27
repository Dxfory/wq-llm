"""Build the controlled simulation unlock policy sidecar.

This tool writes policy and summary files only. It does not call WorldQuant
APIs, submit alphas, simulate alphas, touch databases, or modify runtime
generation behavior.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
POLICY_VERSION = "controlled_simulation_unlock_v1"

DEFAULTS = {
    "generation_policy": ROOT / "generation_two" / "memory" / "generation_policy.json",
    "research_report": ROOT / "generation_two" / "reports" / "research_state_report.json",
    "out": ROOT / "generation_two" / "memory" / "controlled_simulation_policy.json",
    "summary_out": ROOT / "generation_two" / "reports" / "controlled_simulation_policy_summary.md",
}

HARD_BLOCKS = [
    "fnd44_cashflow_accruals",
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
    "placeholders",
    "malformed expressions",
]


def safe_read_json(path: str | Path) -> Tuple[Optional[Any], Dict[str, Any]]:
    path = Path(path)
    status = _base_status(path)
    if not path.exists():
        status["status"] = "missing"
        return None, status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return None, status
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        status["status"] = "malformed"
        status["error"] = str(exc)
        return None, status
    status["status"] = "ok"
    status["record_count"] = 1
    return payload, status


def build_controlled_simulation_policy(
    *,
    generation_policy_path: str | Path,
    research_report_path: str | Path,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    generation_policy, generation_status = safe_read_json(generation_policy_path)
    research_report, research_status = safe_read_json(research_report_path)
    generation_policy_payload = generation_policy if isinstance(generation_policy, dict) else {}
    research_report_payload = research_report if isinstance(research_report, dict) else {}

    warnings = _risk_warnings(generation_status, research_status, generation_policy_payload, research_report_payload)
    return {
        "generated_at": generated_at(seed),
        "policy_version": POLICY_VERSION,
        "policy_status": "controlled_simulation",
        "delay_generation_integration": True,
        "auto_simulate_allowed": True,
        "auto_submit_allowed": False,
        "manual_review_required_before_submit": True,
        "max_concurrent_simulations": 2,
        "max_batch_size": 10,
        "max_daily_simulations": 20,
        "cooldown_seconds_between_runs": 20,
        "stop_on_error_count": 3,
        "stop_on_invalid_field": True,
        "stop_on_rate_limit": True,
        "do_not_enable_step12": True,
        "hard_blocks": list(HARD_BLOCKS),
        "source_inputs": {
            "generation_policy": generation_status,
            "research_report": research_status,
        },
        "safety_guards": {
            "no_auto_submit": True,
            "no_alpha_submission": True,
            "no_credential_changes": True,
            "no_cookie_or_session_changes": True,
            "no_database_writes": True,
            "no_runtime_generation_integration": True,
            "queue_only_until_runner_is_explicitly_approved": True,
        },
        "risk_warnings": warnings,
        "next_actions": [
            "Build controlled_simulation_queue.jsonl from safety-validated seed quality candidates.",
            "Use at most the configured batch size and concurrency in any future approved runner.",
            "Review completed simulation results manually before any Submit Alpha action.",
        ],
    }


def render_markdown_summary(policy: Dict[str, Any]) -> str:
    lines = [
        "# Controlled Simulation Policy",
        "",
        "## Status",
        "",
        f"- policy_status: {policy.get('policy_status')}",
        f"- delay_generation_integration: {str(policy.get('delay_generation_integration')).lower()}",
        f"- auto_simulate_allowed: {str(policy.get('auto_simulate_allowed')).lower()}",
        f"- auto_submit_allowed: {str(policy.get('auto_submit_allowed')).lower()}",
        f"- manual_review_required_before_submit: {str(policy.get('manual_review_required_before_submit')).lower()}",
        "",
        "## Limits",
        "",
        f"- max_concurrent_simulations: {policy.get('max_concurrent_simulations')}",
        f"- max_batch_size: {policy.get('max_batch_size')}",
        f"- max_daily_simulations: {policy.get('max_daily_simulations')}",
        f"- cooldown_seconds_between_runs: {policy.get('cooldown_seconds_between_runs')}",
        f"- stop_on_error_count: {policy.get('stop_on_error_count')}",
        f"- stop_on_invalid_field: {str(policy.get('stop_on_invalid_field')).lower()}",
        f"- stop_on_rate_limit: {str(policy.get('stop_on_rate_limit')).lower()}",
        f"- do_not_enable_step12: {str(policy.get('do_not_enable_step12')).lower()}",
        "",
        "## Hard Blocks",
        "",
    ]
    lines.extend(f"- {item}" for item in policy.get("hard_blocks") or [])
    lines.extend(["", "## Warnings", ""])
    lines.extend(_markdown_bullets(policy.get("risk_warnings") or []))
    lines.append("")
    return "\n".join(lines)


def write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp_path, out_path)
    except PermissionError:
        out_path.write_text(text, encoding="utf-8", newline="\n")
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build controlled simulation unlock policy sidecar.")
    parser.add_argument("--generation-policy", default=str(DEFAULTS["generation_policy"]))
    parser.add_argument("--research-report", default=str(DEFAULTS["research_report"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    policy = build_controlled_simulation_policy(
        generation_policy_path=args.generation_policy,
        research_report_path=args.research_report,
        seed=args.seed,
    )
    write_json(args.out, policy)
    write_text(args.summary_out, render_markdown_summary(policy))
    print(f"Controlled simulation policy written: {args.out}")
    print(f"Controlled simulation policy summary written: {args.summary_out}")
    print(f"Policy status: {policy['policy_status']}")
    print(f"Max concurrency: {policy['max_concurrent_simulations']}")
    print(f"Auto submit allowed: {policy['auto_submit_allowed']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _risk_warnings(
    generation_status: Dict[str, Any],
    research_status: Dict[str, Any],
    generation_policy: Dict[str, Any],
    research_report: Dict[str, Any],
) -> list[str]:
    warnings = [
        "Controlled simulation is queue/policy only; this tool performs no API, submission, simulation, database, or runtime generation action.",
        "Submit Alpha remains disabled and requires manual review before any future action.",
        "Step12 remains disabled for this controlled simulation unlock.",
    ]
    for name, status in (("generation_policy", generation_status), ("research_report", research_status)):
        if status.get("status") in {"missing", "empty", "malformed"}:
            warnings.append(f"{name} is {status['status']}")
        if status.get("error"):
            warnings.append(f"{name} parse error: {status['error']}")
    if generation_policy.get("auto_submit_allowed") is True:
        warnings.append("source generation_policy requested auto submit; controlled simulation policy overrides this to false")
    if research_report.get("blocking_issues"):
        warnings.append("research report has blocking issues; keep generation integration delayed")
    return _dedupe_sorted(warnings)


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
    }


def _dedupe_sorted(values: Sequence[str]) -> list[str]:
    return sorted({str(value) for value in values if value})


def _markdown_bullets(items: Sequence[str]) -> list[str]:
    if not items:
        return ["- None."]
    return [f"- {item}" for item in items]


if __name__ == "__main__":
    raise SystemExit(main())
