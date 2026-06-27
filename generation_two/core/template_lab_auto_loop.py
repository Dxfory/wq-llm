"""Sidecar Template Lab auto-mining loop orchestration.

This module coordinates existing Template Lab batch-cycle sidecar paths. It
does not submit alphas, write databases, modify GUI paths, or bypass the P5
stateful submit/poll protections.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUEUE_DIR = ROOT / "generation_two" / "memory" / "template_lab_balanced_chunks"
DEFAULT_MEMORY_DIR = ROOT / "generation_two" / "memory"
DEFAULT_REPORTS_DIR = ROOT / "generation_two" / "reports"
DEFAULT_RESULTS_DIR = DEFAULT_MEMORY_DIR / "template_lab_simulation_results"
DEFAULT_STATE_OUT = DEFAULT_MEMORY_DIR / "template_lab_auto_loop_state.json"
DEFAULT_SUMMARY_OUT = DEFAULT_REPORTS_DIR / "template_lab_auto_loop_summary.md"
DEFAULT_EXISTING_RESULTS_GLOB = str(DEFAULT_RESULTS_DIR / "template_lab_*.jsonl")


BatchCycleRunner = Callable[..., Mapping[str, Any]]
Sleeper = Callable[[float], None]


@dataclass(frozen=True)
class AutoLoopConfig:
    queue_dir: Path = DEFAULT_QUEUE_DIR
    start_chunk: str = "balanced_0001"
    max_chunks: int = 1
    max_cycles: int = 1
    max_submit_per_cycle: int = 2
    max_poll_per_cycle: int = 5
    sleep_seconds: int = 300
    dry_run: bool = True
    execute: bool = False
    stop_on_submit_review: bool = False
    stop_on_error: bool = False
    allow_unknown_review: bool = False
    retry_poll_failed: bool = False
    verbose: bool = False
    state_out: Path = DEFAULT_STATE_OUT
    summary_out: Path = DEFAULT_SUMMARY_OUT
    results_dir: Path = DEFAULT_RESULTS_DIR
    reports_dir: Path = DEFAULT_REPORTS_DIR
    existing_results_glob: str = DEFAULT_EXISTING_RESULTS_GLOB


def run_template_lab_auto_loop(
    config: AutoLoopConfig,
    *,
    batch_cycle_runner: BatchCycleRunner,
    sleeper: Sleeper = time.sleep,
) -> dict[str, Any]:
    _ensure_safe_env_defaults()
    started_at = _utc_now()
    chunks = resolve_chunk_sequence(config.queue_dir, config.start_chunk, config.max_chunks)
    cycles: list[dict[str, Any]] = []
    totals = _empty_totals()
    stopped_reason = ""
    current_chunk = chunks[0]["chunk_id"] if chunks else ""
    current_chunk_status = "no_chunk_files"
    latest_paths = _empty_latest_paths()
    mode = "dry_run" if config.dry_run else "execute"

    try:
        if not chunks:
            stopped_reason = "no_more_chunk_files"
        for chunk_info in chunks:
            current_chunk = chunk_info["chunk_id"]
            queue_path = Path(chunk_info["queue_path"])
            chunk_complete = False
            while len(cycles) < max(0, config.max_cycles):
                cycle_index = len(cycles) + 1
                plan_summary = _run_batch_cycle(
                    batch_cycle_runner,
                    config,
                    chunk_id=current_chunk,
                    queue_path=queue_path,
                    dry_run=True,
                    execute_submit=False,
                    execute_poll=False,
                    run_bridge=False,
                )
                action = _choose_action(plan_summary)
                current_chunk_status = action
                if action == "advance_chunk":
                    chunk_complete = True
                    current_chunk_status = "complete_or_blocked_no_work"
                    break

                execute_summary: Mapping[str, Any] | None = None
                if config.dry_run:
                    action_summary = _dry_run_action_summary(plan_summary, action)
                elif action == "poll":
                    execute_summary = _run_batch_cycle(
                        batch_cycle_runner,
                        config,
                        chunk_id=current_chunk,
                        queue_path=queue_path,
                        dry_run=False,
                        execute_submit=False,
                        execute_poll=True,
                        run_bridge=True,
                    )
                    action_summary = _with_quality_summary(dict(execute_summary), current_chunk, config)
                elif action == "submit":
                    execute_summary = _run_batch_cycle(
                        batch_cycle_runner,
                        config,
                        chunk_id=current_chunk,
                        queue_path=queue_path,
                        dry_run=False,
                        execute_submit=True,
                        execute_poll=False,
                        run_bridge=False,
                    )
                    action_summary = dict(execute_summary)
                else:
                    action_summary = dict(plan_summary)

                cycle_record = _cycle_record(cycle_index, current_chunk, action, plan_summary, action_summary, mode)
                cycles.append(cycle_record)
                _accumulate_totals(totals, cycle_record)
                latest_paths = _latest_paths(current_chunk, config)
                state = _state_payload(config, started_at, stopped_reason or "running", current_chunk, current_chunk_status, cycles, totals, latest_paths)
                _write_json(config.state_out, state)
                _write_text(config.summary_out, render_auto_loop_summary(state))

                gate_counts = _quality_counts(action_summary)
                if gate_counts.get("submit_review_count", 0) > 0 and config.stop_on_submit_review:
                    stopped_reason = "submit_review_detected"
                    break
                if gate_counts.get("unknown_review_count", 0) > 0 and not config.allow_unknown_review:
                    stopped_reason = "unknown_review_detected"
                    break
                if _has_fatal_error(action_summary) and config.stop_on_error:
                    stopped_reason = "fatal_error"
                    break
                if action == "poll" and _has_pending_poll_work(action_summary) and not config.dry_run:
                    sleeper(max(0, config.sleep_seconds))
                if config.dry_run:
                    break
            if stopped_reason:
                break
            if len(cycles) >= max(0, config.max_cycles):
                stopped_reason = "max_cycles_reached"
                break
            if not chunk_complete:
                break
        if not stopped_reason:
            stopped_reason = "max_chunks_reached" if chunks else "no_more_chunk_files"
    except KeyboardInterrupt:
        stopped_reason = "user_interrupt"
    except Exception:
        stopped_reason = "fatal_error"
        if config.stop_on_error:
            state = _state_payload(config, started_at, stopped_reason, current_chunk, current_chunk_status, cycles, totals, latest_paths)
            _write_json(config.state_out, state)
            _write_text(config.summary_out, render_auto_loop_summary(state))
        raise

    state = _state_payload(config, started_at, stopped_reason, current_chunk, current_chunk_status, cycles, totals, latest_paths)
    _write_json(config.state_out, state)
    _write_text(config.summary_out, render_auto_loop_summary(state))
    if config.verbose:
        print(render_auto_loop_console_summary(state), flush=True)
    return state


def resolve_chunk_sequence(queue_dir: str | Path, start_chunk: str, max_chunks: int) -> list[dict[str, str]]:
    queue_root = Path(queue_dir)
    if max_chunks <= 0:
        return []
    start = normalize_chunk_id(start_chunk)
    start_number = _chunk_number(start)
    rows: list[dict[str, str]] = []
    for path in sorted(queue_root.glob("template_lab_balanced_chunk_*.jsonl")):
        chunk_id = _chunk_id_from_path(path)
        number = _chunk_number(chunk_id)
        if start_number is not None and number is not None and number < start_number:
            continue
        if start_number is None and chunk_id < start:
            continue
        rows.append({"chunk_id": chunk_id, "queue_path": str(path)})
        if len(rows) >= max_chunks:
            break
    return rows


def normalize_chunk_id(value: str) -> str:
    text = str(value).strip()
    if text.startswith("balanced_"):
        suffix = text.split("balanced_", 1)[1]
        return f"balanced_{suffix.zfill(4)}" if suffix.isdigit() else text
    return f"balanced_{text.zfill(4)}" if text.isdigit() else text


def render_auto_loop_summary(state: Mapping[str, Any]) -> str:
    latest = state.get("latest_report_paths") if isinstance(state.get("latest_report_paths"), Mapping) else {}
    assurance = state.get("assurance") if isinstance(state.get("assurance"), Mapping) else {}
    totals = state.get("totals") if isinstance(state.get("totals"), Mapping) else {}
    lines = [
        "# Template Lab Auto Loop Summary",
        "",
        f"- generated_at: {state.get('generated_at')}",
        f"- mode: {state.get('mode')}",
        f"- start chunk: {state.get('start_chunk')}",
        f"- chunks processed: {', '.join(state.get('chunks_processed') or [])}",
        f"- cycles run: {state.get('cycles_run')}",
        f"- current chunk: {state.get('current_chunk')}",
        f"- current chunk status: {state.get('current_chunk_status')}",
        f"- stopped reason: {state.get('stopped_reason')}",
        "",
        "## Counts",
        "",
        f"- submit attempts: {totals.get('submit_attempts', 0)}",
        f"- submit successes: {totals.get('submit_successes', 0)}",
        f"- poll attempts: {totals.get('poll_attempts', 0)}",
        f"- simulation successes: {totals.get('simulation_successes', 0)}",
        f"- quality_reject count: {totals.get('quality_reject_count', 0)}",
        f"- submit_review count: {totals.get('submit_review_count', 0)}",
        f"- retry_or_ignore count: {totals.get('retry_or_ignore_count', 0)}",
        f"- insufficient_data count: {totals.get('insufficient_data_count', 0)}",
        f"- unknown_review count: {totals.get('unknown_review_count', 0)}",
        "",
        "## Latest Reports",
        "",
        f"- bridge: {latest.get('bridge_summary', '')}",
        f"- quality: {latest.get('quality_summary', '')}",
        f"- feedback: {latest.get('feedback_summary', '')}",
        "",
        "## Next",
        "",
        f"- next recommended command: {state.get('next_recommended_command')}",
        "",
        "## Assurance",
        "",
        f"- Submit Alpha disabled: {str(assurance.get('submit_alpha_disabled')).lower()}",
        f"- DB written false: {str(not assurance.get('database_written')).lower()}",
        f"- GUI/Step4/Step5/Step6 unchanged: {str(assurance.get('protected_runtime_unchanged')).lower()}",
        f"- external API called by dry-run: {str(assurance.get('external_api_called_by_dry_run')).lower()}",
    ]
    return "\n".join(lines) + "\n"


def render_auto_loop_console_summary(state: Mapping[str, Any]) -> str:
    totals = state.get("totals") if isinstance(state.get("totals"), Mapping) else {}
    return "\n".join(
        [
            "[template-lab-auto-loop] Summary",
            f"mode: {state.get('mode')}",
            f"start_chunk: {state.get('start_chunk')}",
            f"current_chunk: {state.get('current_chunk')}",
            f"cycles_run: {state.get('cycles_run')}",
            f"stopped_reason: {state.get('stopped_reason')}",
            f"submit_attempts: {totals.get('submit_attempts', 0)}",
            f"poll_attempts: {totals.get('poll_attempts', 0)}",
            f"submit_review_count: {totals.get('submit_review_count', 0)}",
            f"unknown_review_count: {totals.get('unknown_review_count', 0)}",
            f"next_recommended_command: {state.get('next_recommended_command')}",
            "Submit Alpha: disabled",
            "DB written: false",
        ]
    )


def _run_batch_cycle(
    runner: BatchCycleRunner,
    config: AutoLoopConfig,
    *,
    chunk_id: str,
    queue_path: Path,
    dry_run: bool,
    execute_submit: bool,
    execute_poll: bool,
    run_bridge: bool,
) -> Mapping[str, Any]:
    return runner(
        chunk_id=chunk_id,
        queue=queue_path,
        existing_results_glob=config.existing_results_glob,
        results_dir=config.results_dir,
        reports_dir=config.reports_dir,
        max_items=5,
        max_submit=config.max_submit_per_cycle,
        max_poll=config.max_poll_per_cycle,
        dry_run=dry_run,
        execute_submit=execute_submit,
        execute_poll=execute_poll,
        run_bridge=run_bridge,
        allow_empty_bridge=False,
        wait_seconds=0,
        submit_cooldown_seconds=0,
        poll_once=True,
        poll_attempts=1,
        poll_max_seconds=30,
        long_poll=False,
        submit_timeout_seconds=60,
        continue_on_submit_timeout=False,
        retry_poll_failed=config.retry_poll_failed,
        verbose=config.verbose,
    )


def _choose_action(plan: Mapping[str, Any]) -> str:
    if _list(plan, "planned_poll_queue_ids") or _list(plan, "poll_candidates_queue_ids"):
        return "poll"
    if _list(plan, "planned_submit_queue_ids") or _list(plan, "next_eligible_submit_candidates"):
        return "submit"
    return "advance_chunk"


def _dry_run_action_summary(plan: Mapping[str, Any], action: str) -> dict[str, Any]:
    out = dict(plan)
    out["auto_loop_planned_action"] = action
    out["dry_run_no_execution"] = True
    return out


def _cycle_record(
    cycle_index: int,
    chunk_id: str,
    action: str,
    plan: Mapping[str, Any],
    summary: Mapping[str, Any],
    mode: str,
) -> dict[str, Any]:
    return {
        "cycle": cycle_index,
        "chunk_id": chunk_id,
        "mode": mode,
        "action": action,
        "planned_submit_queue_ids": _list(plan, "planned_submit_queue_ids") or _list(plan, "next_eligible_submit_candidates"),
        "planned_poll_queue_ids": _list(plan, "planned_poll_queue_ids") or _list(plan, "poll_candidates_queue_ids"),
        "poll_failed_blocked_queue_ids": _list(plan, "poll_failed_blocked_queue_ids"),
        "skipped_existing_success_queue_ids": _list(plan, "skipped_existing_success_queue_ids"),
        "submit_success_queue_ids": _list(summary, "submit_success_queue_ids"),
        "completed_successes": _int(summary.get("completed_successes")),
        "still_running": _int(summary.get("still_running")),
        "quality_counts": _quality_counts(summary),
        "bridge_status_distribution": _bridge_distribution(summary),
        "submit_alpha_performed": bool(summary.get("submit_alpha_performed")),
        "worldquant_api_called_by_orchestrator": bool(summary.get("worldquant_api_called_by_orchestrator")),
    }


def _quality_counts(summary: Mapping[str, Any]) -> dict[str, int]:
    bridge = summary.get("bridge_result") if isinstance(summary.get("bridge_result"), Mapping) else None
    quality = summary.get("quality_gate") if isinstance(summary.get("quality_gate"), Mapping) else None
    quality_summary = quality.get("summary") if isinstance(quality, Mapping) and isinstance(quality.get("summary"), Mapping) else None
    if quality_summary is None:
        bridge_result = summary.get("bridge") if isinstance(summary.get("bridge"), Mapping) else None
        quality_summary = bridge_result.get("quality_gate", {}).get("summary") if isinstance(bridge_result, Mapping) else None
    if quality_summary is None:
        quality_summary = summary.get("quality_gate_summary") if isinstance(summary.get("quality_gate_summary"), Mapping) else {}
    if not isinstance(quality_summary, Mapping):
        quality_summary = {}
    decisions = quality_summary.get("decision_distribution")
    if isinstance(decisions, Mapping):
        return {
            "quality_reject_count": _int(decisions.get("quality_reject")),
            "submit_review_count": _int(decisions.get("submit_review")),
            "retry_or_ignore_count": _int(decisions.get("retry_or_ignore")),
            "insufficient_data_count": _int(decisions.get("insufficient_data")),
            "unknown_review_count": _int(decisions.get("unknown_review")),
        }
    return {
        "quality_reject_count": _int(quality_summary.get("quality_reject_count")),
        "submit_review_count": _int(quality_summary.get("submit_review_count")),
        "retry_or_ignore_count": _int(quality_summary.get("retry_or_ignore_count")),
        "insufficient_data_count": _int(quality_summary.get("insufficient_data_count")),
        "unknown_review_count": _int(quality_summary.get("unknown_review_count")),
    }


def _with_quality_summary(summary: dict[str, Any], chunk_id: str, config: AutoLoopConfig) -> dict[str, Any]:
    quality_path = config.results_dir / f"template_lab_quality_gate_results_chunk_{chunk_id}_p5h.jsonl"
    decisions = _load_jsonl(quality_path)
    if decisions:
        counts: dict[str, int] = {}
        for row in decisions:
            decision = str(row.get("gate_decision") or "")
            if decision:
                counts[decision] = counts.get(decision, 0) + 1
        summary["quality_gate_summary"] = {
            "decision_distribution": counts,
            "quality_reject_count": counts.get("quality_reject", 0),
            "submit_review_count": counts.get("submit_review", 0),
            "retry_or_ignore_count": counts.get("retry_or_ignore", 0),
            "insufficient_data_count": counts.get("insufficient_data", 0),
            "unknown_review_count": counts.get("unknown_review", 0),
            "source_file": str(quality_path),
        }
    return summary


def _bridge_distribution(summary: Mapping[str, Any]) -> dict[str, int]:
    bridge = summary.get("bridge") if isinstance(summary.get("bridge"), Mapping) else {}
    bridge_summary = bridge.get("summary") if isinstance(bridge.get("summary"), Mapping) else {}
    distribution = bridge_summary.get("bridge_status_distribution")
    if isinstance(distribution, Mapping):
        return {str(key): _int(value) for key, value in distribution.items()}
    return {}


def _accumulate_totals(totals: dict[str, int], cycle: Mapping[str, Any]) -> None:
    action = str(cycle.get("action") or "")
    if action == "submit":
        totals["submit_attempts"] += len(cycle.get("planned_submit_queue_ids") or [])
        totals["submit_successes"] += len(cycle.get("submit_success_queue_ids") or [])
    if action == "poll":
        totals["poll_attempts"] += len(cycle.get("planned_poll_queue_ids") or [])
    totals["simulation_successes"] += _int(cycle.get("completed_successes"))
    quality = cycle.get("quality_counts") if isinstance(cycle.get("quality_counts"), Mapping) else {}
    for key in ("quality_reject_count", "submit_review_count", "retry_or_ignore_count", "insufficient_data_count", "unknown_review_count"):
        totals[key] += _int(quality.get(key))


def _state_payload(
    config: AutoLoopConfig,
    started_at: str,
    stopped_reason: str,
    current_chunk: str,
    current_chunk_status: str,
    cycles: Sequence[Mapping[str, Any]],
    totals: Mapping[str, int],
    latest_paths: Mapping[str, str],
) -> dict[str, Any]:
    chunks_processed = []
    for cycle in cycles:
        chunk = str(cycle.get("chunk_id") or "")
        if chunk and chunk not in chunks_processed:
            chunks_processed.append(chunk)
    state = {
        "schema_version": "1.0",
        "generated_at": _utc_now(),
        "started_at": started_at,
        "mode": "dry_run" if config.dry_run else "execute",
        "start_chunk": normalize_chunk_id(config.start_chunk),
        "chunks_processed": chunks_processed,
        "cycles_run": len(cycles),
        "current_chunk": current_chunk,
        "current_chunk_status": current_chunk_status,
        "stopped_reason": stopped_reason,
        "totals": dict(totals),
        "cycles": [dict(cycle) for cycle in cycles],
        "latest_report_paths": dict(latest_paths),
        "next_recommended_command": _next_recommended_command(config, current_chunk, current_chunk_status),
        "config": _jsonable_config(config),
        "assurance": {
            "submit_alpha_disabled": True,
            "submit_alpha_performed": False,
            "database_written": False,
            "protected_runtime_unchanged": True,
            "external_api_called_by_dry_run": False if config.dry_run else None,
            "credentials_accessed": False,
        },
    }
    return state


def _next_recommended_command(config: AutoLoopConfig, current_chunk: str, current_chunk_status: str) -> str:
    base = (
        "python generation_two\\tools\\run_template_lab_auto_loop.py "
        f"--queue-dir {config.queue_dir} --start-chunk {current_chunk or normalize_chunk_id(config.start_chunk)} "
        f"--max-chunks {config.max_chunks} --max-cycles {config.max_cycles} "
        f"--max-submit-per-cycle {config.max_submit_per_cycle} --max-poll-per-cycle {config.max_poll_per_cycle} "
        f"--sleep-seconds {config.sleep_seconds} --stop-on-submit-review"
    )
    if config.retry_poll_failed:
        base += " --retry-poll-failed"
    if current_chunk_status == "poll":
        return base + " --execute --verbose"
    return base + " --dry-run --verbose"


def _latest_paths(chunk_id: str, config: AutoLoopConfig) -> dict[str, str]:
    return {
        "bridge_summary": str(config.reports_dir / f"template_lab_result_bridge_summary_chunk_{chunk_id}_p5h.md"),
        "quality_summary": str(config.reports_dir / f"template_lab_quality_gate_summary_chunk_{chunk_id}_p5h.md"),
        "feedback_summary": str(config.reports_dir / f"template_lab_template_feedback_summary_chunk_{chunk_id}_p5h.md"),
        "poll_results": str(config.results_dir / f"template_lab_poll_only_results_chunk_{chunk_id}_p5h.jsonl"),
        "submit_results": str(config.results_dir / f"template_lab_submit_only_results_chunk_{chunk_id}_p5h.jsonl"),
    }


def _empty_latest_paths() -> dict[str, str]:
    return {"bridge_summary": "", "quality_summary": "", "feedback_summary": "", "poll_results": "", "submit_results": ""}


def _empty_totals() -> dict[str, int]:
    return {
        "submit_attempts": 0,
        "submit_successes": 0,
        "poll_attempts": 0,
        "simulation_successes": 0,
        "quality_reject_count": 0,
        "submit_review_count": 0,
        "retry_or_ignore_count": 0,
        "insufficient_data_count": 0,
        "unknown_review_count": 0,
    }


def _has_pending_poll_work(summary: Mapping[str, Any]) -> bool:
    return bool(_list(summary, "planned_poll_queue_ids") or _list(summary, "poll_candidates_queue_ids") or _int(summary.get("still_running")))


def _has_fatal_error(summary: Mapping[str, Any]) -> bool:
    return bool(summary.get("fatal_error") or summary.get("exception"))


def _chunk_id_from_path(path: Path) -> str:
    name = path.stem
    return normalize_chunk_id(name.replace("template_lab_balanced_chunk_", ""))


def _chunk_number(chunk_id: str) -> int | None:
    suffix = normalize_chunk_id(chunk_id).split("_")[-1]
    try:
        return int(suffix)
    except ValueError:
        return None


def _list(row: Mapping[str, Any], key: str) -> list[str]:
    values = row.get(key)
    if not isinstance(values, list):
        return []
    return [str(value) for value in values if str(value)]


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _jsonable_config(config: AutoLoopConfig) -> dict[str, Any]:
    payload = asdict(config)
    return {key: str(value) if isinstance(value, Path) else value for key, value in payload.items()}


def _ensure_safe_env_defaults() -> None:
    os.environ.setdefault("WQ_SIM_MAX_WORKERS", "1")
    os.environ.setdefault("WQ_BRAIN_MAX_CONCURRENT", "1")


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists() or not source.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(target)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
