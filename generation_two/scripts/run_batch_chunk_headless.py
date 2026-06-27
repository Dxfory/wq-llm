"""Headless batch chunk runner for generation_two simulate-only queues.

This script deliberately avoids the GUI stack. It does not import tkinter and
does not start generation_two/gui/run_gui.py. In execute mode it delegates to
the existing controlled simulation runner, which simulates only and never calls
Submit Alpha.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence


ROOT = Path(__file__).resolve().parents[2]


def _load_tool_module(module_name: str) -> Any:
    module_path = ROOT / "generation_two" / "tools" / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"_headless_{module_name}", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load tool module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CONTROLLED_RUNNER = _load_tool_module("run_controlled_simulation_queue")
render_markdown_summary = CONTROLLED_RUNNER.render_markdown_summary
run_controlled_simulation_queue = CONTROLLED_RUNNER.run_controlled_simulation_queue
write_jsonl = CONTROLLED_RUNNER.write_jsonl


DEFAULT_CHUNK_DIR = ROOT / "generation_two" / "memory" / "batch_simulation_chunks"
DEFAULT_RESULTS_DIR = ROOT / "generation_two" / "memory" / "batch_simulation_results"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run one batch simulation queue chunk headlessly.")
    parser.add_argument("chunk_id", nargs="?", default=None, help="Chunk id such as 0001.")
    parser.add_argument("--dry-run", action="store_true", help="Plan the chunk without WorldQuant API calls.")
    parser.add_argument("--execute", action="store_true", help="Explicitly run real WorldQuant simulations.")
    parser.add_argument("--max-items", type=int, default=None, help="Optional per-run item limit.")
    parser.add_argument("--chunk-dir", default=str(DEFAULT_CHUNK_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    args = parser.parse_args(argv)

    if args.dry_run and args.execute:
        print("[ERROR] Use either --dry-run or --execute, not both.", file=sys.stderr)
        return 2

    chunk_id = normalize_chunk_id(args.chunk_id or os.environ.get("WQ_CHUNK_ID") or os.environ.get("WQ_BATCH_CHUNK") or "0001")
    chunk_dir = Path(args.chunk_dir)
    results_dir = Path(args.results_dir)
    queue_path = chunk_dir / f"batch_simulation_queue_chunk_{chunk_id}.jsonl"
    if not queue_path.exists():
        print(f"[ERROR] Missing queue file: {queue_path}", file=sys.stderr)
        return 2

    explicit_mode = bool(args.dry_run or args.execute)
    execute = bool(args.execute)
    if not explicit_mode:
        print("[INFO] No mode specified; defaulting to --dry-run. Use --execute for real WorldQuant simulation calls.", flush=True)
    queue_rows = read_jsonl(queue_path)
    max_items = args.max_items if args.max_items is not None else len(queue_rows)
    results_dir.mkdir(parents=True, exist_ok=True)

    policy_path = results_dir / f"batch_simulation_policy_chunk_{chunk_id}.json"
    out_path = results_dir / f"batch_simulation_results_chunk_{chunk_id}.jsonl"
    summary_path = results_dir / f"batch_simulation_summary_chunk_{chunk_id}.md"
    log_path = results_dir / f"batch_simulation_run_chunk_{chunk_id}.log"

    policy = build_policy(row_count=len(queue_rows), max_items=max_items)
    write_json(policy_path, policy)

    print_header(
        chunk_id=chunk_id,
        queue_path=queue_path,
        out_path=out_path,
        summary_path=summary_path,
        execute=execute,
        policy=policy,
    )

    results, summary = run_controlled_simulation_queue(
        queue_path=queue_path,
        policy_path=policy_path,
        max_items=max_items,
        execute=execute,
    )
    enriched_results = enrich_results(results, queue_rows)
    write_jsonl(out_path, enriched_results)
    write_text(summary_path, render_batch_summary(summary, chunk_id, queue_path, out_path))

    timeout_count = count_timeouts(enriched_results)
    completed_count = int(summary.get("succeeded", 0) if execute else summary.get("planned", 0))
    failed_count = int(summary.get("failed", 0))
    log_text = render_log(
        chunk_id=chunk_id,
        queue_path=queue_path,
        out_path=out_path,
        summary_path=summary_path,
        policy_path=policy_path,
        summary=summary,
        completed_count=completed_count,
        failed_count=failed_count,
        timeout_count=timeout_count,
        execute=execute,
    )
    write_text(log_path, log_text)

    print("============================================================", flush=True)
    print("Headless batch chunk finished", flush=True)
    print(f"Chunk id: {chunk_id}", flush=True)
    print(f"Output path: {out_path}", flush=True)
    print(f"Completed count: {completed_count}", flush=True)
    print(f"Failed count: {failed_count}", flush=True)
    print(f"Timeout count: {timeout_count}", flush=True)
    print(f"Skipped count: {summary.get('skipped', 0)}", flush=True)
    print(f"Log path: {log_path}", flush=True)
    print("Submit Alpha: disabled", flush=True)
    print("============================================================", flush=True)

    if execute and summary.get("safety_refusals"):
        return 2
    if execute and failed_count:
        return 1
    return 0


def normalize_chunk_id(value: str) -> str:
    text = str(value).strip()
    if not text:
        return "0001"
    if text.isdigit():
        return text.zfill(4)
    return text


def build_policy(*, row_count: int, max_items: Optional[int]) -> Dict[str, Any]:
    max_workers = min_positive_env(["WQ_SIM_MAX_WORKERS", "WQ_BRAIN_MAX_CONCURRENT"], default=2)
    requested_items = row_count if max_items is None else max(0, int(max_items))
    return {
        "policy_status": "controlled_simulation",
        "auto_submit_allowed": False,
        "max_concurrent_simulations": min(max_workers, 2),
        "max_batch_size": min(max(0, requested_items), 10),
        "cooldown_seconds_between_runs": int(os.environ.get("WQ_BATCH_COOLDOWN_SECONDS", "0") or 0),
        "stop_on_error_count": int(os.environ.get("WQ_STOP_ON_ERROR_COUNT", "3") or 3),
        "stop_on_invalid_field": True,
        "stop_on_rate_limit": True,
        "source": "run_batch_chunk_headless",
    }


def min_positive_env(names: Sequence[str], *, default: int) -> int:
    values: List[int] = []
    for name in names:
        value = os.environ.get(name)
        if value in (None, ""):
            continue
        try:
            parsed = int(value)
        except ValueError:
            continue
        if parsed > 0:
            values.append(parsed)
    return min(values) if values else default


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if isinstance(item, dict):
            records.append(item)
    return records


def write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def enrich_results(results: Sequence[Dict[str, Any]], queue_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_queue_id = {str(row.get("queue_id") or ""): row for row in queue_rows}
    enriched: List[Dict[str, Any]] = []
    for result in results:
        row = by_queue_id.get(str(result.get("queue_id") or ""), {})
        enriched.append(
            {
                **result,
                "candidate_id": row.get("candidate_id") or result.get("candidate_id") or "",
                "expression_family": row.get("expression_family") or result.get("expression_family") or "",
                "parameter_signature": row.get("parameter_signature") or result.get("parameter_signature") or "",
                "field": row.get("field") or "",
                "field_family": row.get("field_family") or "",
                "settings": row.get("settings") if isinstance(row.get("settings"), dict) else {},
                "auto_submit_allowed": False,
                "submitted_alpha": False,
            }
        )
    return enriched


def count_timeouts(results: Sequence[Dict[str, Any]]) -> int:
    count = 0
    for result in results:
        text = " ".join(
            [
                str(result.get("simulation_status") or ""),
                str(result.get("error_message") or ""),
                json.dumps(result.get("raw_result_summary") or {}, sort_keys=True),
            ]
        ).lower()
        if "timeout" in text or "timed out" in text:
            count += 1
    return count


def render_batch_summary(summary: Dict[str, Any], chunk_id: str, queue_path: Path, out_path: Path) -> str:
    base = render_markdown_summary(summary)
    extra = [
        "",
        "## Batch Chunk",
        "",
        f"- chunk_id: {chunk_id}",
        f"- queue_path: {queue_path}",
        f"- output_path: {out_path}",
        "- GUI/tkinter: not used",
        "- Submit Alpha: disabled",
        "",
    ]
    return base.rstrip() + "\n" + "\n".join(extra)


def render_log(
    *,
    chunk_id: str,
    queue_path: Path,
    out_path: Path,
    summary_path: Path,
    policy_path: Path,
    summary: Dict[str, Any],
    completed_count: int,
    failed_count: int,
    timeout_count: int,
    execute: bool,
) -> str:
    lines = [
        "WorldQuant generation_two headless batch chunk",
        f"generated_at={datetime.now(timezone.utc).isoformat()}",
        f"root={ROOT}",
        f"chunk_id={chunk_id}",
        f"queue_path={queue_path}",
        f"output_path={out_path}",
        f"summary_path={summary_path}",
        f"policy_path={policy_path}",
        f"mode={'execute' if execute else 'dry_run'}",
        f"explicit_execute_required=true",
        f"completed_count={completed_count}",
        f"failed_count={failed_count}",
        f"timeout_count={timeout_count}",
        f"skipped_count={summary.get('skipped', 0)}",
        "submit_alpha=disabled",
        "gui_tkinter=not_used",
        "",
    ]
    return "\n".join(lines)


def print_header(
    *,
    chunk_id: str,
    queue_path: Path,
    out_path: Path,
    summary_path: Path,
    execute: bool,
    policy: Dict[str, Any],
) -> None:
    print("============================================================", flush=True)
    print("WorldQuant generation_two headless batch chunk", flush=True)
    print(f"Time: {datetime.now(timezone.utc).isoformat()}", flush=True)
    print(f"Root: {ROOT}", flush=True)
    print(f"Chunk id: {chunk_id}", flush=True)
    print(f"Queue path: {queue_path}", flush=True)
    print(f"Output path: {out_path}", flush=True)
    print(f"Summary path: {summary_path}", flush=True)
    print(f"Mode: {'execute' if execute else 'dry_run'}", flush=True)
    print(f"WQ_BATCH_CHUNK={os.environ.get('WQ_BATCH_CHUNK', '')}", flush=True)
    print(f"WQ_CHUNK_ID={os.environ.get('WQ_CHUNK_ID', '')}", flush=True)
    for name in [
        "WQ_SIM_MAX_WORKERS",
        "WQ_BRAIN_MAX_CONCURRENT",
        "WQ_SIM_POLL_INTERVAL",
        "WQ_SIM_MAX_RUNTIME_SECONDS",
        "WQ_SIM_STALE_PROGRESS_SECONDS",
        "WQ_SIM_PROGRESS_WARNING_EVERY",
        "WQ_HTTP_TIMEOUT_SECONDS",
    ]:
        print(f"{name}={os.environ.get(name, '')}", flush=True)
    print(f"Effective max_batch_size: {policy['max_batch_size']}", flush=True)
    print(f"Effective max_concurrent_simulations: {policy['max_concurrent_simulations']}", flush=True)
    print("Submit Alpha: disabled", flush=True)
    print("GUI/tkinter: not used", flush=True)
    print("============================================================", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
