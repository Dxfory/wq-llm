"""Build P4 Template Lab simulation funnel sidecar artifacts.

This tool validates Template Lab candidates and writes simulation queue/chunk
files only. It does not call WorldQuant APIs, run simulations, access
credentials, write databases, or automate Submit Alpha.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_simulation_funnel import (
    build_policy,
    build_template_lab_simulation_queue,
    finalize_report,
    load_template_lab_candidates,
    render_funnel_summary,
    split_template_lab_simulation_queue,
    write_template_lab_funnel_outputs,
)


DEFAULT_CANDIDATES = ROOT / "generation_two" / "memory" / "template_lab_candidate_pool.jsonl"
DEFAULT_OUT_QUEUE = ROOT / "generation_two" / "memory" / "template_lab_simulation_queue.jsonl"
DEFAULT_OUT_CHUNKS_DIR = ROOT / "generation_two" / "memory" / "template_lab_simulation_chunks"
DEFAULT_POLICY_OUT = ROOT / "generation_two" / "memory" / "template_lab_controlled_simulation_policy.json"
DEFAULT_SUMMARY_OUT = ROOT / "generation_two" / "reports" / "template_lab_simulation_funnel_summary.md"


def build_outputs(
    *,
    candidates: str | Path = DEFAULT_CANDIDATES,
    out_queue: str | Path = DEFAULT_OUT_QUEUE,
    out_chunks_dir: str | Path = DEFAULT_OUT_CHUNKS_DIR,
    policy_out: str | Path = DEFAULT_POLICY_OUT,
    summary_out: str | Path = DEFAULT_SUMMARY_OUT,
    chunk_size: int = 5,
    max_items: int = 500,
    seed: int = 42,
    dry_run: bool = False,
    verbose: bool = False,
    strict_placeholders: bool = False,
    allow_warnings: bool = True,
) -> dict[str, Any]:
    candidate_rows = load_template_lab_candidates(candidates, max_items=max_items)
    queue_result = build_template_lab_simulation_queue(
        candidate_rows,
        strict_placeholders=strict_placeholders,
        allow_warnings=allow_warnings,
        seed=seed,
    )
    chunks = split_template_lab_simulation_queue(queue_result["queue"], chunk_size=chunk_size)
    report = finalize_report(queue_result["report"], chunk_count=len(chunks))
    summary_text = render_funnel_summary(
        report,
        queue_path=out_queue,
        chunks_dir=out_chunks_dir,
        summary_path=summary_out,
        dry_run=dry_run,
        chunk_size=chunk_size,
    )
    policy = build_policy(max_batch_size=min(chunk_size, 10))
    if not dry_run:
        write_template_lab_funnel_outputs(
            queue=queue_result["queue"],
            chunks=chunks,
            queue_path=out_queue,
            chunks_dir=out_chunks_dir,
            summary_path=summary_out,
            summary_text=summary_text,
            dry_run=False,
        )
        _write_json_atomic(Path(policy_out), policy)
    if verbose:
        print(f"Candidates read: {report.total_candidates_read}")
        print(f"Accepted: {report.accepted_count}")
        print(f"Rejected: {report.rejected_count}")
        print(f"Warnings: {report.warning_count}")
        print(f"Chunks: {report.chunk_count}")
    return {
        "queue": queue_result["queue"],
        "chunks": chunks,
        "rejected": queue_result["rejected"],
        "warnings": queue_result["warnings"],
        "report": report,
        "summary_text": summary_text,
        "policy": policy,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Template Lab simulation funnel sidecar queue/chunks.")
    parser.add_argument("--candidates", default=str(DEFAULT_CANDIDATES))
    parser.add_argument("--out-queue", default=str(DEFAULT_OUT_QUEUE))
    parser.add_argument("--out-chunks-dir", default=str(DEFAULT_OUT_CHUNKS_DIR))
    parser.add_argument("--policy-out", default=str(DEFAULT_POLICY_OUT))
    parser.add_argument("--summary-out", default=str(DEFAULT_SUMMARY_OUT))
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--max-items", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--strict-placeholders", action="store_true")
    parser.add_argument("--allow-warnings", action="store_true", default=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = build_outputs(
        candidates=args.candidates,
        out_queue=args.out_queue,
        out_chunks_dir=args.out_chunks_dir,
        policy_out=args.policy_out,
        summary_out=args.summary_out,
        chunk_size=args.chunk_size,
        max_items=args.max_items,
        seed=args.seed,
        dry_run=args.dry_run,
        verbose=args.verbose,
        strict_placeholders=args.strict_placeholders,
        allow_warnings=args.allow_warnings,
    )
    report = result["report"]
    print(f"Template Lab simulation funnel mode: {'dry-run' if args.dry_run else 'write'}")
    print(f"Candidates read: {report.total_candidates_read}")
    print(f"Accepted: {report.accepted_count}")
    print(f"Rejected: {report.rejected_count}")
    print(f"Warnings: {report.warning_count}")
    print(f"Dedup skipped: {report.dedup_skipped_count}")
    print(f"Chunks: {report.chunk_count}")
    print("WorldQuant API calls: none")
    print("Submit Alpha: not performed")
    return 0


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8")
    os.replace(tmp, path)


if __name__ == "__main__":
    sys.exit(main())
