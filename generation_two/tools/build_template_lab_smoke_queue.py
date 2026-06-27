"""Build a low-cost Template Lab smoke queue from the sidecar simulation queue."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_smoke_selector import (
    expensive_excluded_examples,
    load_queue,
    render_smoke_summary,
    select_smoke_candidates,
    split_smoke_queue,
    write_smoke_queue,
)


DEFAULT_QUEUE = ROOT / "generation_two" / "memory" / "template_lab_simulation_queue.jsonl"
DEFAULT_OUT_QUEUE = ROOT / "generation_two" / "memory" / "template_lab_smoke_queue.jsonl"
DEFAULT_OUT_CHUNKS = ROOT / "generation_two" / "memory" / "template_lab_smoke_chunks"
DEFAULT_SUMMARY = ROOT / "generation_two" / "reports" / "template_lab_smoke_queue_summary.md"


def build_outputs(
    *,
    queue: str | Path = DEFAULT_QUEUE,
    out_queue: str | Path = DEFAULT_OUT_QUEUE,
    out_chunks_dir: str | Path = DEFAULT_OUT_CHUNKS,
    summary_out: str | Path = DEFAULT_SUMMARY,
    max_items: int = 20,
    chunk_size: int = 5,
    seed: int = 42,
    dry_run: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    rows = load_queue(queue)
    selected = select_smoke_candidates(rows, max_items=max_items, seed=seed)
    chunks = split_smoke_queue(selected, chunk_size=chunk_size)
    expensive = expensive_excluded_examples(rows, selected)
    summary_text = render_smoke_summary(
        input_count=len(rows),
        selected=selected,
        chunks=chunks,
        expensive_excluded=expensive,
        out_queue=out_queue,
        out_chunks_dir=out_chunks_dir,
        dry_run=dry_run,
    )
    write_smoke_queue(
        rows=selected,
        chunks=chunks,
        out_queue=out_queue,
        out_chunks_dir=out_chunks_dir,
        summary_out=summary_out,
        summary_text=summary_text,
        dry_run=dry_run,
    )
    if verbose:
        print(f"Input queue rows: {len(rows)}")
        print(f"Selected smoke rows: {len(selected)}")
        print(f"Chunk count: {len(chunks)}")
    return {"rows": rows, "selected": selected, "chunks": chunks, "expensive_excluded": expensive, "summary_text": summary_text}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Template Lab smoke queue.")
    parser.add_argument("--queue", default=str(DEFAULT_QUEUE))
    parser.add_argument("--out-queue", default=str(DEFAULT_OUT_QUEUE))
    parser.add_argument("--out-chunks-dir", default=str(DEFAULT_OUT_CHUNKS))
    parser.add_argument("--summary-out", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--max-items", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = build_outputs(
        queue=args.queue,
        out_queue=args.out_queue,
        out_chunks_dir=args.out_chunks_dir,
        summary_out=args.summary_out,
        max_items=args.max_items,
        chunk_size=args.chunk_size,
        seed=args.seed,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )
    print(f"Template Lab smoke queue mode: {'dry-run' if args.dry_run else 'write'}")
    print(f"Input queue rows: {len(result['rows'])}")
    print(f"Selected smoke rows: {len(result['selected'])}")
    print(f"Chunk count: {len(result['chunks'])}")
    print("WorldQuant API calls: none")
    print("Submit Alpha: not performed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
