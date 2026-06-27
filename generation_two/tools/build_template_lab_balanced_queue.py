"""Build a balanced Template Lab simulation queue.

This sidecar selects local Template Lab candidates for balanced simulation
priority. It does not call WorldQuant APIs, access credentials, write
databases, or automate Submit Alpha.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_balanced_selector import (  # noqa: E402
    build_balanced_queue,
    build_evidence,
    load_jsonl,
    merge_candidate_sources,
    render_balanced_summary,
    write_balanced_outputs,
)


DEFAULT_QUEUE = ROOT / "generation_two" / "memory" / "template_lab_simulation_queue.jsonl"
DEFAULT_CANDIDATE_POOL = ROOT / "generation_two" / "memory" / "template_lab_candidate_pool.jsonl"
DEFAULT_SCORECARD = ROOT / "generation_two" / "memory" / "template_lab_template_scorecard.jsonl"
DEFAULT_QUALITY_RESULTS = ROOT / "generation_two" / "memory" / "template_lab_quality_gate_results.jsonl"
DEFAULT_STATE = ROOT / "generation_two" / "memory" / "template_lab_simulation_state.jsonl"
DEFAULT_OUT_QUEUE = ROOT / "generation_two" / "memory" / "template_lab_balanced_queue.jsonl"
DEFAULT_OUT_CHUNKS = ROOT / "generation_two" / "memory" / "template_lab_balanced_chunks"
DEFAULT_SUMMARY = ROOT / "generation_two" / "reports" / "template_lab_balanced_queue_summary.md"


def build_outputs(
    *,
    queue: str | Path = DEFAULT_QUEUE,
    candidate_pool: str | Path = DEFAULT_CANDIDATE_POOL,
    scorecard: str | Path = DEFAULT_SCORECARD,
    quality_results: str | Path = DEFAULT_QUALITY_RESULTS,
    state: str | Path = DEFAULT_STATE,
    out_queue: str | Path = DEFAULT_OUT_QUEUE,
    out_chunks_dir: str | Path = DEFAULT_OUT_CHUNKS,
    summary_out: str | Path = DEFAULT_SUMMARY,
    max_items: int = 50,
    chunk_size: int = 5,
    seed: int = 42,
    min_price_volume_share: float = 0.10,
    max_price_volume_share: float = 0.25,
    min_non_price_volume_share: float = 0.50,
    max_per_template: int = 3,
    max_per_theme: int = 8,
    max_per_field_family: int = 8,
    max_per_field: int = 4,
    max_per_operator_pattern: int = 6,
    max_near_duplicates_per_bucket: int = 2,
    dry_run: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    queue_rows = load_jsonl(queue)
    candidate_rows = load_jsonl(candidate_pool)
    rows = merge_candidate_sources(queue_rows, candidate_rows)
    evidence = build_evidence(
        quality_results=load_jsonl(quality_results),
        state_records=load_jsonl(state),
        scorecard_rows=load_jsonl(scorecard),
    )
    built = build_balanced_queue(
        rows=rows,
        evidence=evidence,
        max_items=max_items,
        chunk_size=chunk_size,
        seed=seed,
        min_price_volume_share=min_price_volume_share,
        max_price_volume_share=max_price_volume_share,
        min_non_price_volume_share=min_non_price_volume_share,
        max_per_template=max_per_template,
        max_per_theme=max_per_theme,
        max_per_field_family=max_per_field_family,
        max_per_field=max_per_field,
        max_per_operator_pattern=max_per_operator_pattern,
        max_near_duplicates_per_bucket=max_near_duplicates_per_bucket,
    )
    summary_text = render_balanced_summary(
        input_count=len(rows),
        selected=built["selected"],
        chunks=built["chunks"],
        cheap_low_value_excluded=built["cheap_low_value_excluded"],
        expensive_excluded=built["expensive_excluded"],
        exact_duplicates_removed=built["exact_duplicates_removed"],
        near_duplicate_skipped=built["near_duplicate_skipped"],
        preflight=built["preflight"],
        evidence=evidence,
        out_queue=out_queue,
        out_chunks_dir=out_chunks_dir,
        dry_run=dry_run,
    )
    write_balanced_outputs(
        selected=built["selected"],
        chunks=built["chunks"],
        out_queue=out_queue,
        out_chunks_dir=out_chunks_dir,
        summary_out=summary_out,
        summary_text=summary_text,
        dry_run=dry_run,
    )
    result = {
        "rows": rows,
        "selected": built["selected"],
        "chunks": built["chunks"],
        "cheap_low_value_excluded": built["cheap_low_value_excluded"],
        "expensive_excluded": built["expensive_excluded"],
        "exact_duplicates_removed": built["exact_duplicates_removed"],
        "near_duplicate_skipped": built["near_duplicate_skipped"],
        "preflight": built["preflight"],
        "evidence": evidence,
        "summary_text": summary_text,
    }
    if verbose:
        print(f"Input rows: {len(rows)}")
        print(f"Selected balanced rows: {len(built['selected'])}")
        print(f"Chunk count: {len(built['chunks'])}")
        print(f"Economic theme distribution: {dict(Counter(row.get('economic_theme') for row in built['selected']))}")
        price_count = sum(1 for row in built["selected"] if row.get("field_family") == "price_volume")
        price_share = price_count / len(built["selected"]) if built["selected"] else 0.0
        print(f"Price-volume share: {price_share:.3f}")
        print(f"Exact duplicates removed: {len(built['exact_duplicates_removed'])}")
        print(f"Near duplicates skipped: {len(built['near_duplicate_skipped'])}")
        print(f"Preflight status: {built['preflight']['recommended_action']}")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Template Lab balanced queue.")
    parser.add_argument("--queue", default=str(DEFAULT_QUEUE))
    parser.add_argument("--candidate-pool", default=str(DEFAULT_CANDIDATE_POOL))
    parser.add_argument("--scorecard", default=str(DEFAULT_SCORECARD))
    parser.add_argument("--quality-results", default=str(DEFAULT_QUALITY_RESULTS))
    parser.add_argument("--state", default=str(DEFAULT_STATE))
    parser.add_argument("--out-queue", default=str(DEFAULT_OUT_QUEUE))
    parser.add_argument("--out-chunks-dir", default=str(DEFAULT_OUT_CHUNKS))
    parser.add_argument("--summary-out", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--max-items", type=int, default=50)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-price-volume-share", type=float, default=0.10)
    parser.add_argument("--max-price-volume-share", type=float, default=0.25)
    parser.add_argument("--min-non-price-volume-share", type=float, default=0.50)
    parser.add_argument("--max-per-template", type=int, default=3)
    parser.add_argument("--max-per-theme", type=int, default=8)
    parser.add_argument("--max-per-field-family", type=int, default=8)
    parser.add_argument("--max-per-field", type=int, default=4)
    parser.add_argument("--max-per-operator-pattern", type=int, default=6)
    parser.add_argument("--max-near-duplicates-per-bucket", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = build_outputs(
        queue=args.queue,
        candidate_pool=args.candidate_pool,
        scorecard=args.scorecard,
        quality_results=args.quality_results,
        state=args.state,
        out_queue=args.out_queue,
        out_chunks_dir=args.out_chunks_dir,
        summary_out=args.summary_out,
        max_items=args.max_items,
        chunk_size=args.chunk_size,
        seed=args.seed,
        min_price_volume_share=args.min_price_volume_share,
        max_price_volume_share=args.max_price_volume_share,
        min_non_price_volume_share=args.min_non_price_volume_share,
        max_per_template=args.max_per_template,
        max_per_theme=args.max_per_theme,
        max_per_field_family=args.max_per_field_family,
        max_per_field=args.max_per_field,
        max_per_operator_pattern=args.max_per_operator_pattern,
        max_near_duplicates_per_bucket=args.max_near_duplicates_per_bucket,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )
    print(f"Template Lab balanced queue mode: {'dry-run' if args.dry_run else 'write'}")
    print(f"Input rows: {len(result['rows'])}")
    print(f"Selected balanced rows: {len(result['selected'])}")
    print(f"Chunk count: {len(result['chunks'])}")
    print(f"Exact duplicates removed: {len(result['exact_duplicates_removed'])}")
    print(f"Near duplicates skipped: {len(result['near_duplicate_skipped'])}")
    print(f"Preflight status: {result['preflight']['recommended_action']}")
    print("WorldQuant API calls: none")
    print("Submit Alpha: not performed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
