"""CLI for planning diverse A-B parent pairs from elite seed records."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Optional, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
DEFAULT_ELITE_POOL = str(ROOT / "generation_two" / "memory" / "elite_seed_pool.jsonl")
DEFAULT_FAMILY_MEMORY = str(ROOT / "generation_two" / "memory" / "family_memory.jsonl")
DEFAULT_OUT = str(ROOT / "generation_two" / "memory" / "ab_pair_plan.jsonl")


def _load_sidecar_module(name: str):
    path = CORE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_sampler = _load_sidecar_module("ab_parent_sampler")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Plan A-B parent seed pairs without generating expressions.")
    parser.add_argument("--elite-pool", default=DEFAULT_ELITE_POOL, help="Input elite seed JSONL path")
    parser.add_argument("--family-memory", default=DEFAULT_FAMILY_MEMORY, help="Input family memory JSONL path")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output A-B pair plan JSONL path")
    parser.add_argument("--max-pairs", type=int, default=50, help="Maximum pair records to write")
    parser.add_argument("--max-parent-use", type=int, default=3, help="Maximum times any parent can be reused")
    parser.add_argument("--min-a-score", type=float, default=None, help="Optional minimum strength for A candidates")
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic sampling seed")
    parser.add_argument("--json", action="store_true", help="Print machine-readable summary")
    args = parser.parse_args(argv)

    seeds, seed_stats = _sampler.load_seed_pool(args.elite_pool)
    family_memory, family_stats = _sampler.load_family_memory(args.family_memory)
    pairs, pair_stats = _sampler.sample_ab_pairs(
        seeds,
        family_memory=family_memory,
        max_pairs=args.max_pairs,
        max_parent_use=args.max_parent_use,
        min_a_score=args.min_a_score,
        seed=args.seed,
    )
    out_path = _sampler.write_jsonl(args.out, pairs)
    summary = {
        "elite_pool": args.elite_pool,
        "family_memory": args.family_memory,
        "out": str(out_path),
        "elite_seeds_read": seed_stats["records_read"],
        "pairs_written": len(pairs),
        "skipped_malformed_lines": seed_stats["malformed_lines"],
        "skipped_duplicate_records": seed_stats["duplicate_records_skipped"],
        "skipped_same_family_pairs": pair_stats["skipped_same_family_pairs"],
        "skipped_exact_duplicate_pairs": pair_stats["skipped_exact_duplicate_pairs"],
        "missing_elite_pool": seed_stats["missing_file"],
        "empty_elite_pool": seed_stats["empty_file"],
        "family_records_read": family_stats["records_read"],
        "family_malformed_lines": family_stats["malformed_lines"],
        "missing_family_memory": family_stats["missing_file"],
    }

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(format_summary(summary))
    return 0


def format_summary(summary) -> str:
    lines = [
        "A-B Pair Plan Summary",
        f"Elite seeds read: {summary['elite_seeds_read']}",
        f"Pairs written: {summary['pairs_written']}",
        f"Skipped malformed lines: {summary['skipped_malformed_lines']}",
        f"Skipped duplicate records: {summary['skipped_duplicate_records']}",
        f"Skipped same-family pairs: {summary['skipped_same_family_pairs']}",
        f"Skipped exact-duplicate pairs: {summary['skipped_exact_duplicate_pairs']}",
        f"Out: {summary['out']}",
    ]
    if summary["missing_elite_pool"]:
        lines.append("Status: elite seed pool missing; wrote empty plan")
    if summary["empty_elite_pool"]:
        lines.append("Status: elite seed pool empty; wrote empty plan")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
