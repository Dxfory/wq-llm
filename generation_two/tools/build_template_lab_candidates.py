"""Build P3 Template Lab sidecar candidates.

This tool writes local sidecar memory/report artifacts only. It does not call
WorldQuant APIs, does not access credentials, does not write databases, and
does not automate Submit Alpha.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab import TemplateLabConfig, build_template_lab_candidates, load_seed_templates, load_template_scorecard


DEFAULT_SEED_POOL = ROOT / "generation_two" / "config" / "template_seed_pool.jsonl"
DEFAULT_SCORECARD = ROOT / "generation_two" / "memory" / "template_scorecard.jsonl"
DEFAULT_OUT_CANDIDATES = ROOT / "generation_two" / "memory" / "template_lab_candidate_pool.jsonl"
DEFAULT_SUMMARY_OUT = ROOT / "generation_two" / "reports" / "template_lab_generation_report.md"


def build_outputs(
    *,
    seed_pool: str | Path = DEFAULT_SEED_POOL,
    scorecard: str | Path = DEFAULT_SCORECARD,
    out_candidates: str | Path = DEFAULT_OUT_CANDIDATES,
    summary_out: str | Path = DEFAULT_SUMMARY_OUT,
    max_candidates: int = 500,
    seed: int = 42,
    exploit_share: float = 0.60,
    mutation_share: float = 0.25,
    exploration_share: float = 0.15,
    include_cooldown: bool = False,
    include_retired: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    seeds = load_seed_templates(seed_pool)
    scorecards = load_template_scorecard(scorecard)
    config = TemplateLabConfig(
        max_candidates=max_candidates,
        seed=seed,
        exploit_share=exploit_share,
        mutation_share=mutation_share,
        exploration_share=exploration_share,
        include_cooldown=include_cooldown,
        include_retired=include_retired,
    )
    result = build_template_lab_candidates(seeds, scorecards, config)
    result["summary"].update(
        {
            "seed_pool": str(Path(seed_pool)),
            "scorecard": str(Path(scorecard)),
            "dry_run": dry_run,
            "max_candidates": max_candidates,
            "seed": seed,
            "exploit_share": exploit_share,
            "mutation_share": mutation_share,
            "exploration_share": exploration_share,
        }
    )

    if not dry_run:
        _write_jsonl_atomic(Path(out_candidates), result["candidates"])
        _write_text_atomic(Path(summary_out), render_markdown_summary(result))

    if verbose:
        print(f"Seed templates: {result['summary']['total_seed_templates']}")
        print(f"Candidates generated: {result['summary']['candidates_generated']}")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build P3 Template Lab sidecar candidates.")
    parser.add_argument("--seed-pool", default=str(DEFAULT_SEED_POOL))
    parser.add_argument("--scorecard", default=str(DEFAULT_SCORECARD))
    parser.add_argument("--out-candidates", default=str(DEFAULT_OUT_CANDIDATES))
    parser.add_argument("--summary-out", default=str(DEFAULT_SUMMARY_OUT))
    parser.add_argument("--max-candidates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exploit-share", type=float, default=0.60)
    parser.add_argument("--mutation-share", type=float, default=0.25)
    parser.add_argument("--exploration-share", type=float, default=0.15)
    parser.add_argument("--include-cooldown", action="store_true")
    parser.add_argument("--include-retired", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = build_outputs(
        seed_pool=args.seed_pool,
        scorecard=args.scorecard,
        out_candidates=args.out_candidates,
        summary_out=args.summary_out,
        max_candidates=args.max_candidates,
        seed=args.seed,
        exploit_share=args.exploit_share,
        mutation_share=args.mutation_share,
        exploration_share=args.exploration_share,
        include_cooldown=args.include_cooldown,
        include_retired=args.include_retired,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )
    summary = result["summary"]
    print(f"Template Lab mode: {'dry-run' if args.dry_run else 'write'}")
    print(f"Seed templates: {summary['total_seed_templates']}")
    print(f"Scorecard templates loaded: {summary['scorecard_templates_loaded']}")
    print(f"Candidates generated: {summary['candidates_generated']}")
    print(f"Generation modes: {summary['generation_mode_distribution']}")
    print(f"Dedup skipped: {summary['dedup_skipped_count']}")
    print("WorldQuant API calls: none")
    print("Submit Alpha: not performed")
    return 0


def render_markdown_summary(result: Mapping[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# Template Lab Generation Report",
        "",
        "This is a sidecar candidate generation report. It does not call WorldQuant APIs and Submit Alpha remains manual.",
        "",
        "## Summary",
        "",
        f"- total seed templates: {summary['total_seed_templates']}",
        f"- scorecard templates loaded: {summary['scorecard_templates_loaded']}",
        f"- candidates generated: {summary['candidates_generated']}",
        f"- dedup skipped count: {summary['dedup_skipped_count']}",
        f"- max candidates: {summary['max_candidates']}",
        f"- seed: {summary['seed']}",
        f"- dry_run: {summary['dry_run']}",
        "",
        "## Generation Mode Distribution",
        "",
    ]
    _append_counter(lines, summary["generation_mode_distribution"])
    lines.extend(["", "## Economic Theme Distribution", ""])
    _append_counter(lines, summary["economic_theme_distribution"])
    lines.extend(["", "## Top Source Templates", ""])
    _append_counter(lines, summary["top_source_templates"])
    lines.extend(
        [
            "",
            "## Safety Notes",
            "",
            "- WorldQuant API calls: none.",
            "- Real simulations: none.",
            "- Credentials accessed: no.",
            "- Database writes: none.",
            "- GUI, Step4, Step5, and Step6 runtime behavior: unchanged.",
            "- Submit Alpha automation: not added.",
            "",
            "## Next Recommended P4 Step",
            "",
            "Build a simulation funnel that consumes this sidecar candidate pool behind explicit execute/dry-run controls, while keeping Submit Alpha manual.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            handle.write("\n")
    _backup_existing(path)
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    tmp.write_text(text, encoding="utf-8")
    _backup_existing(path)
    os.replace(tmp, path)


def _backup_existing(path: Path) -> None:
    if path.exists():
        backup = path.with_name(f"{path.name}.{_backup_tag()}.bak")
        shutil.copy2(path, backup)


def _temp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def _backup_tag() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")


def _append_counter(lines: list[str], values: Mapping[str, int]) -> None:
    if not values:
        lines.append("- None")
        return
    for key, value in values.items():
        lines.append(f"- {key}: {value}")


if __name__ == "__main__":
    sys.exit(main())
