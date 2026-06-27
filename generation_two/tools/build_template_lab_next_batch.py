"""Build P9 Template Lab next-batch queue and chunks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_next_batch_selector import (  # noqa: E402
    DEFAULT_BALANCED_QUEUE,
    DEFAULT_DASHBOARD_JSON,
    DEFAULT_DEDUP_STATE,
    DEFAULT_DEDUPED_CANDIDATES,
    DEFAULT_FACTOR_FAMILY_INDEX,
    DEFAULT_FIELD_LEADERBOARD,
    DEFAULT_GLOBAL_RESULTS,
    DEFAULT_LLM_CONTEXT,
    DEFAULT_LLM_RECOMMENDATIONS,
    DEFAULT_OUT_CHUNKS_DIR,
    DEFAULT_OUT_AUDIT,
    DEFAULT_OUT_MANIFEST,
    DEFAULT_OUT_QUEUE,
    DEFAULT_OUT_REPORT,
    DEFAULT_OUT_STATE,
    DEFAULT_REGISTRY,
    DEFAULT_SIMULATION_STATE,
    DEFAULT_SIMULATION_RESULTS_DIR,
    DEFAULT_TEMPLATE_LEADERBOARD,
    DEFAULT_TRANSFORM_LEADERBOARD,
    DEFAULT_COLLISION_QUARANTINE,
    DEFAULT_TRUSTED_RESULT_INDEX,
    NextBatchSelectorError,
    build_template_lab_next_batch,
    write_template_lab_next_batch_outputs,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build P9 sidecar next-batch queue from P10 deduped candidates.")
    parser.add_argument("--deduped-candidates", default=str(DEFAULT_DEDUPED_CANDIDATES))
    parser.add_argument("--factor-family-index", default=str(DEFAULT_FACTOR_FAMILY_INDEX))
    parser.add_argument("--dedup-state", default=str(DEFAULT_DEDUP_STATE))
    parser.add_argument("--global-results", default=str(DEFAULT_GLOBAL_RESULTS))
    parser.add_argument("--dashboard-json", default=str(DEFAULT_DASHBOARD_JSON))
    parser.add_argument("--template-leaderboard", default=str(DEFAULT_TEMPLATE_LEADERBOARD))
    parser.add_argument("--field-leaderboard", default=str(DEFAULT_FIELD_LEADERBOARD))
    parser.add_argument("--transform-leaderboard", default=str(DEFAULT_TRANSFORM_LEADERBOARD))
    parser.add_argument("--llm-recommendations", default=str(DEFAULT_LLM_RECOMMENDATIONS))
    parser.add_argument("--llm-context", default=str(DEFAULT_LLM_CONTEXT))
    parser.add_argument("--balanced-queue", default=str(DEFAULT_BALANCED_QUEUE))
    parser.add_argument("--simulation-state", default=str(DEFAULT_SIMULATION_STATE))
    parser.add_argument("--simulation-results-dir", default=str(DEFAULT_SIMULATION_RESULTS_DIR))
    parser.add_argument("--out-queue", default=str(DEFAULT_OUT_QUEUE))
    parser.add_argument("--out-chunks-dir", default=str(DEFAULT_OUT_CHUNKS_DIR))
    parser.add_argument("--out-state", default=str(DEFAULT_OUT_STATE))
    parser.add_argument("--out-report", default=str(DEFAULT_OUT_REPORT))
    parser.add_argument("--out-manifest", default=str(DEFAULT_OUT_MANIFEST))
    parser.add_argument("--out-audit", default=str(DEFAULT_OUT_AUDIT))
    parser.add_argument("--registry-path", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--trusted-result-index", default=str(DEFAULT_TRUSTED_RESULT_INDEX))
    parser.add_argument("--collision-quarantine", default=str(DEFAULT_COLLISION_QUARANTINE))
    parser.add_argument("--target-size", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--exploration-share", type=float, default=0.40)
    parser.add_argument("--mutation-share", type=float, default=0.40)
    parser.add_argument("--control-share", type=float, default=0.20)
    parser.add_argument("--max-per-template", type=int, default=3)
    parser.add_argument("--max-per-field-family", type=int, default=3)
    parser.add_argument("--max-per-transform-signature", type=int, default=4)
    parser.add_argument("--max-weak-family-cautious-share", type=float, default=0.50)
    parser.add_argument("--allow-retry-failed-family", action="store_true")
    parser.add_argument("--force-new-batch", action="store_true")
    parser.add_argument("--batch-id", default="")
    parser.add_argument("--strict-active-pending", action="store_true")
    aliases = parser.add_mutually_exclusive_group()
    aliases.add_argument("--update-legacy-aliases", action="store_true", default=True)
    aliases.add_argument("--no-update-legacy-aliases", dest="update_legacy_aliases", action="store_false")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        result = build_template_lab_next_batch(
            deduped_candidates=args.deduped_candidates,
            factor_family_index=args.factor_family_index,
            dedup_state=args.dedup_state,
            global_results=args.global_results,
            dashboard_json=args.dashboard_json,
            template_leaderboard=args.template_leaderboard,
            field_leaderboard=args.field_leaderboard,
            transform_leaderboard=args.transform_leaderboard,
            llm_recommendations=args.llm_recommendations,
            llm_context=args.llm_context,
            balanced_queue=args.balanced_queue,
            simulation_state=args.simulation_state,
            simulation_results_dir=args.simulation_results_dir,
            next_batch_state=args.out_state,
            next_batch_chunks_dir=args.out_chunks_dir,
            target_size=max(0, args.target_size),
            chunk_size=max(1, args.chunk_size),
            exploration_share=max(0.0, args.exploration_share),
            mutation_share=max(0.0, args.mutation_share),
            control_share=max(0.0, args.control_share),
            max_per_template=max(1, args.max_per_template),
            max_per_field_family=max(1, args.max_per_field_family),
            max_per_transform_signature=max(1, args.max_per_transform_signature),
            max_weak_family_cautious_share=max(0.0, min(1.0, args.max_weak_family_cautious_share)),
            allow_retry_failed_family=args.allow_retry_failed_family,
            batch_id=args.batch_id or None,
            registry_path=args.registry_path,
            force_new_batch=args.force_new_batch,
            trusted_result_index=args.trusted_result_index,
            collision_quarantine=args.collision_quarantine,
        )
    except NextBatchSelectorError as exc:
        print(f"P9 failed safely: {exc}")
        return 1
    outputs = write_template_lab_next_batch_outputs(
        result,
        out_queue=args.out_queue,
        out_chunks_dir=args.out_chunks_dir,
        out_state=args.out_state,
        out_report=args.out_report,
        out_manifest=args.out_manifest,
        out_audit=args.out_audit,
        registry_path=args.registry_path,
        update_legacy_aliases=bool(args.update_legacy_aliases),
    )
    state = result["state"]
    if state.get("should_wait_for_pending") and args.strict_active_pending:
        print("Active pending next-batch rows detected; strict mode returning failure.")
        return 1
    written_state = dict(state)
    written_state["chunks_written"] = len(outputs["chunk_paths"])
    if outputs["chunk_paths"]:
        written_state["next_recommended_command"] = state.get("next_recommended_command")
    if state.get("should_wait_for_pending"):
        print(f"Next batch queue not written because active pending exists: {outputs['queue']}")
        print(f"Next batch chunks not written because active pending exists: {outputs['chunks_dir']}")
    elif not outputs["chunk_paths"]:
        print(f"Next batch queue written with no selected rows: {outputs['queue']}")
        print(f"Next batch chunks not written because no candidates were selected: {outputs['chunks_dir']}")
    else:
        print(f"Next batch queue written: {outputs['queue']}")
        print(f"Next batch chunks dir: {outputs['chunks_dir']}")
    print(f"Batch id: {state.get('batch_id')}")
    print(f"Active pending detected: {state.get('active_pending_detected')}")
    print(f"Should wait for pending: {state.get('should_wait_for_pending')}")
    print(f"Legacy aliases updated: {state.get('legacy_aliases_updated')}")
    print(f"Input candidates: {state['input_candidates']}")
    print(f"Eligible candidates: {state['eligible_candidates']}")
    print(f"Excluded candidates: {state['excluded_candidates']}")
    print(f"Selected candidates: {state['selected_candidates']}")
    print(f"Chunks written: {written_state['chunks_written']}")
    print(f"Next recommended command: {written_state['next_recommended_command']}")
    print("LLM called: false")
    print("API called: false")
    print("WorldQuant API called: false")
    print("Simulation submit/poll called: false")
    print("Submit Alpha called: false")
    print("DB modified: false")
    if args.verbose:
        print(f"State: {outputs['state']}")
        print(f"Report: {outputs['report']}")
        print("Next phase: P6 run next-batch chunk, then P7/P8 feedback refresh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
