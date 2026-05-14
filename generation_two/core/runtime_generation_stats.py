"""Thread-safe in-memory runtime generation metrics."""

import logging
import re
import threading
from collections import Counter
from typing import Dict, Optional

logger = logging.getLogger(__name__)

SUMMARY_INTERVAL = 5


class RuntimeGenerationStats:
    """In-memory counters for short generation/mining runs."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with getattr(self, "_lock", threading.Lock()):
            self.safe_builder_hits = 0
            self.algorithmic_placeholder_hits = 0
            self.direct_ollama_fallback_hits = 0
            self.phase_blocked_operator_counts = Counter()
            self.ollama_selection_failures = 0
            self.placeholder_replacement_failures = 0
            self.rejection_reason_counts = Counter()
            self.submitted_count = 0
            self.completed_count = 0
            self.failed_to_submit_count = 0
            self.operator_usage_counts = Counter()
            self.phase_c_ts_builder_hits = 0
            self.phase_c_ts_builder_rejections = 0
            self.phase_c_template_family_counts = Counter()
            self.ts_operator_usage_counts = Counter()
            self.ts_lookback_counts = Counter()
            self.ts_pairwise_rejections = 0
            self.ts_duplicate_expression_rejections = 0
            self.ts_event_field_rejections = 0
            self.ts_malformed_expression_rejections = 0
            self.step4_generation_attempted = 0
            self.step4_generation_successful = 0
            self.step4_generation_failed = 0
            self.step4_none_returned = 0
            self.step4_duplicate_rejected = 0
            self.step4_store_successful = 0
            self.step4_store_failed = 0
            self.phase_c_family_retry_counts = Counter()
            self.phase_c_duplicate_expression_rejections = 0
            self.phase_c_lane_light_selected = 0
            self.phase_c_lane_heavy_selected = 0
            self.phase_c_lane_random_selected = 0
            self.phase_c_budget_allocator_enabled = 0
            self.phase_c_heavy_budget_preserved = 0
            self.phase_c_heavy_budget_capped = 0
            self.phase_c_operator_lane_distribution = Counter()
            self.phase_c_operator_budget_fallback = 0
            self.simulation_progress_only_response = 0
            self.simulation_stale_timeout = 0
            self.simulation_runtime_timeout = 0
            self.simulation_missing_alpha_id = 0
            self.simulation_timeout_no_refeed = 0
            self.simulation_compile_error_refeed = 0
            self.mutation_engine_enabled = 0
            self.mutation_memory_loaded = 0
            self.mutation_memory_records = 0
            self.mutation_seed_selected = 0
            self.mutation_promising_seed_used = 0
            self.mutation_elite_seed_used = 0
            self.mutation_reverse_seed_seen = 0
            self.mutation_lookback_changed = 0
            self.mutation_operator_changed = 0
            self.mutation_field_changed = 0
            self.mutation_wrapper_added = 0
            self.mutation_rejected_unsafe = 0
            self.mutation_bad_pattern_skipped = 0
            self.mutation_duplicate_skipped = 0
            self.mutation_budget_used = 0
            self.mutation_fallback_to_result_aware = 0
            self.mutation_seed_too_weak_rejected = 0
            self.mutation_positive_seed_selected = 0
            self.mutation_elite_seed_selected = 0
            self.mutation_reverse_candidate_selected = 0
            self.mutation_heavy_seed_threshold_rejected = 0
            self.mutation_quality_fallback_to_economic_base = 0
            self.step5_result_persist_attempted = 0
            self.step5_result_persisted = 0
            self.step5_result_persist_failed = 0
            self.step5_result_duplicate_skipped = 0
            self.step5_result_missing_alpha_id_not_persisted = 0
            self.step5_result_timeout_not_persisted = 0
            self.step5_result_db_path_resolved = 0
            self.result_aware_enabled = 0
            self.result_aware_memory_loaded = 0
            self.result_aware_memory_records = 0
            self.result_aware_bad_patterns_loaded = 0
            self.result_aware_duplicate_skipped = 0
            self.result_aware_bad_pattern_skipped = 0
            self.economic_alpha_library_enabled = 0
            self.economic_family_selected = 0
            self.economic_field_selected = 0
            self.economic_operator_selected = 0
            self.economic_candidate_emitted = 0
            self.economic_candidate_rejected = 0
            self.economic_fallback_to_result_aware = 0
            self.economic_heavy_rejected = 0
            self.economic_no_matching_fields = 0
            self.alpha_quality_score_computed = 0
            self.alpha_quality_memory_loaded = 0
            self.alpha_quality_memory_missing = 0
            self.alpha_quality_bad_pattern_penalty = 0
            self.alpha_quality_heavy_penalty = 0
            self.alpha_quality_gate_enabled = 0
            self.alpha_quality_candidate_accepted = 0
            self.alpha_quality_candidate_rejected = 0
            self.alpha_quality_heavy_rejected = 0
            self.alpha_quality_duplicate_rejected = 0
            self.alpha_quality_fallback_to_result_aware = 0

    def increment(self, name: str, amount: int = 1):
        with self._lock:
            setattr(self, name, getattr(self, name, 0) + amount)

    def add_phase_blocked_counts(self, counts: Optional[Dict[str, int]]):
        if not counts:
            return
        with self._lock:
            self.phase_blocked_operator_counts.update(
                {family: count for family, count in counts.items() if count}
            )

    def record_rejection(self, reason: str, amount: int = 1):
        reason = (reason or "unknown").strip().lower()
        with self._lock:
            self.rejection_reason_counts[reason] += amount
            if reason.startswith("result_aware_") and hasattr(self, reason):
                setattr(self, reason, getattr(self, reason, 0) + amount)

    def record_operator_usage(self, expression: str):
        for name in extract_operator_names(expression):
            with self._lock:
                self.operator_usage_counts[name] += 1

    def log_summary(self, prefix: str = "Runtime generation stats"):
        snapshot = self.snapshot()
        logger.info(
            "%s: safe=%d algorithmic=%d direct_ollama=%d submitted=%d completed=%d "
            "failed_submit=%d selection_failures=%d replacement_failures=%d rejections=%s",
            prefix,
            snapshot["safe_builder_hits"],
            snapshot["algorithmic_placeholder_hits"],
            snapshot["direct_ollama_fallback_hits"],
            snapshot["submitted_count"],
            snapshot["completed_count"],
            snapshot["failed_to_submit_count"],
            snapshot["ollama_selection_failures"],
            snapshot["placeholder_replacement_failures"],
            snapshot["rejection_reason_counts"],
        )

    def record_phase_c_ts_expression(self, expression: str, family: str, lookback: int):
        with self._lock:
            self.phase_c_ts_builder_hits += 1
            if family:
                self.phase_c_template_family_counts[family] += 1
            if lookback:
                self.ts_lookback_counts[str(lookback)] += 1
        for name in extract_operator_names(expression):
            if name.startswith("ts_"):
                with self._lock:
                    self.ts_operator_usage_counts[name] += 1

    def record_phase_c_rejection(self, reason: str):
        self.increment("phase_c_ts_builder_rejections")
        self.record_rejection(reason)
        if reason == "ts_event_field_rejected":
            self.increment("ts_event_field_rejections")
        elif reason == "ts_duplicate_expression_rejected":
            self.increment("ts_duplicate_expression_rejections")
            self.increment("phase_c_duplicate_expression_rejections")
        elif reason == "ts_pairwise_identical_fields":
            self.increment("ts_pairwise_rejections")
        elif reason in {"ts_malformed_expression", "guessed_ts_replacement_blocked"}:
            self.increment("ts_malformed_expression_rejections")

    def record_phase_c_family_retry(self, family: str):
        family = (family or "unknown").strip().lower()
        with self._lock:
            self.phase_c_family_retry_counts[family] += 1

    def record_step4_event(self, name: str, amount: int = 1):
        allowed = {
            "step4_generation_attempted",
            "step4_generation_successful",
            "step4_generation_failed",
            "step4_none_returned",
            "step4_duplicate_rejected",
            "step4_store_successful",
            "step4_store_failed",
        }
        if name in allowed:
            self.increment(name, amount)
        else:
            self.record_rejection(name, amount)

    def maybe_log_generated_summary(self):
        snapshot = self.snapshot()
        generated = snapshot["safe_builder_hits"] + snapshot["algorithmic_placeholder_hits"]
        if generated and generated % SUMMARY_INTERVAL == 0:
            self.log_summary(prefix=f"Runtime generation stats after {generated} generated templates")

    def snapshot(self) -> Dict:
        with self._lock:
            return {
                "safe_builder_hits": self.safe_builder_hits,
                "algorithmic_placeholder_hits": self.algorithmic_placeholder_hits,
                "direct_ollama_fallback_hits": self.direct_ollama_fallback_hits,
                "phase_blocked_operator_counts": dict(self.phase_blocked_operator_counts),
                "ollama_selection_failures": self.ollama_selection_failures,
                "placeholder_replacement_failures": self.placeholder_replacement_failures,
                "rejection_reason_counts": dict(self.rejection_reason_counts),
                "submitted_count": self.submitted_count,
                "completed_count": self.completed_count,
                "failed_to_submit_count": self.failed_to_submit_count,
                "operator_usage_counts": dict(self.operator_usage_counts),
                "phase_c_ts_builder_hits": self.phase_c_ts_builder_hits,
                "phase_c_ts_builder_rejections": self.phase_c_ts_builder_rejections,
                "phase_c_template_family_counts": dict(self.phase_c_template_family_counts),
                "ts_operator_usage_counts": dict(self.ts_operator_usage_counts),
                "ts_lookback_counts": dict(self.ts_lookback_counts),
                "ts_pairwise_rejections": self.ts_pairwise_rejections,
                "ts_duplicate_expression_rejections": self.ts_duplicate_expression_rejections,
                "ts_event_field_rejections": self.ts_event_field_rejections,
                "ts_malformed_expression_rejections": self.ts_malformed_expression_rejections,
                "step4_generation_attempted": self.step4_generation_attempted,
                "step4_generation_successful": self.step4_generation_successful,
                "step4_generation_failed": self.step4_generation_failed,
                "step4_none_returned": self.step4_none_returned,
                "step4_duplicate_rejected": self.step4_duplicate_rejected,
                "step4_store_successful": self.step4_store_successful,
                "step4_store_failed": self.step4_store_failed,
                "phase_c_family_retry_counts": dict(self.phase_c_family_retry_counts),
                "phase_c_duplicate_expression_rejections": self.phase_c_duplicate_expression_rejections,
                "phase_c_lane_light_selected": self.phase_c_lane_light_selected,
                "phase_c_lane_heavy_selected": self.phase_c_lane_heavy_selected,
                "phase_c_lane_random_selected": self.phase_c_lane_random_selected,
                "phase_c_budget_allocator_enabled": self.phase_c_budget_allocator_enabled,
                "phase_c_heavy_budget_preserved": self.phase_c_heavy_budget_preserved,
                "phase_c_heavy_budget_capped": self.phase_c_heavy_budget_capped,
                "phase_c_operator_lane_distribution": dict(self.phase_c_operator_lane_distribution),
                "phase_c_operator_budget_fallback": self.phase_c_operator_budget_fallback,
                "simulation_progress_only_response": self.simulation_progress_only_response,
                "simulation_stale_timeout": self.simulation_stale_timeout,
                "simulation_runtime_timeout": self.simulation_runtime_timeout,
                "simulation_missing_alpha_id": self.simulation_missing_alpha_id,
                "simulation_timeout_no_refeed": self.simulation_timeout_no_refeed,
                "simulation_compile_error_refeed": self.simulation_compile_error_refeed,
                "mutation_engine_enabled": self.mutation_engine_enabled,
                "mutation_memory_loaded": self.mutation_memory_loaded,
                "mutation_memory_records": self.mutation_memory_records,
                "mutation_seed_selected": self.mutation_seed_selected,
                "mutation_promising_seed_used": self.mutation_promising_seed_used,
                "mutation_elite_seed_used": self.mutation_elite_seed_used,
                "mutation_reverse_seed_seen": self.mutation_reverse_seed_seen,
                "mutation_lookback_changed": self.mutation_lookback_changed,
                "mutation_operator_changed": self.mutation_operator_changed,
                "mutation_field_changed": self.mutation_field_changed,
                "mutation_wrapper_added": self.mutation_wrapper_added,
                "mutation_rejected_unsafe": self.mutation_rejected_unsafe,
                "mutation_bad_pattern_skipped": self.mutation_bad_pattern_skipped,
                "mutation_duplicate_skipped": self.mutation_duplicate_skipped,
                "mutation_budget_used": self.mutation_budget_used,
                "mutation_fallback_to_result_aware": self.mutation_fallback_to_result_aware,
                "mutation_seed_too_weak_rejected": self.mutation_seed_too_weak_rejected,
                "mutation_positive_seed_selected": self.mutation_positive_seed_selected,
                "mutation_elite_seed_selected": self.mutation_elite_seed_selected,
                "mutation_reverse_candidate_selected": self.mutation_reverse_candidate_selected,
                "mutation_heavy_seed_threshold_rejected": self.mutation_heavy_seed_threshold_rejected,
                "mutation_quality_fallback_to_economic_base": self.mutation_quality_fallback_to_economic_base,
                "step5_result_persist_attempted": self.step5_result_persist_attempted,
                "step5_result_persisted": self.step5_result_persisted,
                "step5_result_persist_failed": self.step5_result_persist_failed,
                "step5_result_duplicate_skipped": self.step5_result_duplicate_skipped,
                "step5_result_missing_alpha_id_not_persisted": self.step5_result_missing_alpha_id_not_persisted,
                "step5_result_timeout_not_persisted": self.step5_result_timeout_not_persisted,
                "step5_result_db_path_resolved": self.step5_result_db_path_resolved,
                "result_aware_enabled": self.result_aware_enabled,
                "result_aware_memory_loaded": self.result_aware_memory_loaded,
                "result_aware_memory_records": self.result_aware_memory_records,
                "result_aware_bad_patterns_loaded": self.result_aware_bad_patterns_loaded,
                "result_aware_duplicate_skipped": self.result_aware_duplicate_skipped,
                "result_aware_bad_pattern_skipped": self.result_aware_bad_pattern_skipped,
                "economic_alpha_library_enabled": self.economic_alpha_library_enabled,
                "economic_family_selected": self.economic_family_selected,
                "economic_field_selected": self.economic_field_selected,
                "economic_operator_selected": self.economic_operator_selected,
                "economic_candidate_emitted": self.economic_candidate_emitted,
                "economic_candidate_rejected": self.economic_candidate_rejected,
                "economic_fallback_to_result_aware": self.economic_fallback_to_result_aware,
                "economic_heavy_rejected": self.economic_heavy_rejected,
                "economic_no_matching_fields": self.economic_no_matching_fields,
                "alpha_quality_score_computed": self.alpha_quality_score_computed,
                "alpha_quality_memory_loaded": self.alpha_quality_memory_loaded,
                "alpha_quality_memory_missing": self.alpha_quality_memory_missing,
                "alpha_quality_bad_pattern_penalty": self.alpha_quality_bad_pattern_penalty,
                "alpha_quality_heavy_penalty": self.alpha_quality_heavy_penalty,
                "alpha_quality_gate_enabled": self.alpha_quality_gate_enabled,
                "alpha_quality_candidate_accepted": self.alpha_quality_candidate_accepted,
                "alpha_quality_candidate_rejected": self.alpha_quality_candidate_rejected,
                "alpha_quality_heavy_rejected": self.alpha_quality_heavy_rejected,
                "alpha_quality_duplicate_rejected": self.alpha_quality_duplicate_rejected,
                "alpha_quality_fallback_to_result_aware": self.alpha_quality_fallback_to_result_aware,
            }


def extract_operator_names(expression: str):
    if not expression:
        return []
    names = []
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression):
        name = match.group(1)
        if name.upper().startswith("OPERATOR") or name.upper().startswith("DATA_FIELD"):
            continue
        names.append(name.lower())
    return names


runtime_generation_stats = RuntimeGenerationStats()


def get_runtime_generation_stats() -> RuntimeGenerationStats:
    return runtime_generation_stats
