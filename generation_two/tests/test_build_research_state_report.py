import json
import subprocess
import sys

from generation_two.tools.build_research_state_report import (
    JSON_INPUTS,
    JSONL_INPUTS,
    build_research_state_report,
    render_markdown_summary,
    safe_read_json,
    safe_read_jsonl,
)


def _paths(tmp_path):
    paths = {}
    for name in JSON_INPUTS:
        paths[name] = tmp_path / f"{name}.json"
    for name in JSONL_INPUTS:
        paths[name] = tmp_path / f"{name}.jsonl"
    return paths


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _field_family_audit(old_unknown=221, reclassified=212, remaining=9):
    return {
        "audit_version": "field_family_classifier_audit_v1",
        "counts": {
            "total_records_scanned": 293,
            "records_with_old_unknown_family": old_unknown,
            "records_reclassified_from_unknown_to_known": reclassified,
            "remaining_unknown": remaining,
        },
        "family_distribution_before": {"unknown": old_unknown},
        "family_distribution_after": {
            "analyst_normal_forecast": 34,
            "annual_fundamental": 37,
            "unknown": 43,
        },
        "candidate_field_summary": {
            "unknown_field_examples": [
                "broken_expression",
                "community_corr_weighted_score",
                "earning_assets_to_total_assets_ratio",
            ]
        },
    }


def _settings_variant_evidence():
    return {
        "experiment_status": "weak",
        "overall_verdict": "mostly_unsuccessful",
        "improved_ratio_completed": 0.083333,
        "counts": {
            "completed_rows": 12,
            "improved_count": 1,
            "total_rows": 14,
            "worse_count": 10,
            "mixed_count": 1,
            "insufficient_count": 2,
        },
        "keep_patterns": [
            {
                "settings_pattern": "decay=5; neutralization=SECTOR; pasteurization=Off; truncation=0.01",
                "improved_count": 1,
                "queue_ids": ["settings_variant_manual_queue_0011"],
                "support_level": "weak_single_variant",
                "recommended_action": "observe_or_light_mutation",
            }
        ],
        "reject_patterns": [
            {
                "settings_pattern": "decay=10; neutralization=SECTOR; pasteurization=Off; truncation=0.01",
                "worse_count": 1,
                "mixed_count": 1,
                "insufficient_count": 1,
                "queue_ids": ["settings_variant_manual_queue_0001", "settings_variant_manual_queue_0012"],
                "reject_reason": "non_improving_setting_variant",
                "recommended_action": "do_not_scale_or_auto_submit",
            }
        ],
        "invalid_fields": [
            {
                "field": "fnd44_cashflow_accruals",
                "count": 2,
                "queue_ids": ["settings_variant_manual_queue_0009", "settings_variant_manual_queue_0010"],
                "alpha_ids": ["Vk2rEXAA"],
            }
        ],
        "best_variants": [
            {
                "queue_id": "settings_variant_manual_queue_0011",
                "alpha_id": "WjNQmjPd",
                "source_run_plan_id": "settings_variant_run_0013",
                "recommended_action": "observe_or_light_mutation",
                "variant_sharpe": 0.51,
                "variant_fitness": 0.15,
                "proposed_settings": {
                    "decay": 5,
                    "neutralization": "SECTOR",
                    "pasteurization": "Off",
                    "truncation": 0.01,
                },
            }
        ],
        "generation_policy_recommendations": {
            "settings_variant_experiment_status": "do_not_scale",
            "retain_queue_ids": ["settings_variant_manual_queue_0011"],
            "retained_variant_action": "observe_or_light_mutation",
            "auto_submission_allowed": False,
            "enable_step12_generation_integration": False,
            "enable_controlled_generation_from_this_experiment": False,
            "scale_settings_variants": False,
            "avoid_invalid_fields": ["fnd44_cashflow_accruals"],
            "next_recommended_step": "correlation_proxy_or_seed_quality_improvement",
            "reasons": [
                "improved_count/completed_rows=1/12",
                "only one variant improved",
            ],
        },
    }


def _correlation_proxy_report():
    return {
        "total_seeds_analyzed": 13,
        "duplicate_count": 0,
        "near_duplicate_count": 1,
        "diversity_sufficient": True,
        "recommended_next_action": "seed_quality_improvement",
        "invalid_fields_found": ["fnd44_cashflow_accruals"],
        "risk_warnings": [
            "Correlation proxy is structural only, not real PnL correlation",
            "Do not recommend Step 12 from this proxy report alone",
        ],
    }


def _seed_diversity_records():
    return [
        {
            "alpha_id": "A1go6jEd",
            "seed_key": "A1go6jEd",
            "recommendation": "mutate_light",
            "quality_score": 0.91233,
            "risk_score": 0.8,
            "sharpe": 0.83,
            "primary_field_family": "analyst yearly forecast",
            "invalid_fields": [],
        },
        {
            "alpha_id": "ZYjY8Zn3",
            "seed_key": "ZYjY8Zn3",
            "recommendation": "mutate_light",
            "quality_score": 0.55503,
            "risk_score": 0.86,
            "sharpe": 0.55,
            "primary_field_family": "model/qes score",
            "invalid_fields": [],
        },
        {
            "alpha_id": "78xkVgv2",
            "seed_key": "78xkVgv2",
            "recommendation": "avoid_settings_scale",
            "quality_score": 0.61918,
            "risk_score": 0.64,
            "sharpe": 0.61,
            "primary_field_family": "analyst quarterly forecast",
            "invalid_fields": [],
        },
        {
            "alpha_id": "WjNQmjPd",
            "seed_key": "WjNQmjPd",
            "recommendation": "avoid_settings_scale",
            "quality_score": 0.40434,
            "risk_score": 0.58,
            "sharpe": 0.4,
            "primary_field_family": "analyst quarterly forecast",
            "invalid_fields": [],
        },
        {
            "alpha_id": "Vk2rEXAA",
            "seed_key": "Vk2rEXAA",
            "recommendation": "reject_invalid_field",
            "quality_score": 0.78204,
            "risk_score": 0.58,
            "sharpe": 0.75,
            "primary_field_family": "quality/profitability",
            "invalid_fields": ["fnd44_cashflow_accruals"],
        },
    ]


def _semantic_validation_records():
    return [
        {
            "candidate_id": "sem_1",
            "status": "pass",
            "field_family": "analyst_normal_forecast",
            "auto_submit_allowed": False,
            "auto_simulate_allowed": False,
            "warnings": [],
            "reasons": [],
        },
        {
            "candidate_id": "sem_2",
            "status": "review",
            "field_family": "model_qes_score",
            "auto_submit_allowed": False,
            "auto_simulate_allowed": False,
            "warnings": ["model_qes_pure_signal_review_required"],
            "reasons": [],
        },
        {
            "candidate_id": "sem_3",
            "status": "blocked",
            "field_family": "analyst_yearly_forecast",
            "auto_submit_allowed": False,
            "auto_simulate_allowed": False,
            "warnings": [],
            "reasons": ["boolean_operator_used_as_numeric_signal:and"],
        },
    ]


def _new_candidate_pool_records():
    return [
        {
            "new_candidate_id": "new_candidate_0001",
            "expression": "ts_zscore(anl10_cpsnormal_increase_fy1, 50)",
            "field_family": "analyst_normal_forecast",
            "semantic_status": "pass",
            "candidate_pool_status": "planned_only",
            "simulation_mode": "not_queued",
            "variant_type": "ts_zscore_rank_alternative",
            "manual_review_required": True,
            "auto_submit_allowed": False,
            "auto_simulate_allowed": False,
        }
    ]


def _field_family_label_refresh_records():
    return [
        {
            "record_id": "new_candidate_0001",
            "canonical_field_family": "analyst_normal_forecast",
            "field_family_changed": False,
            "review_reasons": [],
            "unknown_fields": [],
            "auto_submit_allowed": False,
            "auto_simulate_allowed": False,
        }
    ]


def _headless_result_records():
    return [
        {
            "result_id": "res_timeout",
            "normalized_status": "timeout",
            "simulation_status": "simulation_failed",
            "raw_payload": {"field_family": "analyst_normal_forecast"},
        },
        {
            "result_id": "res_rejected",
            "normalized_status": "rejected",
            "simulation_status": "simulation_failed",
            "raw_payload": {"field_family": "analyst_normal_forecast"},
        },
        {
            "result_id": "res_unknown",
            "normalized_status": "unknown",
            "simulation_status": "skipped_after_stop",
            "raw_payload": {"field_family": "analyst_normal_forecast"},
        },
    ]


def _write_complete_fixture(paths):
    paths["pattern"].write_text(
        json.dumps(
            {
                "total_rows": 4,
                "positive_count": 3,
                "avg_sharpe": 0.4,
                "best_sharpe": 1.2,
                "worst_sharpe": -0.2,
                "operator_stats": {
                    "rank": {"count": 2, "avg_sharpe": 0.5},
                    "ts_corr": {"count": 3, "avg_sharpe": -0.2},
                },
                "field_family_stats": {
                    "growth": {"count": 3, "avg_sharpe": 0.5},
                    "unknown": {"count": 2, "avg_sharpe": -0.3},
                },
                "lookback_stats": {"20": {"count": 1}},
                "recommendations": ["increase growth"],
            }
        ),
        encoding="utf-8",
    )
    paths["sa_report"].write_text(
        json.dumps(
            {
                "readiness_status": "borderline",
                "selected_combo_candidates": 11,
                "blocking_issues": ["needs diversity"],
                "recommended_next_actions": ["build more low-risk RA"],
                "distinct_field_families": 4,
                "distinct_structure_families": 9,
            }
        ),
        encoding="utf-8",
    )
    _write_jsonl(
        paths["elite_pool"],
        [
            {
                "source_row_id": 1,
                "alpha_id": "a1",
                "expression": "rank(A)",
                "sharpe": 1.1,
                "quality_score": 0.8,
                "primary_field_family": "growth",
                "structure_family_key": "rank(GROWTH_FIELD)",
            },
            {
                "source_row_id": 2,
                "alpha_id": "a2",
                "expression": "rank(B)",
                "sharpe": 0.5,
                "quality_score": 0.9,
                "primary_field_family": "risk/credit score",
                "structure_family_key": "rank(RISK_FIELD)",
            },
        ],
    )
    _write_jsonl(
        paths["family_memory"],
        [
            {"structure_family_key": "good", "count": 2, "avg_sharpe": 0.7, "best_sharpe": 1.1},
            {"structure_family_key": "bad", "count": 3, "avg_sharpe": -0.4, "best_sharpe": -0.1},
        ],
    )
    _write_jsonl(
        paths["ab_pairs"],
        [
            {"pair_id": "p1", "tag_pair": "growth + quality/profitability", "purpose": "weak_gate", "a_alpha_id": "a1", "b_alpha_id": "a2"},
            {"pair_id": "p2", "tag_pair": "growth + risk/credit score", "purpose": "risk_filter", "a_alpha_id": "a1", "b_alpha_id": "a3"},
        ],
    )
    _write_jsonl(
        paths["ab_hybrids"],
        [
            {"candidate_id": "h1", "mode": "weak_gate", "safety_status": "planned_only", "resolved_expression": None},
            {"candidate_id": "h2", "mode": "settings_variant", "safety_status": "planned_only", "resolved_expression": None},
        ],
    )
    _write_jsonl(
        paths["feedback"],
        [
            {"failure_label": "low_sharpe", "recommended_fix": "change field family"},
            {"failure_label": "runtime_timeout", "recommended_fix": "reduce heavy operators"},
        ],
    )
    _write_jsonl(
        paths["quality"],
        [
            {"action": "elite_seed_candidate", "quality_score": 0.9, "risk_score": 0.1, "inverse_candidate": False},
            {"action": "mutate_light", "quality_score": 0.5, "risk_score": 0.3, "inverse_candidate": True},
            {"action": "reject", "quality_score": 0.1, "risk_score": 0.9, "inverse_candidate": False},
        ],
    )
    _write_jsonl(
        paths["settings_plan"],
        [
            {
                "priority": "high",
                "feedback_labels": ["high_turnover"],
                "proposed_settings": {"neutralization": "SECTOR", "decay": 8, "truncation": 0.03},
            },
            {
                "priority": "medium",
                "feedback_labels": ["weight_concentration"],
                "proposed_settings": {"neutralization": "INDUSTRY", "decay": 4, "truncation": 0.01},
            },
        ],
    )
    _write_jsonl(
        paths["combo_candidates"],
        [
            {"alpha_id": "a1", "quality_score": 0.9, "risk_score": 0.1, "primary_field_family": "growth", "action_source": "elite_seed_candidate"},
            {"alpha_id": "a2", "quality_score": 0.5, "risk_score": 0.3, "primary_field_family": "risk/credit score", "action_source": "mutate_light"},
        ],
    )
    paths["field_family_audit"].write_text(json.dumps(_field_family_audit()), encoding="utf-8")
    _write_jsonl(paths["semantic_validation"], _semantic_validation_records())
    _write_jsonl(paths["new_candidate_pool"], _new_candidate_pool_records())
    _write_jsonl(paths["field_family_label_refresh"], _field_family_label_refresh_records())
    _write_jsonl(paths["headless_results"], _headless_result_records())


def _write_settings_evidence(paths):
    paths["settings_evidence"].write_text(json.dumps(_settings_variant_evidence()), encoding="utf-8")


def _write_correlation_proxy(paths):
    paths["correlation_proxy"].write_text(json.dumps(_correlation_proxy_report()), encoding="utf-8")


def _write_seed_diversity(paths):
    _write_jsonl(paths["seed_diversity"], _seed_diversity_records())


def test_missing_all_input_files_handled_safely(tmp_path):
    report = build_research_state_report(paths=_paths(tmp_path), seed=42)

    assert report["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert all(status["status"] in {"missing", "optional_missing"} for status in report["input_file_status"].values())
    assert report["input_file_status"]["quantml_adapter"]["status"] == "optional_missing"
    assert report["risk_warnings"]


def test_missing_field_family_audit_file_handled_safely(tmp_path):
    paths = _paths(tmp_path)
    for name in JSON_INPUTS:
        if name != "field_family_audit":
            paths[name].write_text("{}", encoding="utf-8")
    for name in JSONL_INPUTS:
        paths[name].write_text("", encoding="utf-8")

    report = build_research_state_report(paths=paths, seed=42)

    assert report["input_file_status"]["field_family_audit"]["status"] == "missing"
    assert report["field_family_audit_summary"]["audit_status"] == "missing"
    assert report["field_family_audit_summary"]["remaining_unknown_count"] == 0


def test_missing_settings_evidence_file_handled_safely(tmp_path):
    paths = _paths(tmp_path)
    for name in JSON_INPUTS:
        if name != "settings_evidence":
            paths[name].write_text("{}", encoding="utf-8")
    for name in JSONL_INPUTS:
        paths[name].write_text("", encoding="utf-8")

    report = build_research_state_report(paths=paths, seed=42)

    assert report["input_file_status"]["settings_evidence"]["status"] == "missing"
    assert report["settings_variant_evidence_summary"]["evidence_status"] == "missing"
    assert report["settings_variant_evidence_summary"]["keep_patterns"] == []


def test_missing_correlation_proxy_handled_safely(tmp_path):
    paths = _paths(tmp_path)
    for name in JSON_INPUTS:
        if name != "correlation_proxy":
            paths[name].write_text("{}", encoding="utf-8")
    for name in JSONL_INPUTS:
        paths[name].write_text("", encoding="utf-8")

    report = build_research_state_report(paths=paths, seed=42)

    assert report["input_file_status"]["correlation_proxy"]["status"] == "missing"
    assert report["correlation_proxy_summary"]["proxy_status"] == "missing"
    assert report["correlation_proxy_summary"]["total_seeds_analyzed"] == 0


def test_empty_jsonl_files_handled_safely(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")

    records, status = safe_read_jsonl(path)

    assert records == []
    assert status["status"] == "empty"
    assert status["record_count"] == 0


def test_malformed_jsonl_lines_skipped_safely(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text('{"ok": 1}\n{bad-json\n[]\n{"ok": 2}\n', encoding="utf-8")

    records, status = safe_read_jsonl(path)

    assert records == [{"ok": 1}, {"ok": 2}]
    assert status["status"] == "ok"
    assert status["malformed_lines"] == 2
    assert status["skipped_lines"] == 2


def test_safe_json_reader_statuses(tmp_path):
    missing_payload, missing_status = safe_read_json(tmp_path / "missing.json")
    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{bad", encoding="utf-8")
    valid = tmp_path / "valid.json"
    valid.write_text('{"ok": true}', encoding="utf-8")

    empty_payload, empty_status = safe_read_json(empty)
    malformed_payload, malformed_status = safe_read_json(malformed)
    valid_payload, valid_status = safe_read_json(valid)

    assert missing_payload is None
    assert missing_status["status"] == "missing"
    assert empty_payload is None
    assert empty_status["status"] == "empty"
    assert malformed_payload is None
    assert malformed_status["status"] == "malformed"
    assert valid_payload == {"ok": True}
    assert valid_status["status"] == "ok"


def test_minimal_report_json_is_valid(tmp_path):
    paths = _paths(tmp_path)
    paths["pattern"].write_text('{"summary": "ok"}', encoding="utf-8")
    paths["sa_report"].write_text('{"readiness_status": "ready"}', encoding="utf-8")
    paths["field_family_audit"].write_text(json.dumps(_field_family_audit()), encoding="utf-8")
    paths["settings_evidence"].write_text(json.dumps(_settings_variant_evidence()), encoding="utf-8")
    paths["correlation_proxy"].write_text(json.dumps(_correlation_proxy_report()), encoding="utf-8")
    for name in JSONL_INPUTS:
        paths[name].write_text('{"record": 1}\n', encoding="utf-8")

    report = build_research_state_report(paths=paths, seed=42)

    encoded = json.dumps(report)
    decoded = json.loads(encoded)
    assert decoded["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert decoded["input_file_status"]["pattern"]["status"] == "ok"
    assert decoded["input_file_status"]["field_family_audit"]["status"] == "ok"
    assert "pattern_diagnosis_summary" in decoded
    assert decoded["input_file_counts"]["total_inputs"] == len(JSON_INPUTS) + len(JSONL_INPUTS)
    assert decoded["input_file_counts"]["read_inputs"] == len(JSON_INPUTS) + len(JSONL_INPUTS)
    assert len(decoded["input_files_read"]) == len(JSON_INPUTS) + len(JSONL_INPUTS)
    assert decoded["key_summary_metrics"]["sa_readiness_status"] == "ready"
    assert decoded["field_family_audit_summary"]["old_unknown_count"] == 221
    assert decoded["field_family_audit_summary"]["reclassified_count"] == 212
    assert decoded["field_family_audit_summary"]["remaining_unknown_count"] == 9


def test_minimal_markdown_summary_is_produced(tmp_path):
    report = build_research_state_report(paths=_paths(tmp_path), seed=42)

    summary = render_markdown_summary(report)

    assert "# Research State Summary" in summary
    assert "## Overall status" in summary
    assert "## Input file status" in summary
    assert "## Field Family Audit" in summary
    assert "## Immediate next steps" in summary


def test_deterministic_generated_at_when_seed_is_provided(tmp_path):
    first = build_research_state_report(paths=_paths(tmp_path), seed=7)
    second = build_research_state_report(paths=_paths(tmp_path), seed=7)

    assert first["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert first == second


def test_cli_writes_minimal_outputs(tmp_path):
    paths = _paths(tmp_path)
    report_out = tmp_path / "research_state_report.json"
    summary_out = tmp_path / "research_state_summary.md"
    command = [
        sys.executable,
        "generation_two/tools/build_research_state_report.py",
        "--pattern",
        str(paths["pattern"]),
        "--elite-pool",
        str(paths["elite_pool"]),
        "--family-memory",
        str(paths["family_memory"]),
        "--ab-pairs",
        str(paths["ab_pairs"]),
        "--ab-hybrids",
        str(paths["ab_hybrids"]),
        "--feedback",
        str(paths["feedback"]),
        "--quality",
        str(paths["quality"]),
        "--settings-plan",
        str(paths["settings_plan"]),
        "--sa-report",
        str(paths["sa_report"]),
        "--combo-candidates",
        str(paths["combo_candidates"]),
        "--field-family-audit",
        str(paths["field_family_audit"]),
        "--settings-evidence",
        str(paths["settings_evidence"]),
        "--correlation-proxy",
        str(paths["correlation_proxy"]),
        "--seed-diversity",
        str(paths["seed_diversity"]),
        "--report-out",
        str(report_out),
        "--summary-out",
        str(summary_out),
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Research state report written" in result.stdout
    assert json.loads(report_out.read_text(encoding="utf-8"))["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert "# Research State Summary" in summary_out.read_text(encoding="utf-8")


def test_pattern_diagnosis_summary(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    summary = report["pattern_diagnosis_summary"]
    assert summary["positive_ratio"] == 0.75
    assert summary["avg_sharpe"] == 0.4
    assert summary["best_sharpe"] == 1.2
    assert summary["operator_stats"]["rank"]["count"] == 2
    assert summary["field_family_stats"]["unknown"]["avg_sharpe"] == -0.3
    assert summary["recommendations"] == ["increase growth"]


def test_elite_seed_summary(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    summary = report["elite_seed_summary"]
    assert summary["seed_count"] == 2
    assert summary["average_sharpe"] == 0.8
    assert summary["best_sharpe"] == 1.1
    assert summary["primary_field_family_distribution"] == {"growth": 1, "risk/credit score": 1}
    assert summary["structure_family_diversity"] == 2
    assert summary["top_seeds_by_quality_score"][0]["alpha_id"] == "a2"


def test_failure_feedback_label_distribution(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    summary = report["failure_feedback_summary"]
    assert summary["feedback_count"] == 2
    assert summary["label_distribution"] == {"low_sharpe": 1, "runtime_timeout": 1}
    assert summary["severe_labels_count"] == 1
    assert summary["top_recommended_fixes"]["change field family"] == 1


def test_ra_quality_action_distribution(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    summary = report["ra_quality_summary"]
    assert summary["total_scored"] == 3
    assert summary["action_distribution"] == {"elite_seed_candidate": 1, "mutate_light": 1, "reject": 1}
    assert summary["elite_seed_candidate_count"] == 1
    assert summary["mutate_light_count"] == 1
    assert summary["reject_count"] == 1
    assert summary["inverse_candidate_count"] == 1


def test_settings_priority_distribution(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    summary = report["settings_evolution_summary"]
    assert summary["settings_plan_count"] == 2
    assert summary["priority_distribution"] == {"high": 1, "medium": 1}
    assert summary["top_feedback_reasons"] == {"high_turnover": 1, "weight_concentration": 1}
    assert summary["common_proposed_neutralization"] == {"INDUSTRY": 1, "SECTOR": 1}
    assert summary["common_proposed_decay"] == {"4": 1, "8": 1}


def test_sa_readiness_summary(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    summary = report["sa_readiness_summary"]
    assert summary["readiness_status"] == "borderline"
    assert summary["selected_combo_candidates"] == 11
    assert summary["blocking_issues"] == ["needs diversity"]
    assert summary["recommended_next_actions"] == ["build more low-risk RA"]
    assert summary["distinct_field_families"] == 4
    assert summary["distinct_structure_families"] == 9


def test_combo_candidate_summary(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    summary = report["combo_candidate_summary"]
    assert summary["combo_candidate_count"] == 2
    assert summary["average_quality_score"] == 0.7
    assert summary["average_risk_score"] == 0.2
    assert summary["field_family_distribution"] == {"growth": 1, "risk/credit score": 1}
    assert summary["action_source_distribution"] == {"elite_seed_candidate": 1, "mutate_light": 1}


def test_valid_field_family_audit_included_in_json_report(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    summary = report["field_family_audit_summary"]
    assert summary["audit_status"] == "ok"
    assert summary["old_unknown_count"] == 221
    assert summary["reclassified_count"] == 212
    assert summary["remaining_unknown_count"] == 9
    assert summary["total_records_scanned"] == 293
    assert summary["family_distribution_before"] == {"unknown": 221}
    assert summary["unknown_examples"] == [
        "broken_expression",
        "community_corr_weighted_score",
        "earning_assets_to_total_assets_ratio",
    ]


def test_valid_settings_evidence_included_in_json_report(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_settings_evidence(paths)

    report = build_research_state_report(paths=paths, seed=42)

    summary = report["settings_variant_evidence_summary"]
    assert summary["evidence_status"] == "ok"
    assert summary["experiment_status"] == "weak"
    assert summary["overall_verdict"] == "mostly_unsuccessful"
    assert summary["improved_ratio"] == 0.083333
    assert summary["completed_rows"] == 12
    assert summary["improved_count"] == 1
    assert summary["keep_patterns"][0]["settings_pattern"] == "decay=5; neutralization=SECTOR; pasteurization=Off; truncation=0.01"
    assert summary["best_variants"][0]["queue_id"] == "settings_variant_manual_queue_0011"


def test_settings_evidence_invalid_fields_included(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_settings_evidence(paths)

    report = build_research_state_report(paths=paths, seed=42)

    invalid_fields = report["settings_variant_evidence_summary"]["invalid_fields"]
    assert invalid_fields[0]["field"] == "fnd44_cashflow_accruals"
    assert report["generation_policy_hints"]["reasons"]
    assert any("fnd44_cashflow_accruals" in warning for warning in report["risk_warnings"])


def test_valid_correlation_proxy_included_in_json_report(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_correlation_proxy(paths)

    report = build_research_state_report(paths=paths, seed=42)

    summary = report["correlation_proxy_summary"]
    assert summary["proxy_status"] == "ok"
    assert summary["total_seeds_analyzed"] == 13
    assert summary["duplicate_count"] == 0
    assert summary["near_duplicate_count"] == 1
    assert summary["diversity_verdict"] == "diverse_enough_for_analysis"
    assert summary["recommended_next_action"] == "seed_quality_improvement"
    assert summary["invalid_fields"] == ["fnd44_cashflow_accruals"]


def test_seed_diversity_action_distribution_included(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_seed_diversity(paths)

    report = build_research_state_report(paths=paths, seed=42)

    summary = report["seed_diversity_recommendation_summary"]
    assert summary["total_recommendations"] == 5
    assert summary["action_distribution"] == {
        "avoid_settings_scale": 2,
        "mutate_light": 2,
        "reject_invalid_field": 1,
    }
    assert summary["keep_core_seed_count"] == 0
    assert summary["mutate_light_count"] == 2
    assert summary["avoid_settings_scale_count"] == 2
    assert summary["reject_invalid_field_count"] == 1
    assert summary["top_mutate_light_candidates"][0]["alpha_id"] == "A1go6jEd"


def test_zero_keep_core_seed_blocks_step12_recommendation(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_seed_diversity(paths)

    report = build_research_state_report(paths=paths, seed=42)

    assert any("zero keep_core_seed" in reason for reason in report["generation_policy_hints"]["reasons"])
    assert any("Step 12" in warning for warning in report["risk_warnings"])
    assert any("Do not proceed to Step 12" in action for action in report["next_actions"])


def test_mutate_light_candidates_recommend_seed_quality_improvement(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_correlation_proxy(paths)
    _write_seed_diversity(paths)

    report = build_research_state_report(paths=paths, seed=42)

    assert any("seed_quality_improvement" in reason for reason in report["generation_policy_hints"]["reasons"])
    assert any("Seed Quality Improvement Planner" in action for action in report["next_actions"])
    assert any("do not expand settings variants" in warning for warning in report["risk_warnings"])


def test_correlation_and_seed_diversity_invalid_fields_included(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_correlation_proxy(paths)
    _write_seed_diversity(paths)

    report = build_research_state_report(paths=paths, seed=42)

    assert report["correlation_proxy_summary"]["invalid_fields"] == ["fnd44_cashflow_accruals"]
    assert report["seed_diversity_recommendation_summary"]["invalid_fields"] == ["fnd44_cashflow_accruals"]
    assert any("fnd44_cashflow_accruals" in warning for warning in report["risk_warnings"])


def test_field_family_audit_marks_unknown_risk_improved_when_remaining_low(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    audit = report["field_family_audit_summary"]
    assert audit["unknown_family_risk_improved"] is True
    assert report["generation_policy_hints"]["unknown_family_blocking_severity"] == "mild_warning"
    assert any("significantly reduced unknown-family coverage risk" in reason for reason in report["generation_policy_hints"]["reasons"])


def test_remaining_unknown_keeps_mild_warning_and_rerun_step11_action(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    assert report["field_family_audit_summary"]["remaining_unknown_warning"]
    assert any("remaining unknown" in warning.lower() for warning in report["risk_warnings"])
    assert any("Rerun Step 11 Generation Policy" in action for action in report["next_actions"])


def test_key_summary_metrics_are_exposed(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    assert report["key_summary_metrics"] == {
        "elite_seed_count": 2,
        "family_count": 2,
        "ab_pair_count": 2,
        "ab_hybrid_candidate_count": 2,
        "feedback_count": 2,
        "ra_quality_count": 3,
        "settings_plan_count": 2,
        "combo_candidate_count": 2,
        "sa_readiness_status": "borderline",
        "field_family_old_unknown_count": 221,
        "field_family_reclassified_count": 212,
        "field_family_remaining_unknown_count": 9,
        "field_family_unknown_risk_improved": True,
        "settings_variant_evidence_status": "missing",
        "settings_variant_experiment_status": None,
        "settings_variant_overall_verdict": None,
        "settings_variant_improved_ratio": None,
        "settings_variant_completed_rows": 0,
        "settings_variant_improved_count": 0,
        "correlation_proxy_status": "missing",
        "correlation_total_seeds_analyzed": 0,
        "correlation_duplicate_count": 0,
        "correlation_near_duplicate_count": 0,
        "correlation_diversity_verdict": None,
        "correlation_recommended_next_action": None,
        "quantml_adapter_status": "missing",
        "quantml_prototype_count": 0,
        "quantml_external_field_count": 0,
        "quantml_adapted_candidate_count": 0,
        "quantml_high_priority_candidate_count": 0,
        "seed_diversity_total_recommendations": 0,
        "seed_diversity_keep_core_seed_count": 0,
        "seed_diversity_mutate_light_count": 0,
        "seed_diversity_avoid_settings_scale_count": 0,
        "seed_diversity_reject_invalid_field_count": 0,
        "phase1_semantic_pass_count": 1,
        "phase1_semantic_review_count": 1,
        "phase1_semantic_blocked_count": 1,
        "phase1_new_candidate_count": 1,
        "phase1_headless_successful_count": 0,
        "phase1_headless_rejected_count": 2,
        "phase1_headless_timeout_count": 1,
        "phase1_headless_unknown_count": 1,
    }


def test_input_file_counts_include_skipped_and_malformed_lines(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_settings_evidence(paths)
    _write_correlation_proxy(paths)
    _write_seed_diversity(paths)
    _write_jsonl(paths["feedback"], [{"failure_label": "low_fitness"}], extra_lines=["{bad-json"])

    report = build_research_state_report(paths=paths, seed=42)

    assert report["input_file_counts"]["total_inputs"] == len(JSON_INPUTS) + len(JSONL_INPUTS)
    assert report["input_file_counts"]["read_inputs"] == len(JSON_INPUTS) + len(JSONL_INPUTS)
    assert report["input_file_counts"]["missing_inputs"] == 0
    assert report["input_file_counts"]["malformed_inputs"] == 0
    assert report["input_file_counts"]["malformed_lines"] == 1
    assert report["input_file_counts"]["skipped_lines"] == 1


def test_sidecar_summaries_skip_malformed_jsonl_safely(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_jsonl(
        paths["feedback"],
        [{"failure_label": "low_fitness", "recommended_fix": "smooth signal"}],
        extra_lines=["{bad-json", "[]"],
    )

    report = build_research_state_report(paths=paths, seed=42)

    assert report["input_file_status"]["feedback"]["malformed_lines"] == 2
    assert report["failure_feedback_summary"]["label_distribution"] == {"low_fitness": 1}


def test_deterministic_output_with_sidecar_summaries_when_seed_is_provided(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    first = build_research_state_report(paths=paths, seed=42)
    second = build_research_state_report(paths=paths, seed=42)

    assert first == second


def test_generation_policy_hints_are_produced(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    hints = report["generation_policy_hints"]
    assert hints["increase_operators"] == ["rank"]
    assert "ts_corr" in hints["reduce_operators"]
    assert "growth" in hints["increase_field_families"]
    assert "unknown" in hints["reduce_field_families"]
    assert 0 <= hints["suggested_mutation_share"] <= 0.1
    assert 0 <= hints["suggested_ab_hybrid_share"] <= 0.05
    assert hints["suggested_heavy_operator_cap"] <= 0.05
    assert isinstance(hints["delay_generation_integration"], bool)
    assert hints["reasons"]


def test_phase1_sidecar_evidence_is_summarized(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    phase1 = report["phase1_sidecar_summary"]
    assert phase1["evidence_status"] == "ok"
    assert phase1["ready_for_generation_integration"] is False
    assert phase1["semantic_validation"]["total_candidates"] == 3
    assert phase1["semantic_validation"]["pass_count"] == 1
    assert phase1["semantic_validation"]["review_count"] == 1
    assert phase1["semantic_validation"]["blocked_count"] == 1
    assert phase1["semantic_validation"]["top_block_reasons"] == {"boolean_operator_used_as_numeric_signal:and": 1}
    assert phase1["new_candidate_pool"]["candidate_count"] == 1
    assert phase1["new_candidate_pool"]["field_family_distribution"] == {"analyst_normal_forecast": 1}
    assert phase1["new_candidate_pool"]["unsafe_auto_flag_count"] == 0
    assert phase1["field_family_label_refresh"]["changed_count"] == 0
    assert phase1["field_family_label_refresh"]["unknown_field_count"] == 0
    assert phase1["headless_import"]["total_results"] == 3
    assert phase1["headless_import"]["successful_count"] == 0
    assert phase1["headless_import"]["rejected_count"] == 2
    assert phase1["headless_import"]["timeout_count"] == 1
    assert phase1["headless_import"]["unknown_count"] == 1
    assert report["key_summary_metrics"]["phase1_new_candidate_count"] == 1


def test_phase1_sidecar_blockers_delay_generation_integration(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    assert report["generation_policy_hints"]["delay_generation_integration"] is True
    assert "Phase 1 sidecar evidence is not ready for generation integration" in report["blocking_issues"]
    assert any("new candidate pool is below" in reason for reason in report["phase1_sidecar_summary"]["blocking_reasons"])
    assert any("Phase 1 sidecar evidence is not ready" in reason for reason in report["generation_policy_hints"]["reasons"])
    assert any("Keep Phase 1 outputs sidecar-only" in action for action in report["next_actions"])


def test_quantml_template_adapter_report_is_summarized(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    paths["quantml_adapter"].write_text(
        json.dumps(
            {
                "adapter_version": "quantml_template_adapter_v1",
                "source_project": "QuantML-Research/wq-alpha-research",
                "prototype_count": 6,
                "external_field_count": 4367,
                "field_mapping_candidate_count": 80,
                "adapted_candidate_count": 42,
                "high_priority_candidate_count": 12,
                "sidecar_only": True,
                "auto_submit_allowed": False,
                "auto_simulate_allowed": False,
                "slot_candidate_distribution": {"PROFIT_FIELD": 20},
                "candidate_template_distribution": {"quantml_high_win_A": 10},
                "top_candidates": [
                    {
                        "candidate_id": "quantml_high_win_A_adapted_0001",
                        "source_template_id": "quantml_high_win_A",
                        "priority_score": 82.0,
                        "adapted_expression": "rank(ts_rank(operating_income / equity, 126))",
                    }
                ],
                "next_step": "controlled_small_batch",
            }
        ),
        encoding="utf-8",
    )

    report = build_research_state_report(paths=paths, seed=42)
    markdown = render_markdown_summary(report)

    quantml = report["quantml_adapter_summary"]
    assert quantml["adapter_status"] == "ok"
    assert quantml["prototype_count"] == 6
    assert quantml["external_field_count"] == 4367
    assert quantml["adapted_candidate_count"] == 42
    assert report["key_summary_metrics"]["quantml_high_priority_candidate_count"] == 12
    assert "## QuantML Template Adapter" in markdown
    assert "quantml_high_win_A_adapted_0001" in markdown


def test_weak_settings_evidence_adds_no_scale_warning(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_settings_evidence(paths)

    report = build_research_state_report(paths=paths, seed=42)

    assert any("settings variants should not be scaled" in reason for reason in report["generation_policy_hints"]["reasons"])
    assert any("settings variants should not be scaled" in warning for warning in report["risk_warnings"])
    assert any("observe_or_light_mutation" in reason for reason in report["generation_policy_hints"]["reasons"])
    assert any("Step 12" in warning for warning in report["risk_warnings"])


def test_conservative_delay_generation_integration_when_quality_is_weak(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_jsonl(
        paths["quality"],
        [
            {"action": "observe", "quality_score": 0.2, "risk_score": 0.2},
            {"action": "reject", "quality_score": 0.1, "risk_score": 0.8},
        ],
    )

    report = build_research_state_report(paths=paths, seed=42)

    assert report["generation_policy_hints"]["delay_generation_integration"] is True
    assert any("quality scores are weak" in reason for reason in report["generation_policy_hints"]["reasons"])


def test_not_ready_sa_blocks_superalpha_recommendation(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    paths["sa_report"].write_text(
        json.dumps({"readiness_status": "not_ready", "selected_combo_candidates": 2}),
        encoding="utf-8",
    )

    report = build_research_state_report(paths=paths, seed=42)

    assert "SA readiness is not_ready; do not construct SuperAlpha" in report["blocking_issues"]
    assert any("Do not construct SuperAlpha" in action for action in report["next_actions"])


def test_settings_plans_recommend_small_experiment_only(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    assert any("small settings variant experiment" in reason for reason in report["generation_policy_hints"]["reasons"])
    assert any("do not run all settings plans" in action.lower() for action in report["next_actions"])
    assert any("small selected experiment" in warning for warning in report["risk_warnings"])


def test_planned_only_ab_hybrids_do_not_trigger_direct_expression_submission(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_research_state_report(paths=paths, seed=42)

    assert report["ab_hybrid_summary"]["resolved_expression_not_null_count"] == 0
    assert any("planning only" in reason for reason in report["generation_policy_hints"]["reasons"])
    assert any("do not submit" in warning.lower() for warning in report["risk_warnings"])


def test_markdown_contains_all_major_required_sections(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    report = build_research_state_report(paths=paths, seed=42)

    summary = render_markdown_summary(report)

    for section in [
        "## Overall status",
        "## What is working",
        "## What is weak",
        "## Top recommended operators / patterns",
        "## Operators / patterns to reduce",
        "## Field families to increase / reduce",
        "## Failure label distribution",
        "## Quality action distribution",
        "## Settings plan priority distribution",
        "## SA readiness status",
        "## Field Family Audit",
        "## Settings Variant Evidence",
        "## Correlation Proxy",
        "## Seed Diversity Recommendations",
        "## Phase 1 Sidecar Evidence",
        "## Immediate next recommended steps",
        "## Do not-do warnings",
    ]:
        assert section in summary
    assert "old_unknown_count: 221" in summary
    assert "reclassified_count: 212" in summary
    assert "remaining_unknown_count: 9" in summary
    assert "semantic_blocked: 1" in summary
    assert "new_candidate_count: 1" in summary
    assert "Do not create generation_policy.json in Step 9" in summary


def test_markdown_includes_settings_variant_evidence_section(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_settings_evidence(paths)
    report = build_research_state_report(paths=paths, seed=42)

    summary = render_markdown_summary(report)

    assert "## Settings Variant Evidence" in summary
    assert "verdict: mostly_unsuccessful" in summary
    assert "improved_ratio: 0.083333" in summary
    assert "decay=5; neutralization=SECTOR; pasteurization=Off; truncation=0.01" in summary
    assert "fnd44_cashflow_accruals" in summary
    assert "correlation_proxy_or_seed_quality_improvement" in summary


def test_markdown_includes_correlation_and_seed_diversity_sections(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    _write_correlation_proxy(paths)
    _write_seed_diversity(paths)
    report = build_research_state_report(paths=paths, seed=42)

    summary = render_markdown_summary(report)

    assert "## Correlation Proxy" in summary
    assert "## Seed Diversity Recommendations" in summary
    assert "diversity_verdict: diverse_enough_for_analysis" in summary
    assert "step12_recommendation: not_recommended" in summary
    assert "A1go6jEd" in summary
    assert "78xkVgv2" in summary
    assert "fnd44_cashflow_accruals" in summary
    assert "Seed Quality Improvement Planner" in summary


def test_generation_policy_json_is_not_created(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    forbidden = tmp_path / "generation_policy.json"

    build_research_state_report(paths=paths, seed=42)

    assert not forbidden.exists()
