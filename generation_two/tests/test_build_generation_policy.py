import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.build_generation_policy import (
    JSON_INPUTS,
    JSONL_INPUTS,
    build_generation_policy,
    safe_read_json,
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


def _research_report(delay=True, elite_count=13, severe_count=8, feedback_count=80, reject_count=3, total_scored=20):
    return {
        "generation_policy_hints": {
            "delay_generation_integration": delay,
            "increase_operators": ["ts_corr", "ts_rank", "group_rank", "ts_zscore"],
            "reduce_operators": ["ts_max"],
            "increase_field_families": ["analyst_quarterly_forecast", "unknown", "model_qes_score"],
            "reduce_field_families": ["unknown"],
            "suggested_mutation_share": 0.08,
            "suggested_ab_hybrid_share": 0.04,
            "suggested_heavy_operator_cap": 0.08,
            "reasons": ["research report reason"],
        },
        "operator_recommendations": {
            "increase": [
                {"operator": "ts_corr"},
                {"operator": "ts_rank"},
                {"operator": "trade_when"},
                {"operator": "zscore"},
            ],
            "reduce": [{"operator": "ts_regression"}],
        },
        "field_family_recommendations": {
            "increase": [
                {"field_family": "analyst_quarterly_forecast", "elite_seed_count": 4},
                {"field_family": "unknown", "elite_seed_count": 2},
            ],
            "reduce": [{"field_family": "unknown"}],
        },
        "elite_seed_summary": {
            "seed_count": elite_count,
            "primary_field_family_distribution": {"analyst_quarterly_forecast": 4, "unknown": 2},
        },
        "combo_candidate_summary": {
            "combo_candidate_count": 4,
            "field_family_distribution": {"model_qes_score": 2, "unknown": 1},
        },
        "failure_feedback_summary": {
            "feedback_count": feedback_count,
            "severe_labels_count": severe_count,
            "label_distribution": {"runtime_timeout": severe_count, "low_sharpe": feedback_count - severe_count},
        },
        "ra_quality_summary": {
            "total_scored": total_scored,
            "reject_count": reject_count,
            "average_quality_score": 0.3,
            "average_risk_score": 0.6,
        },
        "settings_evolution_summary": {"settings_plan_count": 2},
        "ab_hybrid_summary": {
            "hybrid_candidate_count": 2,
            "resolved_expression_not_null_count": 0,
            "safety_status_distribution": {"planned_only": 2},
        },
        "family_memory_summary": {
            "best_families": [
                {"structure_family_key": "ts_rank(ANALYST_QUARTERLY_FORECAST_FIELD,LB_20)"},
                {"structure_family_key": "ts_zscore(MODEL_QES_FIELD,LB_10)"},
            ],
            "repeated_bad_families": [
                {"structure_family_key": "ts_corr(UNKNOWN_FIELD,PRICE_VOLUME_FIELD,LB_20)"}
            ],
        },
        "blocking_issues": ["generation integration should remain delayed"] if delay else [],
        "risk_warnings": ["research report warning"],
        "next_actions": ["research report action"],
    }


def _write_complete_fixture(paths, report=None):
    paths["research_report"].write_text(json.dumps(report or _research_report()), encoding="utf-8")
    paths["pattern"].write_text(json.dumps({"ok": True}), encoding="utf-8")
    _write_jsonl(
        paths["elite_pool"],
        [
            {"primary_field_family": "analyst_quarterly_forecast", "structure_family_key": "family_a"},
            {"primary_field_family": "unknown", "structure_family_key": "family_unknown"},
        ],
    )
    _write_jsonl(
        paths["family_memory"],
        [
            {"structure_family_key": "family_a", "recommendation": "promote: strong seed family"},
            {"structure_family_key": "family_bad", "recommendation": "reject"},
        ],
    )
    _write_jsonl(
        paths["feedback"],
        [
            {"failure_label": "runtime_timeout"},
            {"failure_label": "low_sharpe"},
        ],
    )
    _write_jsonl(
        paths["quality"],
        [
            {"action": "reject", "quality_score": 0.1, "risk_score": 0.9},
            {"action": "observe", "quality_score": 0.4, "risk_score": 0.4},
        ],
    )
    _write_jsonl(paths["settings_plan"], [{"priority": "high"}])
    _write_jsonl(paths["combo_candidates"], [{"primary_field_family": "model_qes_score"}])


def test_missing_research_report_handled_safely(tmp_path):
    paths = _paths(tmp_path)
    for name, path in paths.items():
        if name != "research_report":
            if name in JSON_INPUTS:
                path.write_text("{}", encoding="utf-8")
            else:
                path.write_text("", encoding="utf-8")

    policy = build_generation_policy(paths=paths, seed=42)

    assert policy["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert policy["source_report_status"]["status"] == "missing"
    assert policy["policy_status"] == "blocked"
    assert policy["delay_generation_integration"] is True


def test_malformed_json_handled_safely(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{bad", encoding="utf-8")

    payload, status = safe_read_json(path)

    assert payload is None
    assert status["status"] == "malformed"
    assert "error" in status


def test_generation_policy_json_is_produced_by_cli(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    out = tmp_path / "generation_policy.json"
    command = [
        sys.executable,
        "generation_two/tools/build_generation_policy.py",
        "--research-report",
        str(paths["research_report"]),
        "--pattern",
        str(paths["pattern"]),
        "--elite-pool",
        str(paths["elite_pool"]),
        "--family-memory",
        str(paths["family_memory"]),
        "--feedback",
        str(paths["feedback"]),
        "--quality",
        str(paths["quality"]),
        "--settings-plan",
        str(paths["settings_plan"]),
        "--combo-candidates",
        str(paths["combo_candidates"]),
        "--out",
        str(out),
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Generation policy written" in result.stdout
    policy = json.loads(out.read_text(encoding="utf-8"))
    assert policy["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert policy["policy_version"] == "memory_aware_generation_policy_v1"


def test_blocked_policy_when_research_report_says_integration_delayed(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths, _research_report(delay=True))

    policy = build_generation_policy(paths=paths, seed=42)

    assert policy["policy_status"] == "blocked"
    assert policy["delay_generation_integration"] is True
    assert "generation integration should remain delayed" in policy["blocking_issues"]


def test_conservative_shares_when_elite_seeds_are_few(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths, _research_report(delay=False, elite_count=5, severe_count=0, reject_count=0))

    policy = build_generation_policy(paths=paths, seed=42)

    assert policy["mutation_share_recommendation"] <= 0.10
    assert any("elite seeds are fewer than 20" in reason for reason in policy["reasons"])


def test_unknown_field_family_is_reduced(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    policy = build_generation_policy(paths=paths, seed=42)

    assert "unknown" in policy["reduce_field_families"]
    assert "unknown" in policy["blocked_seed_families"]
    assert "unknown" not in policy["increase_field_families"]


def test_heavy_operator_cap_is_conservative_and_heavy_not_auto_increased(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    policy = build_generation_policy(paths=paths, seed=42)

    assert policy["max_heavy_operator_share"] <= 0.10
    assert "ts_corr" not in policy["increase_operators"]
    assert "trade_when" not in policy["increase_operators"]
    assert "group_rank" not in policy["increase_operators"]
    assert "ts_regression" in policy["reduce_operators"]


def test_safe_random_share_minimum_is_preserved(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    policy = build_generation_policy(paths=paths, seed=42)

    assert policy["safe_random_share_minimum"] >= 0.05


def test_planned_only_ab_hybrids_keep_low_share_and_no_direct_submission(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    policy = build_generation_policy(paths=paths, seed=42)

    assert policy["ab_hybrid_share_recommendation"] <= 0.05
    assert any("Do not submit A-B hybrid plans directly" in warning for warning in policy["risk_warnings"])


def test_settings_plans_recommend_small_experiment_only(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    policy = build_generation_policy(paths=paths, seed=42)

    assert policy["settings_variant_share_recommendation"] <= 0.03
    assert any("Do not run all settings variants at once" in warning for warning in policy["risk_warnings"])


def test_no_step4_runtime_generation_files_modified(tmp_path):
    runtime_files = [
        Path("generation_two/core/result_aware_generation.py"),
        Path("generation_two/core/controlled_ts_expression_builder.py"),
        Path("generation_two/core/mutation_engine.py"),
    ]
    before = {path: path.stat().st_mtime_ns for path in runtime_files}
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    build_generation_policy(paths=paths, seed=42)

    after = {path: path.stat().st_mtime_ns for path in runtime_files}
    assert after == before


def test_deterministic_output_when_seed_is_provided(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    first = build_generation_policy(paths=paths, seed=42)
    second = build_generation_policy(paths=paths, seed=42)

    assert first["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert first == second
