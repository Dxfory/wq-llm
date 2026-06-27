from __future__ import annotations

import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, str(module_path))

import build_template_lab_evolved_candidates as evolution_cli
from template_lab_template_evolution import (
    build_template_lab_evolution,
    is_safe_expression,
    mutate_transforms,
    mutate_windows,
    validate_recommendations_for_evolution,
    write_template_lab_evolution_outputs,
)


def _paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "recommendations": tmp_path / "memory" / "template_lab_llm_recommendations.json",
        "llm_context": tmp_path / "memory" / "template_lab_llm_context.json",
        "dashboard_json": tmp_path / "memory" / "template_lab_mining_dashboard.json",
        "global_results": tmp_path / "memory" / "template_lab_global_results.csv",
        "template_leaderboard": tmp_path / "memory" / "template_lab_template_leaderboard.csv",
        "field_leaderboard": tmp_path / "memory" / "template_lab_field_leaderboard.csv",
        "transform_leaderboard": tmp_path / "memory" / "template_lab_transform_leaderboard.csv",
        "seed_pool": tmp_path / "config" / "template_seed_pool.jsonl",
        "balanced_queue": tmp_path / "memory" / "template_lab_balanced_queue.jsonl",
    }


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _recommendations(**overrides) -> dict:
    data = {
        "metadata": {"source": "rule_based_fallback", "schema_version": "p8a_v1"},
        "safety": {"submit_alpha": False, "worldquant_api_call": False, "db_write": False, "requires_human_review": True},
        "template_actions": [
            {
                "template_id": "tpl_a",
                "action": "mutate",
                "confidence": "high",
                "reason": "relative bright spot",
                "evidence": {"sample_count": 2, "best_sharpe": 0.54, "best_fitness": 0.11, "quality_reject_count": 2},
            },
            {
                "template_id": "tpl_weak",
                "action": "cool_down",
                "confidence": "medium",
                "reason": "repeated low_sharpe",
                "evidence": {"sample_count": 3, "best_sharpe": 0.1, "best_fitness": 0.01, "quality_reject_count": 3},
            },
        ],
        "field_actions": [
            {"field": "good_field", "action": "explore_more", "confidence": "medium", "reason": "best field"},
            {"field": "bad_field", "action": "cool_down", "confidence": "medium", "reason": "weak field"},
        ],
        "transform_actions": [],
        "candidate_template_ideas": [
            {
                "idea_id": "idea_001",
                "base_template_id": "tpl_a",
                "proposed_expression_pattern": "rank(ts_zscore(good_field,5))",
                "fields": ["good_field"],
                "transforms": ["rank", "ts_zscore"],
                "windows": ["5"],
                "rationale": "controlled mutation",
                "risk_flags": ["weak_evidence"],
                "expected_behavior": "test smoother field",
                "priority": 1,
            }
        ],
    }
    data.update(overrides)
    return data


def _seed_rows() -> list[dict]:
    return [
        {
            "template_id": "tpl_a",
            "template_expression": "rank(ts_zscore(FIELD, LOOKBACK))",
            "operator_family": ["rank", "ts_zscore"],
            "default_lookbacks": [5, 20],
            "status": "active",
            "base_weight": 1.0,
        },
        {
            "template_id": "tpl_weak",
            "template_expression": "rank(ts_mean(FIELD, LOOKBACK))",
            "operator_family": ["rank", "ts_mean"],
            "default_lookbacks": [10, 20],
            "status": "active",
            "base_weight": 1.0,
        },
        {
            "template_id": "tpl_promote",
            "template_expression": "rank(ts_delta(FIELD, LOOKBACK))",
            "operator_family": ["rank", "ts_delta"],
            "default_lookbacks": [10],
            "status": "active",
            "base_weight": 1.0,
        },
    ]


def _write_fixture(tmp_path: Path, recommendations: dict | None = None) -> dict[str, Path]:
    paths = _paths(tmp_path)
    _write_json(paths["recommendations"], recommendations or _recommendations())
    _write_json(paths["llm_context"], {"template_performance_summary": []})
    _write_json(paths["dashboard_json"], {"executive_summary": {"best_sharpe": 0.54}})
    _write_jsonl(paths["seed_pool"], _seed_rows())
    _write_jsonl(paths["balanced_queue"], [{"queue_id": "existing", "expression": "rank(ts_zscore(good_field,5))"}])
    _write_csv(
        paths["global_results"],
        [{"queue_id": "q1", "expression": "rank(ts_delta(other_field,10))"}],
        ["queue_id", "expression"],
    )
    _write_csv(
        paths["template_leaderboard"],
        [
            {"template_id": "tpl_a", "evidence_count": 2, "quality_reject_count": 2, "max_sharpe": 0.54, "max_fitness": 0.11},
            {"template_id": "tpl_weak", "evidence_count": 3, "quality_reject_count": 3, "max_sharpe": 0.1, "max_fitness": 0.01},
            {"template_id": "tpl_promote", "evidence_count": 3, "quality_reject_count": 0, "max_sharpe": 1.3, "max_fitness": 1.1},
        ],
        ["template_id", "evidence_count", "quality_reject_count", "max_sharpe", "max_fitness"],
    )
    _write_csv(paths["field_leaderboard"], [], ["kind", "name"])
    _write_csv(paths["transform_leaderboard"], [], ["kind", "name"])
    return paths


def _build(tmp_path: Path, recommendations: dict | None = None, **overrides):
    paths = _write_fixture(tmp_path, recommendations)
    values = {**paths, "generated_at": "2026-01-01T00:00:00+00:00", "min_evidence": 3, "max_candidates": 20}
    values.update(overrides)
    return build_template_lab_evolution(**values)


def test_loads_valid_recommendations_and_writes_outputs(tmp_path):
    result = _build(tmp_path)
    outputs = write_template_lab_evolution_outputs(
        result,
        out_seed_pool=tmp_path / "memory" / "seed_evolved.jsonl",
        out_candidates=tmp_path / "memory" / "candidates.jsonl",
        out_state=tmp_path / "memory" / "state.json",
        out_report=tmp_path / "reports" / "report.md",
    )

    assert Path(outputs["evolved_seed_pool"]).exists()
    assert Path(outputs["evolved_candidates"]).exists()
    assert result["state"]["evolved_templates_written"] == 3


def test_rejects_unsafe_submit_alpha_true(tmp_path):
    rec = _recommendations(safety={"submit_alpha": True, "worldquant_api_call": False, "db_write": False})
    result = _build(tmp_path, rec)

    assert "safety.submit_alpha_true" in result["state"]["safety_violations"]
    assert result["state"]["evolved_candidates_written"] == 0


def test_rejects_direct_worldquant_api_instruction(tmp_path):
    rec = _recommendations()
    rec["candidate_template_ideas"][0]["rationale"] = "Call WorldQuant API directly"
    violations = validate_recommendations_for_evolution(rec)

    assert any("worldquant api" in item for item in violations)


def test_rule_based_fallback_caps_confidence_and_avoids_aggressive_promotion(tmp_path):
    rec = _recommendations(
        template_actions=[
            {
                "template_id": "tpl_promote",
                "action": "promote",
                "confidence": "high",
                "reason": "strong",
                "evidence": {"sample_count": 3, "quality_reject_count": 0},
            }
        ]
    )
    result = _build(tmp_path, rec)
    row = next(row for row in result["evolved_seed_pool"] if row["template_id"] == "tpl_promote")

    assert row["confidence"] == "medium"
    assert row["weight_after"] <= 1.04


def test_low_evidence_templates_are_not_over_promoted(tmp_path):
    rec = _recommendations(
        metadata={"source": "manual_response"},
        template_actions=[
            {
                "template_id": "tpl_a",
                "action": "promote",
                "confidence": "high",
                "reason": "promote",
                "evidence": {"sample_count": 1, "quality_reject_count": 0},
            }
        ],
    )
    result = _build(tmp_path, rec)
    row = next(row for row in result["evolved_seed_pool"] if row["template_id"] == "tpl_a")

    assert row["weight_after"] <= 1.04
    assert row["weight_change_reason"] == "promotion_capped_due_to_low_evidence_or_fallback"


def test_cool_down_action_reduces_weight(tmp_path):
    result = _build(tmp_path)
    row = next(row for row in result["evolved_seed_pool"] if row["template_id"] == "tpl_weak")

    assert row["status"] == "cooldown"
    assert row["weight_after"] < row["weight_before"]


def test_promote_increases_weight_only_when_evidence_sufficient(tmp_path):
    rec = _recommendations(
        metadata={"source": "manual_response"},
        template_actions=[
            {
                "template_id": "tpl_promote",
                "action": "promote",
                "confidence": "high",
                "reason": "sufficient evidence",
                "evidence": {"sample_count": 3, "quality_reject_count": 0},
            }
        ],
    )
    result = _build(tmp_path, rec)
    row = next(row for row in result["evolved_seed_pool"] if row["template_id"] == "tpl_promote")

    assert row["weight_after"] > row["weight_before"]
    assert row["weight_change_reason"] == "promotion_with_sufficient_evidence"


def test_candidate_template_ideas_are_converted_into_candidate_rows(tmp_path):
    rec = _recommendations()
    rec["candidate_template_ideas"][0]["proposed_expression_pattern"] = "rank(ts_zscore(good_field,7))"
    result = _build(tmp_path, rec)

    assert result["evolved_candidates"]
    assert result["evolved_candidates"][0]["parent_template_id"] == "tpl_a"
    assert result["evolved_candidates"][0]["safe_to_simulate"] is True


def test_unsafe_expression_strings_are_blocked(tmp_path):
    rec = _recommendations()
    rec["candidate_template_ideas"][0]["proposed_expression_pattern"] = "rank(ts_zscore(good_field,5)); import os"
    result = _build(tmp_path, rec)

    assert result["state"]["safety_violations"]
    assert result["state"]["evolved_candidates_written"] == 0


def test_duplicate_expression_candidates_are_removed(tmp_path):
    result = _build(tmp_path)

    assert any(row["blocked_reason"] == "duplicate_expression" for row in result["blocked_candidates"])


def test_field_cooldown_list_is_respected(tmp_path):
    rec = _recommendations()
    rec["candidate_template_ideas"][0]["fields"] = ["bad_field"]
    rec["candidate_template_ideas"][0]["proposed_expression_pattern"] = "rank(ts_zscore(bad_field,7))"
    result = _build(tmp_path, rec)

    assert all("bad_field" not in row["expression"] for row in result["evolved_candidates"])


def test_mutation_engine_mutates_windows_conservatively():
    assert mutate_windows(["5"]) == ["10", "20"]
    assert mutate_windows(["10"]) == ["5", "20", "60"]
    assert mutate_windows(["60"]) == ["20"]


def test_mutation_engine_mutates_transforms_conservatively():
    assert mutate_transforms(["ts_mean"]) == ["ts_delta"]
    assert mutate_transforms(["ts_zscore"]) == ["ts_rank"]
    assert mutate_transforms(["rank"]) == []


def test_output_includes_provenance_and_risk_flags(tmp_path):
    rec = _recommendations()
    rec["candidate_template_ideas"][0]["proposed_expression_pattern"] = "rank(ts_zscore(good_field,7))"
    result = _build(tmp_path, rec)
    row = result["evolved_candidates"][0]

    assert row["provenance"]["created_by"] == "P8B"
    assert "weak_evidence" in row["risk_flags"]
    assert "rule_based_fallback" in row["risk_flags"]


def test_no_worldquant_client_submit_poll_or_submit_alpha_imports_are_used():
    core_source = (ROOT / "generation_two" / "core" / "template_lab_template_evolution.py").read_text(encoding="utf-8")
    tool_source = (ROOT / "generation_two" / "tools" / "build_template_lab_evolved_candidates.py").read_text(encoding="utf-8")
    combined = core_source + "\n" + tool_source

    assert "WorldQuantBrain" not in combined
    assert "BrainClient" not in combined
    assert "run_template_lab_batch_cycle" not in combined
    assert "run_template_lab_simulation_stateful" not in combined
    assert "submit_alpha(" not in combined
    assert "/submit" not in combined
    assert not hasattr(evolution_cli, "run_template_lab_batch_cycle")


def test_no_db_write_or_gui_step_runtime_modifications(tmp_path):
    result = _build(tmp_path)
    assurance = result["state"]["assurance"]

    assert assurance["db_modified"] is False
    assert assurance["gui_step4_step5_step6_modified"] is False
    assert assurance["alpha_factory_runtime_modified"] is False
    assert is_safe_expression("rank(ts_zscore(good_field,20))") == (True, "")
