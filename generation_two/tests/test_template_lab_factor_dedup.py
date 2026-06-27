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
        sys.path.insert(0, module_path)

import build_template_lab_deduped_candidates as dedup_cli
from template_lab_factor_dedup import (
    build_template_lab_factor_dedup,
    field_family_for_field,
    parse_expression_features,
    similarity_score,
    write_template_lab_factor_dedup_outputs,
)


def _paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "evolved_candidates": tmp_path / "memory" / "template_lab_evolved_candidates.jsonl",
        "evolved_seed_pool": tmp_path / "memory" / "template_seed_pool_evolved.jsonl",
        "global_results": tmp_path / "memory" / "template_lab_global_results.csv",
        "dashboard_json": tmp_path / "memory" / "template_lab_mining_dashboard.json",
        "template_leaderboard": tmp_path / "memory" / "template_lab_template_leaderboard.csv",
        "field_leaderboard": tmp_path / "memory" / "template_lab_field_leaderboard.csv",
        "transform_leaderboard": tmp_path / "memory" / "template_lab_transform_leaderboard.csv",
        "balanced_queue": tmp_path / "memory" / "template_lab_balanced_queue.jsonl",
        "llm_recommendations": tmp_path / "memory" / "template_lab_llm_recommendations.json",
        "llm_context": tmp_path / "memory" / "template_lab_llm_context.json",
    }


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + ("\n" if rows else ""), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _candidate(candidate_id: str, expression: str, **overrides) -> dict:
    row = {
        "candidate_id": candidate_id,
        "template_id": "tpl_evolved_a",
        "parent_template_id": "tpl_parent_a",
        "expression": expression,
        "expression_pattern": expression,
        "field_list": [],
        "transform_list": [],
        "window_list": [],
        "priority": 1,
        "confidence": "medium",
        "rationale": "test",
        "risk_flags": [],
        "expected_behavior": "test",
        "provenance": {"created_by": "P8B", "recommendation_source": "manual_response"},
        "safe_to_simulate": True,
        "blocked_reason": "",
    }
    row.update(overrides)
    return row


def _write_fixture(tmp_path: Path, candidates: list[dict]) -> dict[str, Path]:
    paths = _paths(tmp_path)
    _write_jsonl(paths["evolved_candidates"], candidates)
    _write_jsonl(paths["evolved_seed_pool"], [{"template_id": "tpl_parent_a", "field_family": "analyst_normal_forecast"}])
    _write_json(paths["dashboard_json"], {"executive_summary": {"best_sharpe": 0.54}})
    _write_json(paths["llm_recommendations"], {"metadata": {"source": "rule_based_fallback"}})
    _write_json(paths["llm_context"], {"metadata": {}})
    _write_jsonl(paths["balanced_queue"], [{"queue_id": "template_lab_queue_1", "expression": "rank(ts_delta(other_field,10))"}])
    _write_csv(
        paths["global_results"],
        [
            {
                "queue_id": "q1",
                "template_id": "tpl_parent_a",
                "expression": "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))",
                "sharpe": "-0.2",
                "fitness": "-0.1",
                "turnover": "0.8",
                "drawdown": "0.25",
                "long_count": "100",
                "short_count": "50",
            }
        ],
        ["queue_id", "template_id", "expression", "sharpe", "fitness", "turnover", "drawdown", "long_count", "short_count"],
    )
    _write_csv(
        paths["template_leaderboard"],
        [
            {
                "template_id": "tpl_parent_a",
                "evidence_count": "3",
                "mean_sharpe": "-0.2",
                "max_sharpe": "0.1",
                "low_sharpe_rate": "1.0",
                "recommendation": "cool_down",
            }
        ],
        ["template_id", "evidence_count", "mean_sharpe", "max_sharpe", "low_sharpe_rate", "recommendation"],
    )
    _write_csv(
        paths["field_leaderboard"],
        [
            {"kind": "field", "name": "anl10_cpsnormal_increase_fy1", "samples": "3", "mean_sharpe": "-0.1", "max_sharpe": "0.3", "recommendation": "cool_down"},
            {"kind": "field", "name": "adv20", "samples": "2", "mean_sharpe": "0.1", "max_sharpe": "0.3", "recommendation": "insufficient_evidence"},
            {"kind": "field", "name": "close", "samples": "2", "mean_sharpe": "0.0", "max_sharpe": "0.2", "recommendation": "insufficient_evidence"},
        ],
        ["kind", "name", "samples", "mean_sharpe", "max_sharpe", "recommendation"],
    )
    _write_csv(
        paths["transform_leaderboard"],
        [
            {"kind": "transform", "name": "ts_zscore", "samples": "3", "mean_sharpe": "-0.1", "max_sharpe": "0.3", "recommendation": "cool_down"},
            {"kind": "transform", "name": "ts_rank", "samples": "2", "mean_sharpe": "0.2", "max_sharpe": "0.4", "recommendation": "insufficient_evidence"},
            {"kind": "window", "name": "window_20", "samples": "3", "mean_sharpe": "-0.1", "max_sharpe": "0.3", "recommendation": "cool_down"},
        ],
        ["kind", "name", "samples", "mean_sharpe", "max_sharpe", "recommendation"],
    )
    return paths


def _build(tmp_path: Path, candidates: list[dict], **overrides):
    paths = _write_fixture(tmp_path, candidates)
    kwargs = {**paths, "generated_at": "2026-01-01T00:00:00+00:00"}
    kwargs.update(overrides)
    return build_template_lab_factor_dedup(**kwargs)


def test_exact_duplicate_expression_removed(tmp_path):
    result = _build(
        tmp_path,
        [
            _candidate("a", "rank(ts_zscore(close,20))", priority=1),
            _candidate("b", "rank( ts_zscore( close , 20 ) )", priority=5),
        ],
    )

    assert result["state"]["removed_duplicates"] == 1
    assert result["audit_rows"][0]["dedup_status"] == "duplicate_removed"


def test_near_duplicate_expression_removed_when_similarity_threshold(tmp_path):
    result = _build(
        tmp_path,
        [
            _candidate("a", "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))"),
            _candidate("b", "rank(ts_zscore(anl10_cpsnormal_increase_fy1,60))"),
        ],
        near_duplicate_threshold=0.85,
    )

    assert result["state"]["removed_near_duplicates"] == 1


def test_expression_only_matching_is_not_the_only_merge_key():
    left = parse_expression_features("rank(ts_zscore(close,20))")
    right = parse_expression_features("rank(ts_zscore(open,20))")
    score = similarity_score({**left, "template_id": "a"}, {**right, "template_id": "b"})

    assert 0 < score < 1.0


def test_queue_id_isolation_assumptions_are_preserved(tmp_path):
    result = _build(
        tmp_path,
        [
            _candidate("same_expr_new_id", "rank(ts_delta(other_field,10))", queue_id="new_queue"),
            _candidate("other", "rank(ts_zscore(close,20))"),
        ],
    )
    row = next(row for row in result["deduped_candidates"] if row["candidate_id"] == "same_expr_new_id")

    assert row["ready_for_p9"] is True
    assert "existing_expression_seen" in row["p10_risk_flags"]


def test_field_family_parsing_examples():
    assert field_family_for_field("anl10_cpsnormal_increase_fy1") == "analyst_revision_estimate"
    assert field_family_for_field("anl14_actvalue_cfps_fy0") == "valuation_actual_value"
    assert field_family_for_field("adv20") == "liquidity_volume"
    assert field_family_for_field("close") == "price"
    assert field_family_for_field("returns") == "returns"
    assert field_family_for_field("mdl140_qes_sinc_comp") == "model_derived"


def test_transform_and_window_signatures_are_parsed():
    features = parse_expression_features("rank(ts_zscore(close,20))")

    assert features["transform_signature"] == "rank>ts_zscore"
    assert features["window_signature"] == "20"


def test_concentration_caps_remove_excess_candidates(tmp_path):
    expressions = [
        "rank(ts_zscore(close,5))",
        "rank(ts_rank(close,10))",
        "rank(ts_mean(close,20))",
        "rank(ts_delta(close,60))",
        "rank(decay_linear(close,20))",
    ]
    candidates = [_candidate(f"c{i}", expression, priority=i) for i, expression in enumerate(expressions)]
    result = _build(tmp_path, candidates, max_per_field=2, near_duplicate_threshold=1.0)

    assert result["state"]["removed_concentration"] >= 1


def test_historical_weak_template_adds_risk_flag_but_does_not_necessarily_block(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))")], near_duplicate_threshold=1.0)
    row = result["deduped_candidates"][0]

    assert "weak_template_history" in row["p10_risk_flags"]
    assert row["dedup_status"] == "weak_family_keep_cautious"


def test_unsafe_candidates_are_removed(tmp_path):
    result = _build(tmp_path, [_candidate("unsafe", "rank(ts_zscore(close,20)); import os")])

    assert result["state"]["removed_unsafe"] == 1
    assert not result["deduped_candidates"]


def test_p10_score_ranks_more_novel_lower_risk_candidates_higher(tmp_path):
    result = _build(
        tmp_path,
        [
            _candidate("weak", "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))"),
            _candidate("novel", "rank(ts_rank(returns,60))", parent_template_id="tpl_new", template_id="tpl_new"),
        ],
        near_duplicate_threshold=1.0,
    )
    rows = {row["candidate_id"]: row for row in result["deduped_candidates"]}

    assert rows["novel"]["p10_score"] > rows["weak"]["p10_score"]


def test_factor_family_index_is_written(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    outputs = write_template_lab_factor_dedup_outputs(
        result,
        out_candidates=tmp_path / "memory" / "deduped.jsonl",
        out_family_index=tmp_path / "memory" / "family.json",
        out_audit=tmp_path / "memory" / "audit.jsonl",
        out_state=tmp_path / "memory" / "state.json",
        out_report=tmp_path / "reports" / "report.md",
    )

    assert Path(outputs["family_index"]).exists()
    assert json.loads(Path(outputs["family_index"]).read_text(encoding="utf-8"))["families"]


def test_similarity_audit_is_written(tmp_path):
    result = _build(tmp_path, [_candidate("unsafe", "rank(ts_zscore(close,20)); import os")])
    outputs = write_template_lab_factor_dedup_outputs(
        result,
        out_candidates=tmp_path / "memory" / "deduped.jsonl",
        out_family_index=tmp_path / "memory" / "family.json",
        out_audit=tmp_path / "memory" / "audit.jsonl",
        out_state=tmp_path / "memory" / "state.json",
        out_report=tmp_path / "reports" / "report.md",
    )

    assert Path(outputs["similarity_audit"]).read_text(encoding="utf-8")


def test_deduped_candidates_include_ready_for_p9_true(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])

    assert result["deduped_candidates"][0]["ready_for_p9"] is True


def test_no_llm_api_worldquant_submit_poll_imports_or_calls_are_used():
    source = (ROOT / "generation_two" / "core" / "template_lab_factor_dedup.py").read_text(encoding="utf-8").lower()
    banned = [
        "import requests",
        "from requests",
        "import worldquant",
        "from worldquant",
        "submit_alpha(",
        "submit_alpha_client",
        "poll_simulation(",
        "brain_client",
        "openai",
    ]

    assert not any(token in source for token in banned)


def test_cli_writes_all_required_outputs(tmp_path):
    paths = _write_fixture(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    out_candidates = tmp_path / "memory" / "deduped.jsonl"
    out_family = tmp_path / "memory" / "family.json"
    out_audit = tmp_path / "memory" / "audit.jsonl"
    out_state = tmp_path / "memory" / "state.json"
    out_report = tmp_path / "reports" / "report.md"
    rc = dedup_cli.main(
        [
            "--evolved-candidates",
            str(paths["evolved_candidates"]),
            "--evolved-seed-pool",
            str(paths["evolved_seed_pool"]),
            "--global-results",
            str(paths["global_results"]),
            "--dashboard-json",
            str(paths["dashboard_json"]),
            "--template-leaderboard",
            str(paths["template_leaderboard"]),
            "--field-leaderboard",
            str(paths["field_leaderboard"]),
            "--transform-leaderboard",
            str(paths["transform_leaderboard"]),
            "--balanced-queue",
            str(paths["balanced_queue"]),
            "--llm-recommendations",
            str(paths["llm_recommendations"]),
            "--llm-context",
            str(paths["llm_context"]),
            "--out-candidates",
            str(out_candidates),
            "--out-family-index",
            str(out_family),
            "--out-audit",
            str(out_audit),
            "--out-state",
            str(out_state),
            "--out-report",
            str(out_report),
        ]
    )

    assert rc == 0
    assert out_candidates.exists()
    assert out_family.exists()
    assert out_audit.exists()
    assert out_state.exists()
    assert out_report.exists()
