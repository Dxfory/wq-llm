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

import build_template_lab_llm_context as context_cli
from template_lab_llm_context import build_template_lab_llm_context, render_llm_context_markdown, write_template_lab_llm_context


GLOBAL_COLUMNS = [
    "queue_id",
    "chunk_id",
    "candidate_id",
    "template_id",
    "alpha_id",
    "expression",
    "bridge_status",
    "quality_decision",
    "quality_reason",
    "sharpe",
    "fitness",
    "returns",
    "turnover",
    "drawdown",
    "margin",
    "long_count",
    "short_count",
    "simulation_status",
    "source_file",
]


def _paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "dashboard_json": tmp_path / "memory" / "template_lab_mining_dashboard.json",
        "dashboard_md": tmp_path / "reports" / "template_lab_mining_dashboard.md",
        "global_results": tmp_path / "memory" / "template_lab_global_results.csv",
        "template_leaderboard": tmp_path / "memory" / "template_lab_template_leaderboard.csv",
        "field_leaderboard": tmp_path / "memory" / "template_lab_field_leaderboard.csv",
        "transform_leaderboard": tmp_path / "memory" / "template_lab_transform_leaderboard.csv",
        "auto_loop_state": tmp_path / "memory" / "template_lab_auto_loop_state.json",
        "auto_loop_summary": tmp_path / "reports" / "template_lab_auto_loop_summary.md",
    }


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_fixture(tmp_path: Path) -> dict[str, Path]:
    paths = _paths(tmp_path)
    dashboard = {
        "executive_summary": {
            "total_unique_queue_ids_observed": 4,
            "simulation_successes": 3,
            "quality_reject_count": 3,
            "submit_review_count": 0,
            "unknown_review_count": 0,
            "completed_missing_metrics_count": 1,
            "best_sharpe": 0.54,
            "best_fitness": 0.19,
        },
        "current_run_state": {
            "current_chunk": "balanced_0004",
            "stopped_reason": "running",
            "cycles_run": 5,
            "p6_safe_to_continue": True,
        },
        "risk_hygiene": {"rows_with_alpha_id_but_missing_metrics": 1, "expression_only_collision_warnings": 1},
        "recommendation": {
            "action": "Run fetch-missing-alpha-details for completed rows missing metrics: q4",
            "next_command": "python generation_two\\tools\\run_template_lab_batch_cycle.py --chunk-id balanced_0004 --fetch-missing-alpha-details --max-poll 5 --verbose",
        },
    }
    paths["dashboard_json"].parent.mkdir(parents=True, exist_ok=True)
    paths["dashboard_json"].write_text(json.dumps(dashboard), encoding="utf-8")
    paths["dashboard_md"].parent.mkdir(parents=True, exist_ok=True)
    paths["dashboard_md"].write_text("# Dashboard\n", encoding="utf-8")
    paths["auto_loop_state"].write_text(json.dumps({"current_chunk": "balanced_0004", "stopped_reason": "running"}), encoding="utf-8")
    paths["auto_loop_summary"].write_text("summary", encoding="utf-8")
    _write_csv(
        paths["global_results"],
        [
            _global_row("q1", "tpl_a", "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))", 0.54, 0.11, 0.0717),
            _global_row("q2", "tpl_b", "rank(ts_delta(anl14_actvalue_cfps_fy0,10))", 0.42, 0.19, 0.0706),
            _global_row("q3", "tpl_weak", "rank(ts_mean(anl10_cpsfq1_pred_surps_v2_2364,10))", -0.6, -0.3, -0.08),
            _global_row("q4", "tpl_missing", "rank(ts_rank(anl10_cpsfq1_pred_surps_v2_2364,10))", "", "", "", alpha_id="alpha_missing"),
        ],
        GLOBAL_COLUMNS,
    )
    _write_csv(
        paths["template_leaderboard"],
        [
            {
                "template_id": "tpl_a",
                "total_candidates_observed": 2,
                "simulated_success_count": 1,
                "quality_reject_count": 1,
                "submit_review_count": 0,
                "lifecycle_neutral_count": 0,
                "mean_sharpe": 0.54,
                "max_sharpe": 0.54,
                "mean_fitness": 0.11,
                "max_fitness": 0.11,
                "positive_sharpe_rate": 1,
                "positive_fitness_rate": 1,
                "low_sharpe_rate": 1,
                "evidence_count": 1,
                "recommendation": "insufficient_evidence",
            },
            {
                "template_id": "tpl_weak",
                "total_candidates_observed": 3,
                "simulated_success_count": 3,
                "quality_reject_count": 3,
                "submit_review_count": 0,
                "lifecycle_neutral_count": 0,
                "mean_sharpe": -0.2,
                "max_sharpe": 0.1,
                "mean_fitness": -0.05,
                "max_fitness": 0.01,
                "positive_sharpe_rate": 0.333,
                "positive_fitness_rate": 0.333,
                "low_sharpe_rate": 1,
                "evidence_count": 3,
                "recommendation": "retire_candidate",
            },
        ],
        [
            "template_id",
            "total_candidates_observed",
            "simulated_success_count",
            "quality_reject_count",
            "submit_review_count",
            "lifecycle_neutral_count",
            "mean_sharpe",
            "max_sharpe",
            "mean_fitness",
            "max_fitness",
            "positive_sharpe_rate",
            "positive_fitness_rate",
            "low_sharpe_rate",
            "evidence_count",
            "recommendation",
        ],
    )
    _write_csv(
        paths["field_leaderboard"],
        [
            _leader_row("field", "anl10_cpsnormal_increase_fy1", 3, 0.43, 0.54, 0.09, 0.11, "q1", "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))"),
            _leader_row("field", "anl10_cpsfq1_pred_surps_v2_2364", 3, -0.2, 0.09, -0.04, 0.01, "q4", "rank(ts_rank(anl10_cpsfq1_pred_surps_v2_2364,10))"),
        ],
        ["kind", "name", "samples", "mean_sharpe", "max_sharpe", "mean_fitness", "max_fitness", "quality_reject_count", "submit_review_count", "best_queue_id", "best_expression", "recommendation"],
    )
    _write_csv(
        paths["transform_leaderboard"],
        [
            _leader_row("transform", "ts_zscore", 3, 0.4, 0.54, 0.1, 0.19, "q1", "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))"),
            _leader_row("transform", "ts_mean", 3, -0.2, 0.1, -0.05, 0.01, "q3", "rank(ts_mean(anl10_cpsfq1_pred_surps_v2_2364,10))"),
            _leader_row("window", "window_20", 2, 0.48, 0.54, 0.15, 0.19, "q1", "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))"),
        ],
        ["kind", "name", "samples", "mean_sharpe", "max_sharpe", "mean_fitness", "max_fitness", "quality_reject_count", "submit_review_count", "best_queue_id", "best_expression", "recommendation"],
    )
    return paths


def _global_row(queue_id, template_id, expression, sharpe, fitness, returns, *, alpha_id=None):
    return {
        "queue_id": queue_id,
        "chunk_id": "balanced_0004",
        "candidate_id": f"cand_{queue_id}",
        "template_id": template_id,
        "alpha_id": alpha_id or f"alpha_{queue_id}",
        "expression": expression,
        "bridge_status": "simulated_success",
        "quality_decision": "quality_reject" if sharpe != "" else "retry_or_ignore",
        "quality_reason": "low_sharpe" if sharpe != "" else "completed_missing_metrics",
        "sharpe": sharpe,
        "fitness": fitness,
        "returns": returns,
        "turnover": 0.2 if sharpe != "" else "",
        "drawdown": 0.1 if sharpe != "" else "",
        "margin": 0.001 if sharpe != "" else "",
        "simulation_status": "simulation_succeeded",
    }


def _leader_row(kind, name, samples, mean_sharpe, max_sharpe, mean_fitness, max_fitness, queue_id, expression):
    return {
        "kind": kind,
        "name": name,
        "samples": samples,
        "mean_sharpe": mean_sharpe,
        "max_sharpe": max_sharpe,
        "mean_fitness": mean_fitness,
        "max_fitness": max_fitness,
        "quality_reject_count": samples,
        "submit_review_count": 0,
        "best_queue_id": queue_id,
        "best_expression": expression,
        "recommendation": "keep_testing",
    }


def _build(tmp_path: Path, **overrides):
    paths = _write_fixture(tmp_path)
    values = {**paths, "top_n": 2, "min_evidence": 3, "generated_at": "2026-01-01T00:00:00+00:00"}
    values.update(overrides)
    return build_template_lab_llm_context(**values)


def test_reads_dashboard_json_and_leaderboard_csvs(tmp_path):
    context = _build(tmp_path)

    assert context["metadata"]["total_candidates_observed"] == 4
    assert context["metadata"]["best_sharpe"] == 0.54
    assert context["template_performance_summary"]
    assert context["field_performance_summary"]
    assert context["transform_window_summary"]


def test_produces_required_json_sections(tmp_path):
    context = _build(tmp_path)

    for key in [
        "metadata",
        "current_system_state",
        "top_alpha_samples",
        "template_performance_summary",
        "field_performance_summary",
        "transform_window_summary",
        "failure_patterns",
        "exploration_hypotheses",
        "avoid_list",
        "llm_task_brief_for_p8a",
        "machine_readable_recommendations",
    ]:
        assert key in context


def test_produces_markdown_report(tmp_path):
    context = _build(tmp_path)
    outputs = write_template_lab_llm_context(
        context,
        out_json=tmp_path / "memory" / "context.json",
        out_md=tmp_path / "reports" / "context.md",
    )

    assert Path(outputs["json"]).exists()
    assert Path(outputs["markdown"]).exists()
    assert "Template Lab LLM Context" in render_llm_context_markdown(context)


def test_top_sorting_works(tmp_path):
    context = _build(tmp_path, top_n=2)

    assert context["top_alpha_samples"]["top_by_sharpe"][0]["queue_id"] == "q1"
    assert context["top_alpha_samples"]["top_by_fitness"][0]["queue_id"] == "q2"
    assert context["top_alpha_samples"]["worst_by_sharpe"][0]["queue_id"] == "q3"


def test_low_evidence_templates_are_not_over_promoted(tmp_path):
    context = _build(tmp_path)
    tpl_a = next(row for row in context["template_performance_summary"] if row["template_id"] == "tpl_a")

    assert tpl_a["samples"] == 1
    assert tpl_a["LLM_context_label"] == "promising_but_insufficient"
    assert "only 1/3" in tpl_a["interpretation"]


def test_failure_patterns_include_low_sharpe(tmp_path):
    context = _build(tmp_path)
    patterns = {row["pattern"]: row for row in context["failure_patterns"]}

    assert "low_sharpe" in patterns
    assert patterns["low_sharpe"]["count"] == 3


def test_avoid_list_cools_down_weak_templates_only_with_enough_evidence(tmp_path):
    context = _build(tmp_path)

    assert "tpl_weak" in context["avoid_list"]["templates_to_cool_down"]
    assert "tpl_a" not in context["avoid_list"]["templates_to_cool_down"]


def test_field_and_transform_summaries_are_included(tmp_path):
    context = _build(tmp_path)

    fields = {row["name"]: row for row in context["field_performance_summary"]}
    transforms = {row["name"]: row for row in context["transform_window_summary"]}
    assert fields["anl10_cpsnormal_increase_fy1"]["suggested_action"] == "explore_more"
    assert transforms["ts_zscore"]["suggested_action"] == "explore_more"


def test_missing_optional_files_do_not_crash(tmp_path):
    paths = _write_fixture(tmp_path)
    paths["auto_loop_summary"].unlink()

    context = build_template_lab_llm_context(**paths, generated_at="2026-01-01T00:00:00+00:00")

    assert context["input_warnings"]
    assert context["metadata"]["total_candidates_observed"] == 4


def test_malformed_numeric_values_are_handled(tmp_path):
    paths = _write_fixture(tmp_path)
    rows = list(csv.DictReader(paths["global_results"].open("r", encoding="utf-8")))
    rows[0]["sharpe"] = "not-a-number"
    _write_csv(paths["global_results"], rows, GLOBAL_COLUMNS)

    context = build_template_lab_llm_context(**paths, generated_at="2026-01-01T00:00:00+00:00")

    assert context["top_alpha_samples"]["top_by_sharpe"][0]["queue_id"] == "q2"


def test_dashboard_json_and_global_csv_are_required(tmp_path):
    paths = _paths(tmp_path)

    try:
        build_template_lab_llm_context(**paths)
    except FileNotFoundError as exc:
        assert "dashboard JSON" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")


def test_no_api_client_or_submit_poll_imports_are_used():
    core_source = (ROOT / "generation_two" / "core" / "template_lab_llm_context.py").read_text(encoding="utf-8")
    tool_source = (ROOT / "generation_two" / "tools" / "build_template_lab_llm_context.py").read_text(encoding="utf-8")
    combined = core_source + "\n" + tool_source

    assert "WorldQuantBrain" not in combined
    assert "BrainClient" not in combined
    assert "run_template_lab_batch_cycle" not in combined
    assert "run_template_lab_simulation_stateful" not in combined
    assert "/alphas" not in combined
    assert "/submit" not in combined
    assert not hasattr(context_cli, "run_template_lab_batch_cycle")
