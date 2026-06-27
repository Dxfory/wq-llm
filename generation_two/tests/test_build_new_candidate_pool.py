import json
import subprocess
import sys
from pathlib import Path

from generation_two.tools.build_new_candidate_pool import (
    build_new_candidate_pool,
    render_markdown,
    safe_read_jsonl,
    write_jsonl,
    write_text,
)


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _semantic(**overrides):
    row = {
        "candidate_id": "seed_quality_plan_0001",
        "plan_id": "seed_quality_plan_0001",
        "source_alpha_id": "alpha_a",
        "expression": "rank(ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 20))",
        "field_family": "analyst_quarterly_forecast",
        "status": "pass",
        "reasons": [],
        "warnings": [],
        "manual_review_required": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
    }
    row.update(overrides)
    return row


def _plan(**overrides):
    row = {
        "plan_id": "seed_quality_plan_0001",
        "source_alpha_id": "alpha_a",
        "source_expression": "ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 10)",
        "proposed_variant_expression": "rank(ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 20))",
        "variant_type": "rank_wrap",
        "primary_field_family": "analyst quarterly forecast",
        "structure_family_key": "ts_rank(ANALYST_QUARTERLY_FORECAST_FIELD,LB_10)",
        "quality_score": 0.73,
        "risk_score": 0.22,
        "expected_effect": "Improve scale stability.",
        "source_action": "mutate_light",
        "planner_status": "planned_only",
        "do_not_submit_directly": True,
        "simulation_required": True,
    }
    row.update(overrides)
    return row


def test_build_candidate_pool_selects_only_semantic_pass_rows(tmp_path):
    semantic = tmp_path / "semantic.jsonl"
    plans = tmp_path / "plans.jsonl"
    _write_jsonl(
        semantic,
        [
            _semantic(candidate_id="pass_a", plan_id="plan_a", expression="rank(ts_rank(field_a, 20))"),
            _semantic(candidate_id="blocked", plan_id="plan_b", expression="rank(and(field_b, 10))", status="blocked", reasons=["boolean_operator_used_as_numeric_signal:and"]),
            _semantic(candidate_id="review", plan_id="plan_c", expression="ts_rank(mdl140_qes_sinc_comp, 20)", status="review", warnings=["model_qes_pure_signal_review_required"]),
        ],
    )
    _write_jsonl(
        plans,
        [
            _plan(plan_id="plan_a", source_alpha_id="alpha_a", quality_score=0.81, risk_score=0.2),
            _plan(plan_id="plan_b", source_alpha_id="alpha_b"),
            _plan(plan_id="plan_c", source_alpha_id="alpha_c"),
        ],
    )

    records, summary = build_new_candidate_pool(semantic_results=semantic, plans=plans, seed=42)

    assert len(records) == 1
    assert records[0]["source_semantic_candidate_id"] == "pass_a"
    assert records[0]["quality_score"] == 0.81
    assert records[0]["risk_score"] == 0.2
    assert summary["selected_candidate_count"] == 1
    assert summary["skipped_reason_distribution"]["semantic_status_blocked"] == 1
    assert summary["skipped_reason_distribution"]["semantic_status_review"] == 1


def test_candidate_pool_records_are_planned_only_and_not_runtime_queue(tmp_path):
    semantic = tmp_path / "semantic.jsonl"
    plans = tmp_path / "plans.jsonl"
    _write_jsonl(semantic, [_semantic()])
    _write_jsonl(plans, [_plan()])

    records, summary = build_new_candidate_pool(semantic_results=semantic, plans=plans, seed=42)

    row = records[0]
    assert row["candidate_pool_status"] == "planned_only"
    assert row["simulation_mode"] == "not_queued"
    assert row["manual_review_required"] is True
    assert row["do_not_submit_directly"] is True
    assert row["auto_submit_allowed"] is False
    assert row["auto_simulate_allowed"] is False
    assert summary["sidecar_only"] is True
    assert summary["auto_submit_allowed"] is False
    assert summary["auto_simulate_allowed"] is False


def test_duplicate_expressions_are_skipped_deterministically(tmp_path):
    semantic = tmp_path / "semantic.jsonl"
    plans = tmp_path / "plans.jsonl"
    _write_jsonl(
        semantic,
        [
            _semantic(candidate_id="first", plan_id="plan_1", expression="rank(ts_rank(field_a, 20))"),
            _semantic(candidate_id="second", plan_id="plan_2", expression=" rank( ts_rank( field_a , 20 ) ) "),
        ],
    )
    _write_jsonl(plans, [_plan(plan_id="plan_1"), _plan(plan_id="plan_2")])

    records, summary = build_new_candidate_pool(semantic_results=semantic, plans=plans, seed=42)

    assert [row["source_semantic_candidate_id"] for row in records] == ["first"]
    assert summary["skipped_reason_distribution"]["duplicate_expression"] == 1
    assert records[0]["created_at"] == "1970-01-01T00:00:00+00:00"


def test_rows_with_unsafe_auto_flags_are_skipped(tmp_path):
    semantic = tmp_path / "semantic.jsonl"
    plans = tmp_path / "plans.jsonl"
    _write_jsonl(semantic, [_semantic(auto_submit_allowed=True), _semantic(candidate_id="auto_sim", plan_id="plan_2", auto_simulate_allowed=True)])
    _write_jsonl(plans, [_plan(), _plan(plan_id="plan_2")])

    records, summary = build_new_candidate_pool(semantic_results=semantic, plans=plans, seed=42)

    assert records == []
    assert summary["skipped_reason_distribution"]["semantic_auto_submit_allowed_true"] == 1
    assert summary["skipped_reason_distribution"]["semantic_auto_simulate_allowed_true"] == 1


def test_safe_reader_skips_malformed_jsonl(tmp_path):
    path = tmp_path / "bad.jsonl"
    _write_jsonl(path, [{"ok": 1}], extra_lines=["{bad", "[]"])

    rows, status = safe_read_jsonl(path)

    assert rows == [{"ok": 1}]
    assert status["status"] == "ok"
    assert status["malformed_lines"] == 2


def test_writes_jsonl_and_markdown_summary(tmp_path):
    semantic = tmp_path / "semantic.jsonl"
    plans = tmp_path / "plans.jsonl"
    out = tmp_path / "new_candidate_pool.jsonl"
    summary_out = tmp_path / "new_candidate_pool_summary.md"
    _write_jsonl(semantic, [_semantic()])
    _write_jsonl(plans, [_plan()])

    records, summary = build_new_candidate_pool(semantic_results=semantic, plans=plans, seed=42)
    write_jsonl(out, records)
    write_text(summary_out, render_markdown(summary))

    assert [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] == records
    markdown = summary_out.read_text(encoding="utf-8")
    assert "# New Candidate Pool Summary" in markdown
    assert "No API, submission, simulation, database, or runtime generation action was performed." in markdown


def test_cli_writes_sidecar_outputs(tmp_path):
    semantic = tmp_path / "semantic.jsonl"
    plans = tmp_path / "plans.jsonl"
    out = tmp_path / "new_candidate_pool.jsonl"
    summary_out = tmp_path / "new_candidate_pool_summary.md"
    _write_jsonl(semantic, [_semantic()])
    _write_jsonl(plans, [_plan()])

    completed = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/build_new_candidate_pool.py",
            "--semantic-results",
            str(semantic),
            "--plans",
            str(plans),
            "--out",
            str(out),
            "--summary-out",
            str(summary_out),
            "--seed",
            "42",
        ],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        capture_output=True,
        check=True,
    )

    assert "New candidate pool written" in completed.stdout
    assert out.exists()
    assert summary_out.exists()
    assert all(json.loads(line)["auto_submit_allowed"] is False for line in out.read_text(encoding="utf-8").splitlines())
