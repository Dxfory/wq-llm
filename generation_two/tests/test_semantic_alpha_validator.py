import json
import subprocess
import sys
from pathlib import Path

from generation_two.core.semantic_alpha_validator import (
    validate_semantic_candidate,
    validate_semantic_expression,
)
from generation_two.tools.validate_semantic_alpha_candidates import (
    render_markdown,
    validate_semantic_alpha_candidates,
    write_jsonl,
    write_text,
)


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _candidate(**overrides):
    record = {
        "candidate_id": "candidate_001",
        "plan_id": "plan_001",
        "expression": "rank(ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 20))",
        "field_family": "analyst_quarterly_forecast",
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
    }
    record.update(overrides)
    return record


def test_safe_numeric_expression_passes():
    result = validate_semantic_expression("rank(ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 20))")

    assert result["status"] == "pass"
    assert result["reasons"] == []
    assert result["warnings"] == []


def test_boolean_operator_wrapped_as_numeric_signal_is_blocked():
    result = validate_semantic_expression("abs(and(anl10_cpsfy2_smart_ests_v2_2359, 10))")

    assert result["status"] == "blocked"
    assert "boolean_operator_used_as_numeric_signal:and" in result["reasons"]
    assert "numeric_wrapper_around_boolean_signal:abs" in result["reasons"]
    assert "boolean_gate_with_numeric_literal:and" in result["reasons"]


def test_nested_boolean_signal_is_blocked_even_when_ranked():
    result = validate_semantic_expression("ts_delta(rank(and(anl10_cpsfy1_smart_ests_v0_2384, 5)), 10)")

    assert result["status"] == "blocked"
    assert "boolean_operator_used_as_numeric_signal:and" in result["reasons"]
    assert "numeric_wrapper_around_boolean_signal:rank" in result["reasons"]


def test_invalid_field_is_blocked_by_default():
    result = validate_semantic_expression("rank(ts_mean(fnd44_cashflow_accruals, 10))")

    assert result["status"] == "blocked"
    assert "invalid_field:fnd44_cashflow_accruals" in result["reasons"]


def test_pure_model_qes_signal_requires_review_not_auto_promotion():
    result = validate_semantic_candidate(
        _candidate(
            candidate_id="model_qes",
            expression="ts_rank(mdl140_qes_sinc_comp, 20)",
            field_family="model_qes_score",
        )
    )

    assert result["status"] == "review"
    assert result["reasons"] == []
    assert "model_qes_pure_signal_review_required" in result["warnings"]
    assert result["manual_review_required"] is True
    assert result["auto_submit_allowed"] is False
    assert result["auto_simulate_allowed"] is False


def test_candidate_validation_prefers_proposed_variant_expression():
    result = validate_semantic_candidate(
        _candidate(
            expression="rank(ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 20))",
            proposed_variant_expression="abs(and(anl10_cpsfy2_smart_ests_v2_2359, 10))",
        )
    )

    assert result["expression"] == "abs(and(anl10_cpsfy2_smart_ests_v2_2359, 10))"
    assert result["status"] == "blocked"


def test_validate_semantic_alpha_candidates_safely_skips_malformed_rows(tmp_path):
    candidates = tmp_path / "candidates.jsonl"
    _write_jsonl(
        candidates,
        [
            _candidate(candidate_id="safe"),
            _candidate(candidate_id="unsafe", expression="abs(and(anl10_cpsfy2_smart_ests_v2_2359, 10))"),
            _candidate(candidate_id="review", expression="ts_rank(mdl140_qes_sinc_comp, 20)", field_family="model_qes_score"),
        ],
        extra_lines=["{bad-json", "[]"],
    )

    rows, summary = validate_semantic_alpha_candidates(candidates_path=candidates, seed=42)

    assert [row["status"] for row in rows] == ["pass", "blocked", "review"]
    assert summary["input_file_status"]["malformed_lines"] == 2
    assert summary["total_candidates_read"] == 3
    assert summary["status_distribution"] == {"blocked": 1, "pass": 1, "review": 1}
    assert all(row["auto_submit_allowed"] is False for row in rows)
    assert all(row["auto_simulate_allowed"] is False for row in rows)


def test_writes_jsonl_and_markdown_summary(tmp_path):
    candidates = tmp_path / "candidates.jsonl"
    out = tmp_path / "semantic_results.jsonl"
    summary_out = tmp_path / "semantic_summary.md"
    _write_jsonl(candidates, [_candidate(candidate_id="safe")])

    rows, summary = validate_semantic_alpha_candidates(candidates_path=candidates, seed=42)
    write_jsonl(out, rows)
    write_text(summary_out, render_markdown(summary))

    loaded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    markdown = summary_out.read_text(encoding="utf-8")
    assert loaded == rows
    assert "# Semantic Alpha Validation Summary" in markdown
    assert "No API, submission, simulation, database, or runtime generation action was performed." in markdown


def test_write_text_falls_back_when_tmp_file_is_denied(tmp_path, monkeypatch):
    out = tmp_path / "summary.md"
    original_write_text = Path.write_text

    def flaky_write_text(self, text, *args, **kwargs):
        if str(self).endswith(".tmp"):
            raise PermissionError("tmp denied")
        return original_write_text(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", flaky_write_text)

    write_text(out, "fallback summary\n")

    assert out.read_text(encoding="utf-8") == "fallback summary\n"


def test_cli_writes_sidecar_outputs_without_runtime_actions(tmp_path):
    candidates = tmp_path / "candidates.jsonl"
    out = tmp_path / "semantic_results.jsonl"
    summary_out = tmp_path / "semantic_summary.md"
    _write_jsonl(
        candidates,
        [
            _candidate(candidate_id="safe"),
            _candidate(candidate_id="unsafe", expression="abs(and(anl10_cpsfy2_smart_ests_v2_2359, 10))"),
        ],
    )

    completed = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/validate_semantic_alpha_candidates.py",
            "--candidates",
            str(candidates),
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

    assert "Semantic alpha validation results written" in completed.stdout
    assert out.exists()
    assert summary_out.exists()
    assert all(json.loads(line)["auto_submit_allowed"] is False for line in out.read_text(encoding="utf-8").splitlines())
