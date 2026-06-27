import json
import subprocess
import sys
from pathlib import Path

from generation_two.tools.refresh_field_family_labels import (
    refresh_field_family_labels,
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


def _candidate(**overrides):
    row = {
        "new_candidate_id": "new_candidate_0001",
        "plan_id": "plan_001",
        "expression": "ts_zscore(anl10_cpsnormal_increase_fy1, 50)",
        "field_family": "analyst normal forecast",
        "candidate_pool_status": "planned_only",
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
    }
    row.update(overrides)
    return row


def test_refreshes_human_label_to_canonical_classifier_family(tmp_path):
    candidates = tmp_path / "new_candidate_pool.jsonl"
    _write_jsonl(candidates, [_candidate()])

    rows, summary = refresh_field_family_labels(candidates=candidates, seed=42)

    assert len(rows) == 1
    row = rows[0]
    assert row["record_id"] == "new_candidate_0001"
    assert row["fields"] == ["anl10_cpsnormal_increase_fy1"]
    assert row["old_field_family"] == "analyst normal forecast"
    assert row["canonical_field_family"] == "analyst_normal_forecast"
    assert row["field_family_changed"] is True
    assert summary["changed_count"] == 1
    assert summary["canonical_field_family_distribution"] == {"analyst_normal_forecast": 1}


def test_keeps_already_canonical_family_unchanged(tmp_path):
    candidates = tmp_path / "new_candidate_pool.jsonl"
    _write_jsonl(candidates, [_candidate(field_family="analyst_normal_forecast")])

    rows, summary = refresh_field_family_labels(candidates=candidates, seed=42)

    assert rows[0]["field_family_changed"] is False
    assert summary["changed_count"] == 0


def test_model_qes_label_is_canonicalized_from_expression(tmp_path):
    candidates = tmp_path / "new_candidate_pool.jsonl"
    _write_jsonl(
        candidates,
        [
            _candidate(
                new_candidate_id="new_candidate_0002",
                expression="ts_rank(mdl140_qes_sinc_comp, 20)",
                field_family="model/qes score",
            )
        ],
    )

    rows, summary = refresh_field_family_labels(candidates=candidates, seed=42)

    assert rows[0]["fields"] == ["mdl140_qes_sinc_comp"]
    assert rows[0]["canonical_field_family"] == "model_qes_score"
    assert rows[0]["field_family_changed"] is True
    assert summary["canonical_field_family_distribution"] == {"model_qes_score": 1}


def test_unknown_fields_are_reported_for_review(tmp_path):
    candidates = tmp_path / "new_candidate_pool.jsonl"
    _write_jsonl(
        candidates,
        [
            _candidate(
                new_candidate_id="unknown",
                expression="rank(community_corr_weighted_score)",
                field_family="unknown",
            )
        ],
    )

    rows, summary = refresh_field_family_labels(candidates=candidates, seed=42)

    assert rows[0]["canonical_field_family"] == "unknown"
    assert rows[0]["unknown_fields"] == ["community_corr_weighted_score"]
    assert "community_corr_weighted_score" in summary["unknown_field_examples"]
    assert summary["review_count"] == 1


def test_auto_flags_are_preserved_false_and_unsafe_rows_are_marked_review(tmp_path):
    candidates = tmp_path / "new_candidate_pool.jsonl"
    _write_jsonl(candidates, [_candidate(auto_simulate_allowed=True)])

    rows, summary = refresh_field_family_labels(candidates=candidates, seed=42)

    assert rows[0]["auto_submit_allowed"] is False
    assert rows[0]["auto_simulate_allowed"] is False
    assert "input_auto_simulate_allowed_true" in rows[0]["review_reasons"]
    assert summary["review_count"] == 1


def test_safe_reader_skips_malformed_jsonl(tmp_path):
    path = tmp_path / "bad.jsonl"
    _write_jsonl(path, [{"ok": 1}], extra_lines=["{bad", "[]"])

    rows, status = safe_read_jsonl(path)

    assert rows == [{"ok": 1}]
    assert status["status"] == "ok"
    assert status["malformed_lines"] == 2


def test_writes_jsonl_and_markdown_summary(tmp_path):
    candidates = tmp_path / "new_candidate_pool.jsonl"
    out = tmp_path / "field_family_label_refresh.jsonl"
    summary_out = tmp_path / "field_family_label_refresh_summary.md"
    _write_jsonl(candidates, [_candidate()])

    rows, summary = refresh_field_family_labels(candidates=candidates, seed=42)
    write_jsonl(out, rows)
    write_text(summary_out, render_markdown(summary))

    assert [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] == rows
    markdown = summary_out.read_text(encoding="utf-8")
    assert "# Field Family Label Refresh Summary" in markdown
    assert "No API, submission, simulation, database, or runtime generation action was performed." in markdown


def test_cli_writes_sidecar_outputs(tmp_path):
    candidates = tmp_path / "new_candidate_pool.jsonl"
    out = tmp_path / "field_family_label_refresh.jsonl"
    summary_out = tmp_path / "field_family_label_refresh_summary.md"
    _write_jsonl(candidates, [_candidate()])

    completed = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/refresh_field_family_labels.py",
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

    assert "Field family label refresh written" in completed.stdout
    assert out.exists()
    assert summary_out.exists()
    assert all(json.loads(line)["auto_submit_allowed"] is False for line in out.read_text(encoding="utf-8").splitlines())
