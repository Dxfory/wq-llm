import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.audit_field_family_coverage import (
    JSONL_INPUTS,
    build_field_family_audit,
    extract_fields_from_expression,
    render_markdown_summary,
    safe_read_jsonl,
)


def _paths(tmp_path):
    paths = {
        "research_report": tmp_path / "research_state_report.json",
    }
    for name in JSONL_INPUTS:
        paths[name] = tmp_path / f"{name}.jsonl"
    return paths


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_complete_fixture(paths):
    _write_jsonl(
        paths["elite_pool"],
        [
            {
                "alpha_id": "known_1",
                "primary_field_family": "analyst_quarterly_forecast",
                "expression": "ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 20)",
            },
            {
                "alpha_id": "old_unknown_1",
                "primary_field_family": "unknown",
                "expression": "rank(ts_mean(fnd44_cashflow_accruals, 10))",
            },
        ],
    )
    _write_jsonl(
        paths["family_memory"],
        [
            {
                "structure_family_key": "rank(UNKNOWN_FIELD)",
                "primary_field_family": "unknown",
                "fields": ["totally_other_field"],
            }
        ],
    )
    _write_jsonl(
        paths["quality"],
        [
            {
                "alpha_id": "known_2",
                "primary_field_family": "model_qes_score",
                "template": "rank(mdl140_qes_sinc_comp)",
            }
        ],
    )
    _write_jsonl(
        paths["combo_candidates"],
        [
            {
                "combo_candidate_id": "combo_1",
                "primary_field_family": "unknown",
                "expression": "ts_zscore(anl10_cpsfy2_smart_ests_v2_2359, 20)",
            }
        ],
    )
    paths["research_report"].write_text(
        json.dumps(
            {
                "elite_seed_summary": {
                    "top_seeds_by_sharpe": [
                        {
                            "alpha_id": "nested_unknown",
                            "primary_field_family": "unknown",
                            "expression": "ts_delta(close, 1)",
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )


def test_extract_candidate_fields_from_expression():
    fields = extract_fields_from_expression("rank(ts_mean(fnd44_cashflow_accruals, 10)) + ts_delta(close, 1)")

    assert fields == ["fnd44_cashflow_accruals", "close"]


def test_unknown_field_reclassified_to_known(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_field_family_audit(paths=paths, seed=42)

    assert report["counts"]["records_with_old_unknown_family"] == 4
    assert report["counts"]["records_reclassified_from_unknown_to_known"] == 3
    assert report["counts"]["remaining_unknown"] == 1
    assert report["family_distribution_after"]["annual_fundamental"] == 1
    assert report["family_distribution_after"]["analyst_yearly_forecast"] == 1
    assert report["family_distribution_after"]["price_volume"] == 1


def test_known_field_preserved(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_field_family_audit(paths=paths, seed=42)

    assert report["family_distribution_before"]["analyst_quarterly_forecast"] == 1
    assert report["family_distribution_after"]["analyst_quarterly_forecast"] == 1
    assert not [
        item
        for item in report["changed_known_family_examples"]
        if item["old_family"] == "analyst_quarterly_forecast"
    ]


def test_malformed_jsonl_skipped_safely(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text('{"ok": 1}\n{bad-json\n[]\n{"ok": 2}\n', encoding="utf-8")

    records, status = safe_read_jsonl(path)

    assert records == [{"ok": 1}, {"ok": 2}]
    assert status["status"] == "ok"
    assert status["malformed_lines"] == 2
    assert status["skipped_lines"] == 2


def test_missing_files_handled_safely(tmp_path):
    report = build_field_family_audit(paths=_paths(tmp_path), seed=42)

    assert report["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert all(status["status"] == "missing" for status in report["input_file_status"].values())
    assert report["counts"]["total_records_scanned"] == 0
    assert report["risk_warnings"]


def test_audit_json_valid(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report = build_field_family_audit(paths=paths, seed=42)

    decoded = json.loads(json.dumps(report))
    assert decoded["audit_version"] == "field_family_classifier_audit_v1"
    assert decoded["classifier"]["function"] == "classify_field_family"
    assert decoded["input_file_counts"]["total_inputs"] == 5


def test_markdown_summary_produced(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    report = build_field_family_audit(paths=paths, seed=42)

    summary = render_markdown_summary(report)

    assert "# Field Family Classifier Audit" in summary
    assert "## Counts" in summary
    assert "records_reclassified_from_unknown_to_known: 3" in summary
    assert "## Recommended Actions" in summary


def test_cli_writes_outputs_and_does_not_modify_input_files(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    before = {name: Path(path).read_bytes() for name, path in paths.items()}
    out = tmp_path / "field_family_classifier_audit.json"
    summary_out = tmp_path / "field_family_classifier_audit.md"

    command = [
        sys.executable,
        "generation_two/tools/audit_field_family_coverage.py",
        "--elite-pool",
        str(paths["elite_pool"]),
        "--family-memory",
        str(paths["family_memory"]),
        "--quality",
        str(paths["quality"]),
        "--combo-candidates",
        str(paths["combo_candidates"]),
        "--research-report",
        str(paths["research_report"]),
        "--out",
        str(out),
        "--summary-out",
        str(summary_out),
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    after = {name: Path(path).read_bytes() for name, path in paths.items()}
    assert before == after
    assert "Field family classifier audit written" in result.stdout
    assert json.loads(out.read_text(encoding="utf-8"))["counts"]["records_reclassified_from_unknown_to_known"] == 3
    assert "# Field Family Classifier Audit" in summary_out.read_text(encoding="utf-8")
