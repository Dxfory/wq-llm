import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.build_correlation_proxy_report import (
    build_correlation_proxy_report,
    render_markdown,
    safe_read_json,
    safe_read_jsonl,
    write_json,
    write_jsonl,
    write_text,
)


def _paths(tmp_path):
    return {
        "elite_pool": tmp_path / "elite_seed_pool.jsonl",
        "family_memory": tmp_path / "family_memory.jsonl",
        "quality": tmp_path / "ra_quality_scores.jsonl",
        "feedback": tmp_path / "failure_feedback.jsonl",
        "settings_evidence": tmp_path / "settings_variant_evidence.json",
        "research_report": tmp_path / "research_state_report.json",
    }


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _seed(**overrides):
    record = {
        "alpha_id": "alpha_a",
        "source_row_id": 1,
        "expression": "ts_rank(field_a, 20)",
        "template": "ts_rank(field_a, 20)",
        "structure_family_key": "ts_rank(FAMILY_A,LB_20)",
        "primary_field_family": "family_a",
        "operators": ["ts_rank"],
        "fields": ["field_a"],
        "quality_score": 0.8,
        "risk_score": 0.2,
        "sharpe": 0.9,
        "fitness": 0.4,
        "region": "USA",
    }
    record.update(overrides)
    return record


def _settings_evidence():
    return {
        "experiment_status": "weak",
        "overall_verdict": "mostly_unsuccessful",
        "improved_ratio_completed": 0.083333,
        "invalid_fields": [
            {
                "field": "bad_field",
                "count": 1,
                "queue_ids": ["queue_bad"],
                "alpha_ids": ["alpha_bad"],
            }
        ],
        "reject_patterns": [
            {
                "settings_pattern": "decay=10; neutralization=SECTOR",
                "recommended_action": "do_not_scale_or_auto_submit",
            }
        ],
        "variants_to_reject": [
            {
                "alpha_id": "alpha_settings_rejected",
                "recommended_action": "reject_worse_variant",
            }
        ],
        "generation_policy_recommendations": {
            "scale_settings_variants": False,
            "enable_step12_generation_integration": False,
            "avoid_invalid_fields": ["bad_field"],
        },
    }


def _write_complete_fixture(paths):
    _write_jsonl(
        paths["elite_pool"],
        [
            _seed(alpha_id="alpha_keep", source_row_id=1, expression="ts_rank(field_a, 20)", template="ts_rank(field_a, 20)", quality_score=0.9, sharpe=1.0),
            _seed(alpha_id="alpha_dup_low", source_row_id=2, expression="ts_rank(field_a, 20)", template="ts_rank(field_a, 20)", quality_score=0.5, sharpe=0.6),
            _seed(alpha_id="alpha_near_low", source_row_id=3, expression="ts_rank(field_b, 20)", template="ts_rank(field_b, 20)", fields=["field_b"], quality_score=0.4, sharpe=0.5),
            _seed(
                alpha_id="alpha_bad",
                source_row_id=4,
                expression="rank(ts_mean(bad_field, 10))",
                template="rank(ts_mean(bad_field, 10))",
                structure_family_key="rank(ts_mean(BAD_FIELD,LB_10))",
                primary_field_family="quality_profitability",
                operators=["rank", "ts_mean"],
                fields=["bad_field"],
                quality_score=0.7,
                sharpe=0.8,
            ),
            _seed(
                alpha_id="alpha_distinct",
                source_row_id=5,
                expression="ts_delta(field_c, 5)",
                template="ts_delta(field_c, 5)",
                structure_family_key="ts_delta(FAMILY_C,LB_5)",
                primary_field_family="family_c",
                operators=["ts_delta"],
                fields=["field_c"],
                quality_score=0.7,
                sharpe=0.7,
            ),
        ],
    )
    _write_jsonl(
        paths["family_memory"],
        [
            {"structure_family_key": "ts_rank(FAMILY_A,LB_20)", "recommendation": "keep", "avg_sharpe": 0.8},
            {"structure_family_key": "rank(ts_mean(BAD_FIELD,LB_10))", "recommendation": "keep", "avg_sharpe": 0.7},
        ],
    )
    _write_jsonl(
        paths["quality"],
        [
            {"alpha_id": "alpha_keep", "quality_score": 0.95, "risk_score": 0.2, "sharpe": 1.1, "fitness": 0.5, "feedback_labels": []},
            {"alpha_id": "alpha_dup_low", "quality_score": 0.4, "risk_score": 0.4, "sharpe": 0.5, "fitness": 0.2},
        ],
    )
    _write_jsonl(
        paths["feedback"],
        [
            {"alpha_id": "alpha_dup_low", "failure_label": "low_sharpe"},
            {"alpha_id": "alpha_bad", "failure_label": "low_fitness"},
        ],
    )
    paths["settings_evidence"].write_text(json.dumps(_settings_evidence()), encoding="utf-8")
    paths["research_report"].write_text(json.dumps({"key_summary_metrics": {"elite_seed_count": 5}}), encoding="utf-8")


def test_missing_inputs_handled_safely(tmp_path):
    report, recommendations = build_correlation_proxy_report(paths=_paths(tmp_path), seed=42)

    assert report["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert report["total_seeds_analyzed"] == 0
    assert recommendations == []
    assert report["input_file_status"]["elite_pool"]["status"] == "missing"
    assert report["risk_warnings"]


def test_safe_readers_skip_malformed_jsonl_and_json(tmp_path):
    jsonl = tmp_path / "mixed.jsonl"
    jsonl.write_text('{"ok": 1}\n{bad\n[]\n', encoding="utf-8")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad", encoding="utf-8")

    records, jsonl_status = safe_read_jsonl(jsonl)
    payload, json_status = safe_read_json(bad_json)

    assert records == [{"ok": 1}]
    assert jsonl_status["malformed_lines"] == 2
    assert payload is None
    assert json_status["status"] == "malformed"


def test_exact_duplicate_detection_and_higher_quality_retained(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report, recommendations = build_correlation_proxy_report(paths=paths, seed=42)

    assert report["duplicate_count"] >= 1
    by_alpha = {item["alpha_id"]: item for item in recommendations}
    assert by_alpha["alpha_keep"]["recommendation"] == "keep_core_seed"
    assert by_alpha["alpha_dup_low"]["recommendation"] == "reject_duplicate"


def test_near_duplicate_detection(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report, _ = build_correlation_proxy_report(paths=paths, seed=42)

    assert report["near_duplicate_count"] >= 1
    assert any(pair["classification"] == "near_duplicate" for pair in report["similarity_pairs"])


def test_invalid_field_rejection(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    report, recommendations = build_correlation_proxy_report(paths=paths, seed=42)

    by_alpha = {item["alpha_id"]: item for item in recommendations}
    assert "bad_field" in report["invalid_fields_found"]
    assert by_alpha["alpha_bad"]["recommendation"] == "reject_invalid_field"


def test_settings_rejected_alpha_avoids_settings_scale(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    with paths["elite_pool"].open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                _seed(
                    alpha_id="alpha_settings_rejected",
                    source_row_id=6,
                    expression="ts_delta(field_d, 5)",
                    template="ts_delta(field_d, 5)",
                    structure_family_key="ts_delta(FAMILY_D,LB_5)",
                    primary_field_family="family_d",
                    operators=["ts_delta"],
                    fields=["field_d"],
                    quality_score=0.6,
                    sharpe=0.6,
                )
            )
            + "\n"
        )

    _, recommendations = build_correlation_proxy_report(paths=paths, seed=42)

    by_alpha = {item["alpha_id"]: item for item in recommendations}
    assert by_alpha["alpha_settings_rejected"]["recommendation"] == "avoid_settings_scale"
    assert by_alpha["alpha_settings_rejected"]["settings_scale_allowed"] is False


def test_recommendations_jsonl_and_markdown_written(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    out_json = tmp_path / "correlation_proxy_report.json"
    out_md = tmp_path / "correlation_proxy_summary.md"
    out_jsonl = tmp_path / "seed_diversity_recommendations.jsonl"

    report, recommendations = build_correlation_proxy_report(paths=paths, seed=42)
    write_json(out_json, report)
    write_text(out_md, render_markdown(report))
    write_jsonl(out_jsonl, recommendations)

    assert json.loads(out_json.read_text(encoding="utf-8"))["total_seeds_analyzed"] == 5
    assert "# Correlation Proxy and Seed Diversity Summary" in out_md.read_text(encoding="utf-8")
    assert len(out_jsonl.read_text(encoding="utf-8").splitlines()) == len(recommendations)


def test_cli_writes_outputs(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "summary.md"
    out_jsonl = tmp_path / "recommendations.jsonl"
    command = [
        sys.executable,
        "generation_two/tools/build_correlation_proxy_report.py",
        "--elite-pool",
        str(paths["elite_pool"]),
        "--family-memory",
        str(paths["family_memory"]),
        "--quality",
        str(paths["quality"]),
        "--feedback",
        str(paths["feedback"]),
        "--settings-evidence",
        str(paths["settings_evidence"]),
        "--research-report",
        str(paths["research_report"]),
        "--out-json",
        str(out_json),
        "--out-md",
        str(out_md),
        "--recommendations-out",
        str(out_jsonl),
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Total seeds analyzed: 5" in result.stdout
    assert json.loads(out_json.read_text(encoding="utf-8"))["report_version"] == "correlation_proxy_seed_diversity_v1"
    assert out_md.exists()
    assert out_jsonl.exists()


def test_deterministic_output_with_seed(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    first, first_recs = build_correlation_proxy_report(paths=paths, seed=42)
    second, second_recs = build_correlation_proxy_report(paths=paths, seed=42)

    assert first["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert first == second
    assert first_recs == second_recs


def test_no_api_submission_simulation_db_runtime_files_modified(tmp_path):
    protected = [
        Path("generation_two/core/simulator_tester.py"),
        Path("generation_two/core/template_validator.py"),
        Path("generation_two/tools/build_generation_policy.py"),
        Path("generation_two/tools/build_research_state_report.py"),
    ]
    before = {path: path.stat().st_mtime_ns for path in protected}
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    build_correlation_proxy_report(paths=paths, seed=42)

    after = {path: path.stat().st_mtime_ns for path in protected}
    assert after == before
