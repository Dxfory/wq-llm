import json
import os
import sqlite3
import subprocess
import sys
import time

from generation_two.tools.sa_readiness_report import (
    build_sa_readiness,
    load_jsonl_records,
    write_json,
    write_jsonl,
)


def _quality(
    index,
    *,
    action="mutate_light",
    quality=0.6,
    risk=0.3,
    labels=None,
    family=None,
    structure=None,
    expression=None,
):
    return {
        "source_row_id": index,
        "alpha_id": f"a{index}",
        "expression": expression or f"rank(field_{index})",
        "template": expression or f"rank(field_{index})",
        "sharpe": 0.5 + index * 0.01,
        "fitness": 0.2,
        "returns": 0.03,
        "turnover": 0.2,
        "quality_score": quality,
        "risk_score": risk,
        "action": action,
        "feedback_labels": labels or [],
        "structure_family_key": structure or f"structure_{index}",
        "primary_field_family": family or f"family_{index % 4}",
    }


def _make_db(path):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE backtest_results (id INTEGER, alpha_id TEXT, template TEXT)")
    conn.execute("INSERT INTO backtest_results VALUES (1, 'a1', 'rank(close)')")
    conn.commit()
    conn.close()


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_missing_elite_pool_handled_safely(tmp_path):
    quality = tmp_path / "quality.jsonl"
    write_jsonl(quality, [_quality(1)])

    result = build_sa_readiness(
        db_path=tmp_path / "missing.db",
        elite_pool_path=tmp_path / "missing_elite.jsonl",
        family_memory_path=tmp_path / "missing_family.jsonl",
        quality_path=quality,
        feedback_path=tmp_path / "missing_feedback.jsonl",
        settings_plan_path=tmp_path / "missing_settings.jsonl",
        min_ra_count=10,
        seed=1,
    )

    assert result["input_stats"]["elite_pool"]["missing_file"] is True
    assert result["selected_combo_candidates"] == 1


def test_missing_quality_file_handled_safely(tmp_path):
    result = build_sa_readiness(
        db_path=tmp_path / "missing.db",
        quality_path=tmp_path / "missing_quality.jsonl",
        elite_pool_path=tmp_path / "missing_elite.jsonl",
        family_memory_path=tmp_path / "missing_family.jsonl",
        feedback_path=tmp_path / "missing_feedback.jsonl",
        settings_plan_path=tmp_path / "missing_settings.jsonl",
        seed=1,
    )

    assert result["input_stats"]["quality"]["missing_file"] is True
    assert result["selected_combo_candidates"] == 0
    assert result["readiness_status"] == "not_ready"


def test_malformed_jsonl_handled_safely(tmp_path):
    quality = tmp_path / "quality.jsonl"
    quality.write_text(json.dumps(_quality(1)) + "\n{bad-json\n[]\n", encoding="utf-8")

    records, stats = load_jsonl_records(quality)

    assert len(records) == 1
    assert stats["malformed_lines"] == 2


def test_not_ready_when_candidate_count_below_min(tmp_path):
    quality = tmp_path / "quality.jsonl"
    write_jsonl(quality, [_quality(1), _quality(2)])

    result = build_sa_readiness(
        db_path=tmp_path / "missing.db",
        quality_path=quality,
        elite_pool_path=tmp_path / "missing_elite.jsonl",
        family_memory_path=tmp_path / "missing_family.jsonl",
        feedback_path=tmp_path / "missing_feedback.jsonl",
        settings_plan_path=tmp_path / "missing_settings.jsonl",
        min_ra_count=10,
        seed=1,
    )

    assert result["report"]["readiness_status"] == "not_ready"
    assert "too few selected Regular Alpha candidates" in result["report"]["blocking_issues"]


def test_ready_or_borderline_when_enough_diverse_candidates_exist(tmp_path):
    quality = tmp_path / "quality.jsonl"
    records = [_quality(i, quality=0.8, risk=0.25, family=f"family_{i % 5}", structure=f"structure_{i}") for i in range(1, 13)]
    write_jsonl(quality, records)

    result = build_sa_readiness(
        db_path=tmp_path / "missing.db",
        quality_path=quality,
        elite_pool_path=tmp_path / "missing_elite.jsonl",
        family_memory_path=tmp_path / "missing_family.jsonl",
        feedback_path=tmp_path / "missing_feedback.jsonl",
        settings_plan_path=tmp_path / "missing_settings.jsonl",
        min_ra_count=10,
        seed=1,
    )

    assert result["report"]["readiness_status"] in {"ready", "borderline"}
    assert result["selected_combo_candidates"] >= 10


def test_rejects_are_excluded(tmp_path):
    quality = tmp_path / "quality.jsonl"
    write_jsonl(quality, [_quality(1, action="reject"), _quality(2)])

    result = build_sa_readiness(
        db_path=tmp_path / "missing.db",
        quality_path=quality,
        elite_pool_path=tmp_path / "missing_elite.jsonl",
        family_memory_path=tmp_path / "missing_family.jsonl",
        feedback_path=tmp_path / "missing_feedback.jsonl",
        settings_plan_path=tmp_path / "missing_settings.jsonl",
        seed=1,
    )

    assert result["selected_combo_candidates"] == 1
    assert result["combo_records"][0]["alpha_id"] == "a2"


def test_malformed_and_unknown_operator_candidates_are_excluded(tmp_path):
    quality = tmp_path / "quality.jsonl"
    write_jsonl(
        quality,
        [
            _quality(1, labels=["malformed_expression"]),
            _quality(2, labels=["unknown_operator"]),
            _quality(3),
        ],
    )

    result = build_sa_readiness(
        db_path=tmp_path / "missing.db",
        quality_path=quality,
        elite_pool_path=tmp_path / "missing_elite.jsonl",
        family_memory_path=tmp_path / "missing_family.jsonl",
        feedback_path=tmp_path / "missing_feedback.jsonl",
        settings_plan_path=tmp_path / "missing_settings.jsonl",
        seed=1,
    )

    assert [record["alpha_id"] for record in result["combo_records"]] == ["a3"]


def test_combo_candidates_jsonl_and_report_json_are_valid(tmp_path):
    quality = tmp_path / "quality.jsonl"
    report_out = tmp_path / "report.json"
    combo_out = tmp_path / "combo.jsonl"
    write_jsonl(quality, [_quality(1)])
    result = build_sa_readiness(
        db_path=tmp_path / "missing.db",
        quality_path=quality,
        elite_pool_path=tmp_path / "missing_elite.jsonl",
        family_memory_path=tmp_path / "missing_family.jsonl",
        feedback_path=tmp_path / "missing_feedback.jsonl",
        settings_plan_path=tmp_path / "missing_settings.jsonl",
        seed=1,
    )

    write_json(report_out, result["report"])
    write_jsonl(combo_out, result["combo_records"])

    assert json.loads(report_out.read_text(encoding="utf-8"))["readiness_status"]
    assert _read_jsonl(combo_out)[0]["combo_candidate_id"] == "combo_candidate_0001"


def test_deterministic_output_when_seed_is_provided(tmp_path):
    quality = tmp_path / "quality.jsonl"
    write_jsonl(quality, [_quality(i) for i in range(1, 5)])

    kwargs = dict(
        db_path=tmp_path / "missing.db",
        quality_path=quality,
        elite_pool_path=tmp_path / "missing_elite.jsonl",
        family_memory_path=tmp_path / "missing_family.jsonl",
        feedback_path=tmp_path / "missing_feedback.jsonl",
        settings_plan_path=tmp_path / "missing_settings.jsonl",
        seed=42,
    )
    first = build_sa_readiness(**kwargs)
    second = build_sa_readiness(**kwargs)

    assert first["report"] == second["report"]
    assert first["combo_records"] == second["combo_records"]
    assert first["report"]["generated_at"] == "1970-01-01T00:00:00+00:00"


def test_cli_writes_outputs(tmp_path):
    db_path = tmp_path / "results.db"
    quality = tmp_path / "quality.jsonl"
    report_out = tmp_path / "report.json"
    combo_out = tmp_path / "combo.jsonl"
    _make_db(db_path)
    write_jsonl(quality, [_quality(1)])

    result = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/sa_readiness_report.py",
            "--db",
            str(db_path),
            "--quality",
            str(quality),
            "--elite-pool",
            str(tmp_path / "missing_elite.jsonl"),
            "--family-memory",
            str(tmp_path / "missing_family.jsonl"),
            "--feedback",
            str(tmp_path / "missing_feedback.jsonl"),
            "--settings-plan",
            str(tmp_path / "missing_settings.jsonl"),
            "--report-out",
            str(report_out),
            "--combo-out",
            str(combo_out),
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "SA Readiness Summary" in result.stdout
    assert json.loads(report_out.read_text(encoding="utf-8"))["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert _read_jsonl(combo_out)


def test_does_not_modify_db(tmp_path):
    db_path = tmp_path / "readonly.db"
    quality = tmp_path / "quality.jsonl"
    _make_db(db_path)
    write_jsonl(quality, [_quality(1)])
    before = os.stat(db_path)
    time.sleep(0.01)

    result = build_sa_readiness(
        db_path=db_path,
        quality_path=quality,
        elite_pool_path=tmp_path / "missing_elite.jsonl",
        family_memory_path=tmp_path / "missing_family.jsonl",
        feedback_path=tmp_path / "missing_feedback.jsonl",
        settings_plan_path=tmp_path / "missing_settings.jsonl",
        seed=1,
    )

    after = os.stat(db_path)
    assert result["selected_combo_candidates"] == 1
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
