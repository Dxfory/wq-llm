import json
import os
import sqlite3
import subprocess
import sys
import time

from generation_two.core.settings_evolution import load_jsonl_records, plan_settings_variants
from generation_two.tools.plan_settings_evolution import plan_settings_evolution, write_jsonl


def _quality(
    row_id=1,
    alpha_id="a1",
    action="mutate_light",
    labels=None,
    quality=0.7,
    risk=0.3,
    expression="rank(close)",
):
    return {
        "source_row_id": row_id,
        "alpha_id": alpha_id,
        "expression": expression,
        "template": expression,
        "action": action,
        "quality_score": quality,
        "risk_score": risk,
        "feedback_labels": labels or [],
    }


def _make_db(path):
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE backtest_results (
            id INTEGER,
            alpha_id TEXT,
            template TEXT,
            neutralization TEXT,
            decay INTEGER,
            truncation REAL,
            pasteurization TEXT,
            raw_data TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO backtest_results VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (1, "a1", "rank(close)", "MARKET", 2, 0.05, "On", ""),
    )
    conn.commit()
    conn.close()


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_missing_quality_file(tmp_path):
    records, stats = load_jsonl_records(tmp_path / "missing.jsonl")

    assert records == []
    assert stats["missing_file"] is True


def test_empty_quality_file(tmp_path):
    path = tmp_path / "quality.jsonl"
    path.write_text("", encoding="utf-8")

    records, stats = load_jsonl_records(path)

    assert records == []
    assert stats["empty_file"] is True


def test_malformed_jsonl(tmp_path):
    path = tmp_path / "quality.jsonl"
    path.write_text(json.dumps(_quality()) + "\n{bad-json\n[]\n", encoding="utf-8")

    records, stats = load_jsonl_records(path)

    assert len(records) == 1
    assert stats["malformed_lines"] == 2


def test_reject_action_is_not_planned():
    plans, stats = plan_settings_variants([_quality(action="reject")], seed=1)

    assert plans == []
    assert stats["skipped_reject"] == 1


def test_plans_for_mutate_light():
    plans, stats = plan_settings_variants([_quality(labels=["low_fitness"])], max_variants_per_alpha=3, seed=1)

    assert stats["settings_plans_written"] > 0
    assert all(plan["safety_status"] == "planned_only" for plan in plans)
    assert plans[0]["action_source"] == "mutate_light"


def test_conservative_variants_for_elite_seed_candidate():
    plans, _ = plan_settings_variants(
        [_quality(action="elite_seed_candidate", labels=[], quality=0.9, risk=0.2)],
        max_variants_per_alpha=4,
        seed=1,
    )

    assert 1 <= len(plans) <= 2
    assert all(plan["priority"] in {"high", "medium"} for plan in plans)
    assert all(plan["proposed_settings"]["decay"] in {2, 4, 5} for plan in plans)


def test_high_turnover_increases_decay():
    plans, _ = plan_settings_variants([_quality(labels=["high_turnover"])], max_variants_per_alpha=4, seed=1)

    assert plans
    assert all(plan["proposed_settings"]["decay"] >= 4 for plan in plans)


def test_low_turnover_lowers_decay():
    plans, _ = plan_settings_variants([_quality(labels=["low_turnover"])], max_variants_per_alpha=4, seed=1)

    assert plans
    assert any(plan["proposed_settings"]["decay"] in {0, 2} for plan in plans)


def test_weight_concentration_lowers_truncation():
    plans, _ = plan_settings_variants([_quality(labels=["weight_concentration"])], max_variants_per_alpha=4, seed=1)

    assert plans
    assert all(plan["proposed_settings"]["truncation"] <= 0.05 for plan in plans)


def test_correlation_feedback_changes_neutralization():
    plans, _ = plan_settings_variants(
        [_quality(labels=["high_self_correlation"], quality=0.8)],
        max_variants_per_alpha=4,
        seed=1,
    )

    assert plans
    assert any(plan["proposed_settings"]["neutralization"] in {"SECTOR", "INDUSTRY", "SUBINDUSTRY", "STATISTICAL"} for plan in plans)


def test_max_variants_per_alpha_respected():
    plans, _ = plan_settings_variants([_quality(labels=["low_fitness", "high_turnover"])], max_variants_per_alpha=2, seed=1)

    assert len(plans) <= 2


def test_deterministic_behavior_when_seed_provided():
    records = [
        _quality(row_id=1, alpha_id="a1", labels=["high_turnover"]),
        _quality(row_id=2, alpha_id="a2", labels=["weight_concentration"]),
    ]

    first, _ = plan_settings_variants(records, max_variants_per_alpha=3, seed=42)
    second, _ = plan_settings_variants(records, max_variants_per_alpha=3, seed=42)

    assert first == second
    assert {plan["created_at"] for plan in first} == {"1970-01-01T00:00:00+00:00"}


def test_writes_valid_jsonl(tmp_path):
    out = tmp_path / "settings_evolution_plan.jsonl"
    records = [{"plan_id": "p1", "priority": "medium"}]

    write_jsonl(out, records)

    assert _read_jsonl(out) == records
    assert not (tmp_path / "settings_evolution_plan.jsonl.tmp").exists()


def test_cli_writes_plan(tmp_path):
    db_path = tmp_path / "results.db"
    quality_path = tmp_path / "quality.jsonl"
    feedback_path = tmp_path / "feedback.jsonl"
    elite_path = tmp_path / "elite.jsonl"
    out = tmp_path / "plan.jsonl"
    _make_db(db_path)
    write_jsonl(quality_path, [_quality(labels=["high_turnover"])])
    write_jsonl(feedback_path, [])
    write_jsonl(elite_path, [])

    result = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/plan_settings_evolution.py",
            "--db",
            str(db_path),
            "--quality",
            str(quality_path),
            "--feedback",
            str(feedback_path),
            "--elite-pool",
            str(elite_path),
            "--out",
            str(out),
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Settings plans written:" in result.stdout
    assert _read_jsonl(out)


def test_does_not_modify_db(tmp_path):
    db_path = tmp_path / "readonly.db"
    quality_path = tmp_path / "quality.jsonl"
    feedback_path = tmp_path / "feedback.jsonl"
    elite_path = tmp_path / "elite.jsonl"
    _make_db(db_path)
    write_jsonl(quality_path, [_quality(labels=["low_fitness"])])
    write_jsonl(feedback_path, [])
    write_jsonl(elite_path, [])
    before = os.stat(db_path)
    time.sleep(0.01)

    result = plan_settings_evolution(db_path, quality_path=quality_path, feedback_path=feedback_path, elite_pool_path=elite_path, seed=1)

    after = os.stat(db_path)
    assert result["settings_plans_written"] > 0
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
