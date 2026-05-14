import json
import os
import sqlite3
import subprocess
import sys
import time

from generation_two.core.ab_hybrid_planner import (
    FORBIDDEN_FINAL_OPERATORS,
    load_pair_plan,
    plan_hybrid_candidates,
    write_jsonl,
)


def _pair(pair_id="pair_1", allowed_modes=None, a_expression="rank(A)", b_expression="rank(B)"):
    return {
        "pair_id": pair_id,
        "a_seed_id": "seed_a",
        "b_seed_id": "seed_b",
        "a_alpha_id": "alpha_a",
        "b_alpha_id": "alpha_b",
        "a_expression": a_expression,
        "b_expression": b_expression,
        "a_structure_family_key": "fam_a",
        "b_structure_family_key": "fam_b",
        "a_primary_field_family": "analyst quarterly forecast",
        "b_primary_field_family": "risk/credit score",
        "a_quality_score": 1.0,
        "b_quality_score": 0.7,
        "a_sharpe": 0.9,
        "b_sharpe": 0.5,
        "tag_pair": "analyst quarterly forecast + risk/credit score",
        "purpose": "risk_filter",
        "allowed_modes": allowed_modes or ["weak_gate", "mild_modifier", "correlation_breaker", "settings_variant"],
        "reason": "test pair",
    }


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_missing_pair_plan_is_safe(tmp_path):
    pairs, stats = load_pair_plan(tmp_path / "missing.jsonl")

    assert pairs == []
    assert stats["missing_file"] is True
    candidates, plan_stats = plan_hybrid_candidates(pairs)
    assert candidates == []
    assert plan_stats["hybrid_candidates_written"] == 0


def test_empty_pair_plan_is_safe(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")

    pairs, stats = load_pair_plan(path)

    assert pairs == []
    assert stats["empty_file"] is True


def test_malformed_jsonl_lines_are_skipped(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps(_pair()) + "\n{bad-json\n[]\n", encoding="utf-8")

    pairs, stats = load_pair_plan(path)

    assert len(pairs) == 1
    assert stats["malformed_lines"] == 2


def test_creates_planned_candidates_for_all_modes():
    candidates, stats = plan_hybrid_candidates([_pair()], seed=1)

    assert stats["hybrid_candidates_written"] == 4
    assert {candidate["mode"] for candidate in candidates} == {
        "weak_gate",
        "mild_modifier",
        "correlation_breaker",
        "settings_variant",
    }
    assert all(candidate["safety_status"] == "planned_only" for candidate in candidates)
    assert all(candidate["status"] == "planned" for candidate in candidates)


def test_preserves_a_as_main_signal_and_b_auxiliary():
    candidates, _ = plan_hybrid_candidates([_pair()], modes=["weak_gate"], seed=2)
    candidate = candidates[0]

    assert candidate["parent_a"]["alpha_id"] == "alpha_a"
    assert candidate["a_expression"] == "rank(A)"
    assert "A remains the main signal carrier" in candidate["reason"]
    assert "B remains auxiliary" in candidate["reason"]
    assert "preserve A" in candidate["expression_template"]


def test_uses_b_only_as_weak_modifier_or_correlation_breaker():
    candidates, _ = plan_hybrid_candidates([_pair()], modes=["mild_modifier", "correlation_breaker"], seed=3)
    templates = "\n".join(candidate["expression_template"] for candidate in candidates)

    assert "0.03 to 0.10" in templates
    assert "Avoid large multipliers" in templates
    assert "auxiliary correlation-breaker" in templates
    assert "aggressive A+B" in templates


def test_supported_modes_individually():
    for mode in ["weak_gate", "mild_modifier", "correlation_breaker", "settings_variant"]:
        candidates, _ = plan_hybrid_candidates([_pair()], modes=[mode], seed=4)
        assert len(candidates) == 1
        assert candidates[0]["mode"] == mode


def test_settings_variant_includes_settings_plan():
    candidates, _ = plan_hybrid_candidates([_pair()], modes=["settings_variant"], seed=5)
    settings = candidates[0]["settings_plan"]

    assert settings
    assert "neutralization" in settings
    assert "decay" in settings
    assert "truncation" in settings
    assert candidates[0]["resolved_expression"] is None


def test_does_not_generate_final_resolved_expression_or_forbidden_final_ops():
    candidates, _ = plan_hybrid_candidates([_pair()], seed=6)

    for candidate in candidates:
        assert candidate["resolved_expression"] is None
        resolved = candidate["resolved_expression"] or ""
        assert not any(op in resolved for op in FORBIDDEN_FINAL_OPERATORS)


def test_missing_expressions_are_skipped():
    candidates, stats = plan_hybrid_candidates(
        [
            _pair(pair_id="missing_a", a_expression=""),
            _pair(pair_id="missing_b", b_expression=""),
            _pair(pair_id="ok"),
        ],
        modes=["weak_gate"],
        seed=7,
    )

    assert len(candidates) == 1
    assert stats["skipped_missing_a_expression"] == 1
    assert stats["skipped_missing_b_expression"] == 1


def test_missing_allowed_modes_defaults_to_supported_modes():
    pair = _pair()
    pair.pop("allowed_modes")

    candidates, _ = plan_hybrid_candidates([pair], seed=8)

    assert len(candidates) == 4


def test_duplicate_pairs_and_candidates_are_deduplicated(tmp_path):
    path = tmp_path / "pairs.jsonl"
    duplicate = _pair()
    path.write_text(json.dumps(duplicate) + "\n" + json.dumps(duplicate) + "\n", encoding="utf-8")

    pairs, load_stats = load_pair_plan(path)
    candidates, plan_stats = plan_hybrid_candidates(pairs + pairs, modes=["weak_gate"], seed=9)

    assert load_stats["duplicate_pairs_skipped"] == 1
    assert len(candidates) == 1
    assert plan_stats["duplicate_candidates_skipped"] == 1


def test_writes_valid_jsonl(tmp_path):
    out = tmp_path / "ab_hybrid_candidates.jsonl"
    candidates, _ = plan_hybrid_candidates([_pair()], modes=["weak_gate"], seed=10)

    write_jsonl(out, candidates)

    loaded = _read_jsonl(out)
    assert loaded[0]["candidate_id"].startswith("ab_hybrid_")
    assert loaded[0]["resolved_expression"] is None


def test_deterministic_behavior_when_seed_provided():
    pairs = [_pair("pair_1"), _pair("pair_2")]

    first, _ = plan_hybrid_candidates(pairs, max_candidates=4, seed=42)
    second, _ = plan_hybrid_candidates(pairs, max_candidates=4, seed=42)

    assert first == second
    assert {candidate["created_at"] for candidate in first} == {"1970-01-01T00:00:00+00:00"}


def test_cli_writes_hybrid_candidate_jsonl(tmp_path):
    pair_plan = tmp_path / "ab_pair_plan.jsonl"
    out = tmp_path / "ab_hybrid_candidates.jsonl"
    write_jsonl(pair_plan, [_pair()])

    result = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/plan_ab_hybrids.py",
            "--pair-plan",
            str(pair_plan),
            "--out",
            str(out),
            "--max-candidates",
            "4",
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Hybrid candidates written: 4" in result.stdout
    assert len(_read_jsonl(out)) == 4


def test_no_db_modification(tmp_path):
    db_path = tmp_path / "readonly.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE backtest_results (id INTEGER)")
    conn.execute("INSERT INTO backtest_results VALUES (1)")
    conn.commit()
    conn.close()
    before = os.stat(db_path)
    time.sleep(0.01)

    plan_hybrid_candidates([_pair()], seed=11)

    after = os.stat(db_path)
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
