import json
import os
import sqlite3
import subprocess
import sys
import time

from generation_two.core.ab_parent_sampler import (
    load_seed_pool,
    sample_ab_pairs,
    write_jsonl,
)


def _seed(
    alpha_id,
    family_key,
    field_family,
    score,
    expression=None,
    sharpe=None,
    row_id=None,
):
    return {
        "alpha_id": alpha_id,
        "source_row_id": row_id,
        "expression": expression or f"expr_{alpha_id}",
        "structure_family_key": family_key,
        "primary_field_family": field_family,
        "quality_score": score,
        "sharpe": sharpe if sharpe is not None else score,
        "operators": ["ts_rank"],
        "lookbacks": [20],
    }


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_missing_elite_pool_is_safe(tmp_path):
    seeds, stats = load_seed_pool(tmp_path / "missing.jsonl")

    assert seeds == []
    assert stats["missing_file"] is True
    pairs, pair_stats = sample_ab_pairs(seeds)
    assert pairs == []
    assert pair_stats["pairs_written"] == 0


def test_empty_elite_pool_is_safe(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")

    seeds, stats = load_seed_pool(path)

    assert seeds == []
    assert stats["empty_file"] is True


def test_malformed_jsonl_lines_are_skipped(tmp_path):
    path = tmp_path / "elite.jsonl"
    path.write_text(
        json.dumps(_seed("a1", "fam_a", "analyst quarterly forecast", 1.0)) + "\n{bad-json\n[]\n",
        encoding="utf-8",
    )

    seeds, stats = load_seed_pool(path)

    assert len(seeds) == 1
    assert stats["malformed_lines"] == 2


def test_same_family_avoided_when_alternatives_exist():
    seeds = [
        _seed("a1", "same", "analyst quarterly forecast", 1.0),
        _seed("a2", "same", "analyst quarterly forecast", 0.9),
        _seed("b1", "risk", "risk/credit score", 0.8),
    ]

    pairs, stats = sample_ab_pairs(seeds, max_pairs=5, max_parent_use=5, seed=1)

    assert pairs
    assert all(pair["a_structure_family_key"] != pair["b_structure_family_key"] for pair in pairs)
    assert stats["skipped_same_family_pairs"] == 1


def test_same_family_allowed_when_no_alternative_exists():
    seeds = [
        _seed("a1", "same", "analyst quarterly forecast", 1.0, expression="expr_a1"),
        _seed("a2", "same", "analyst quarterly forecast", 0.9, expression="expr_a2"),
    ]

    pairs, stats = sample_ab_pairs(seeds, max_pairs=1, max_parent_use=2, seed=1)

    assert len(pairs) == 1
    assert pairs[0]["a_structure_family_key"] == pairs[0]["b_structure_family_key"]
    assert stats["skipped_same_family_pairs"] == 0


def test_same_exact_expression_and_same_alpha_id_avoided():
    same_expr = "ts_rank(field, 20)"
    seeds = [
        _seed("a1", "fam_a", "analyst quarterly forecast", 1.0, expression=same_expr),
        _seed("a2", "fam_b", "risk/credit score", 0.9, expression=same_expr),
        _seed("dup", "fam_c", "value/valuation", 0.8, expression="x"),
        _seed("dup", "fam_d", "quality/profitability", 0.7, expression="y"),
        _seed("ok", "fam_e", "price/volume", 0.6, expression="z"),
    ]

    pairs, stats = sample_ab_pairs(seeds, max_pairs=10, max_parent_use=10, seed=2)

    assert stats["skipped_exact_duplicate_pairs"] >= 2
    assert all(pair["a_expression"] != pair["b_expression"] for pair in pairs)
    assert all(pair["a_alpha_id"] != pair["b_alpha_id"] for pair in pairs)


def test_stronger_seed_selected_as_a():
    seeds = [
        _seed("weak", "fam_weak", "risk/credit score", 0.4),
        _seed("strong", "fam_strong", "analyst quarterly forecast", 1.2),
    ]

    pairs, _ = sample_ab_pairs(seeds, max_pairs=1, seed=3)

    assert pairs[0]["a_alpha_id"] == "strong"
    assert pairs[0]["b_alpha_id"] == "weak"


def test_min_a_score_filters_a_only_not_b():
    seeds = [
        _seed("strong", "fam_strong", "analyst quarterly forecast", 1.0),
        _seed("weak_b", "fam_weak", "risk/credit score", 0.2),
    ]

    pairs, _ = sample_ab_pairs(seeds, max_pairs=1, min_a_score=0.9, seed=3)

    assert len(pairs) == 1
    assert pairs[0]["a_alpha_id"] == "strong"
    assert pairs[0]["b_alpha_id"] == "weak_b"


def test_parent_usage_cap_respected():
    seeds = [
        _seed("a1", "fam_a1", "analyst quarterly forecast", 1.0),
        _seed("a2", "fam_a2", "risk/credit score", 0.9),
        _seed("a3", "fam_a3", "value/valuation", 0.8),
        _seed("a4", "fam_a4", "quality/profitability", 0.7),
    ]

    pairs, _ = sample_ab_pairs(seeds, max_pairs=10, max_parent_use=1, seed=4)
    uses = {}
    for pair in pairs:
        uses[pair["a_alpha_id"]] = uses.get(pair["a_alpha_id"], 0) + 1
        uses[pair["b_alpha_id"]] = uses.get(pair["b_alpha_id"], 0) + 1

    assert pairs
    assert max(uses.values()) <= 1


def test_heterogeneous_field_family_pairs_preferred():
    seeds = [
        _seed("analyst", "fam_analyst", "analyst quarterly forecast", 1.0),
        _seed("risk", "fam_risk", "risk/credit score", 0.8),
        _seed("value", "fam_value", "value/valuation", 0.7),
    ]

    pairs, _ = sample_ab_pairs(seeds, max_pairs=1, max_parent_use=3, seed=5)

    assert pairs[0]["tag_pair"] == "analyst quarterly forecast + risk/credit score"
    assert pairs[0]["purpose"] == "risk_filter"


def test_jsonl_output_is_valid(tmp_path):
    out = tmp_path / "ab_pair_plan.jsonl"
    seeds = [
        _seed("a", "fam_a", "analyst quarterly forecast", 1.0),
        _seed("b", "fam_b", "risk/credit score", 0.8),
    ]
    pairs, _ = sample_ab_pairs(seeds, max_pairs=1, seed=6)

    write_jsonl(out, pairs)

    loaded = _read_jsonl(out)
    assert loaded[0]["pair_id"] == "ab_pair_0001"
    assert loaded[0]["allowed_modes"] == ["weak_gate", "mild_modifier", "correlation_breaker", "settings_variant"]
    assert "ts_rank" not in loaded[0].get("generated_expression", "")


def test_deterministic_behavior_when_seed_provided():
    seeds = [
        _seed("a", "fam_a", "analyst quarterly forecast", 1.0),
        _seed("b", "fam_b", "risk/credit score", 0.8),
        _seed("c", "fam_c", "value/valuation", 0.7),
        _seed("d", "fam_d", "quality/profitability", 0.6),
    ]

    first, _ = sample_ab_pairs(seeds, max_pairs=4, max_parent_use=3, seed=42)
    second, _ = sample_ab_pairs(seeds, max_pairs=4, max_parent_use=3, seed=42)

    assert first == second
    assert {pair["created_at"] for pair in first} == {"1970-01-01T00:00:00+00:00"}


def test_cli_writes_jsonl_plan(tmp_path):
    elite = tmp_path / "elite_seed_pool.jsonl"
    family = tmp_path / "family_memory.jsonl"
    out = tmp_path / "ab_pair_plan.jsonl"
    write_jsonl(
        elite,
        [
            _seed("a", "fam_a", "analyst quarterly forecast", 1.0),
            _seed("b", "fam_b", "risk/credit score", 0.8),
        ],
    )
    write_jsonl(family, [{"structure_family_key": "fam_a"}, {"structure_family_key": "fam_b"}])

    result = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/plan_ab_pairs.py",
            "--elite-pool",
            str(elite),
            "--family-memory",
            str(family),
            "--out",
            str(out),
            "--max-pairs",
            "5",
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Pairs written: 1" in result.stdout
    assert _read_jsonl(out)[0]["a_alpha_id"] == "a"


def test_no_db_modification(tmp_path):
    db_path = tmp_path / "readonly.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE backtest_results (id INTEGER)")
    conn.execute("INSERT INTO backtest_results VALUES (1)")
    conn.commit()
    conn.close()
    before = os.stat(db_path)
    time.sleep(0.01)

    seeds = [
        _seed("a", "fam_a", "analyst quarterly forecast", 1.0),
        _seed("b", "fam_b", "risk/credit score", 0.8),
    ]
    sample_ab_pairs(seeds, max_pairs=1, seed=7)

    after = os.stat(db_path)
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
