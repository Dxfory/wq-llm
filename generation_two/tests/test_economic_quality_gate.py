import json

from generation_two.core.economic_alpha_library import (
    load_economic_quality_memory,
    parse_alpha_explore_share,
    parse_alpha_heavy_min_score,
    parse_alpha_min_quality_score,
    parse_alpha_top_field_share,
    score_economic_alpha_candidate,
)
from generation_two.core.runtime_generation_stats import get_runtime_generation_stats


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            if isinstance(record, str):
                handle.write(record + "\n")
            else:
                handle.write(json.dumps(record) + "\n")


def _memory_record(
    *,
    expression="ts_delta(smart_ests, 10)",
    sharpe=1.4,
    fitness=0.8,
    fields=None,
    operators=None,
    lookbacks=None,
    quality_tag="elite",
):
    return {
        "expression": expression,
        "metrics": {
            "sharpe": sharpe,
            "fitness": fitness,
            "returns": 0.03,
            "turnover": 0.2,
            "drawdown": -0.03,
            "margin": 0.01,
        },
        "features": {
            "fields": fields or ["smart_ests"],
            "operators": operators or ["ts_delta"],
            "lookbacks": lookbacks or [10],
            "template_family": "economic_test",
        },
        "labels": {"quality_tag": quality_tag},
    }


def test_scorer_works_without_memory():
    stats = get_runtime_generation_stats()
    stats.reset()

    score = score_economic_alpha_candidate(
        family="analyst_revision_momentum",
        field="smart_ests",
        operator="ts_delta",
        lookback=10,
        expression="ts_delta(smart_ests, 10)",
    )

    assert score.total_score > 0.5
    assert score.memory_records_used == 0
    assert stats.snapshot()["alpha_quality_score_computed"] == 1


def test_missing_memory_does_not_crash(tmp_path):
    stats = get_runtime_generation_stats()
    stats.reset()

    score = score_economic_alpha_candidate(
        family="analyst_revision_momentum",
        field="smart_ests",
        operator="ts_delta",
        lookback=10,
        memory_dir=tmp_path / "missing",
    )

    assert score.total_score > 0
    assert stats.snapshot()["alpha_quality_memory_missing"] >= 1


def test_malformed_memory_does_not_crash(tmp_path):
    memory_dir = tmp_path / "memory"
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        ["{bad json", _memory_record()],
    )
    _write_jsonl(memory_dir / "bad_patterns.jsonl", ["{also bad"])

    records, bad_patterns = load_economic_quality_memory(memory_dir=memory_dir)
    score = score_economic_alpha_candidate(
        family="analyst_revision_momentum",
        field="smart_ests",
        operator="ts_delta",
        lookback=10,
        memory_records=records,
        bad_patterns=bad_patterns,
    )

    assert len(records) == 1
    assert bad_patterns == []
    assert score.memory_records_used == 1


def test_compatible_operator_and_lookback_scores_higher():
    compatible = score_economic_alpha_candidate(
        family="analyst_revision_momentum",
        field="smart_ests",
        operator="ts_delta",
        lookback=10,
    )
    incompatible = score_economic_alpha_candidate(
        family="analyst_revision_momentum",
        field="smart_ests",
        operator="ts_corr",
        lookback=120,
    )

    assert compatible.total_score > incompatible.total_score
    assert compatible.components["operator_compatibility"] > incompatible.components["operator_compatibility"]
    assert compatible.components["lookback_compatibility"] > incompatible.components["lookback_compatibility"]


def test_bad_pattern_reduces_score():
    clean = score_economic_alpha_candidate(
        family="analyst_revision_momentum",
        field="smart_ests",
        operator="ts_delta",
        lookback=10,
    )
    penalized = score_economic_alpha_candidate(
        family="analyst_revision_momentum",
        field="smart_ests",
        operator="ts_delta",
        lookback=10,
        bad_patterns=[{"pattern_scope": "operator", "pattern_value": "ts_delta", "count": 4}],
    )

    assert penalized.total_score < clean.total_score
    assert penalized.components["bad_pattern_penalty"] < 0


def test_heavy_operator_gets_penalty():
    score = score_economic_alpha_candidate(
        family="low_volatility_stability",
        field="volatility",
        operator="ts_corr",
        lookback=20,
    )

    assert score.components["heavy_operator_penalty"] < 0


def test_duplicate_candidate_gets_penalty():
    duplicate = score_economic_alpha_candidate(
        family="analyst_revision_momentum",
        field="smart_ests",
        operator="ts_delta",
        lookback=10,
        expression="ts_delta(smart_ests, 10)",
        memory_records=[_memory_record(expression="ts_delta(smart_ests, 10)")],
    )

    assert duplicate.components["duplicate_penalty"] < 0


def test_high_sharpe_memory_improves_field_operator_score():
    baseline = score_economic_alpha_candidate(
        family="analyst_revision_momentum",
        field="smart_ests",
        operator="ts_delta",
        lookback=10,
    )
    boosted = score_economic_alpha_candidate(
        family="analyst_revision_momentum",
        field="smart_ests",
        operator="ts_delta",
        lookback=10,
        memory_records=[_memory_record(sharpe=2.0, fitness=1.2)],
    )

    assert boosted.total_score > baseline.total_score
    assert boosted.components["field_historical"] > 0
    assert boosted.components["field_operator_pair"] > 0


def test_no_invented_fields():
    score = score_economic_alpha_candidate(
        family="sentiment_innovation_score",
        field="innovation_score",
        operator="ts_rank",
        lookback=20,
        memory_records=[_memory_record(fields=["other_field"])],
    )

    assert score.candidate_fields == ("innovation_score",)
    assert "other_field" not in score.candidate_fields


def test_quality_gate_env_defaults_and_invalid_values(monkeypatch):
    monkeypatch.delenv("WQ_ALPHA_MIN_QUALITY_SCORE", raising=False)
    monkeypatch.delenv("WQ_ALPHA_TOP_FIELD_SHARE", raising=False)
    monkeypatch.delenv("WQ_ALPHA_EXPLORE_SHARE", raising=False)
    monkeypatch.delenv("WQ_ALPHA_HEAVY_MIN_SCORE", raising=False)

    assert parse_alpha_min_quality_score() == 0.0
    assert parse_alpha_top_field_share() == 0.70
    assert parse_alpha_explore_share() == 0.30
    assert parse_alpha_heavy_min_score() == 0.75

    monkeypatch.setenv("WQ_ALPHA_MIN_QUALITY_SCORE", "bad")
    monkeypatch.setenv("WQ_ALPHA_TOP_FIELD_SHARE", "-1")
    monkeypatch.setenv("WQ_ALPHA_EXPLORE_SHARE", "2")
    monkeypatch.setenv("WQ_ALPHA_HEAVY_MIN_SCORE", "bad")

    assert parse_alpha_min_quality_score() == 0.0
    assert parse_alpha_top_field_share() == 0.70
    assert parse_alpha_explore_share() == 0.30
    assert parse_alpha_heavy_min_score() == 0.75
