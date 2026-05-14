import json
import re
from collections import Counter

from generation_two.core.controlled_ts_expression_builder import ControlledTsExpressionBuilder
from generation_two.core.mutation_engine import (
    PHASE_C_MUTATION_OPERATORS,
    ControlledMutationEngine,
    is_mutation_engine_enabled,
    is_safe_mutation_expression,
    parse_mutation_share,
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


def _record(
    expression="ts_rank(sales_growth, 20)",
    tag="elite",
    sharpe=1.2,
    operators=None,
    fields=None,
    lookbacks=None,
    template_family="time_series_rank",
    field_families=None,
):
    return {
        "alpha_id": "a1",
        "expression": expression,
        "metrics": {"sharpe": sharpe},
        "features": {
            "operators": operators or ["ts_rank"],
            "fields": fields or ["sales_growth"],
            "lookbacks": lookbacks or [20],
            "template_family": template_family,
            "field_families": field_families or ["fundamental_income"],
        },
        "labels": {"quality_tag": tag, "reverse_candidate": tag == "reverse_candidate"},
    }


def _enable(monkeypatch, tmp_path):
    monkeypatch.setenv("WQ_MUTATION_ENGINE", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(tmp_path / "memory"))
    return tmp_path / "memory"


def _enable_phase_c(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")


def _op(name):
    return {"name": name, "definition": f"{name}(input1)", "description": ""}


def _ops():
    return [_op(name) for name in sorted(PHASE_C_MUTATION_OPERATORS)] + [
        _op("rank"),
        _op("zscore"),
        _op("scale"),
        _op("self_corr"),
        _op("ts_backfill"),
        _op("bucket"),
        _op("reduce_avg"),
    ]


def _field(field_id, field_type="matrix"):
    return {"id": field_id, "type": field_type}


def _fields():
    return [
        _field("sales_growth"),
        _field("assets_total"),
        _field("returns_20d"),
        _field("model_score"),
    ]


def _primary_operator(expression):
    match = re.search(r"\b(ts_[A-Za-z0-9_]+)\s*\(", expression or "")
    return match.group(1) if match else ""


def test_mutation_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("WQ_MUTATION_ENGINE", raising=False)
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(tmp_path / "memory"))

    engine = ControlledMutationEngine()

    assert not is_mutation_engine_enabled()
    assert engine.load_memory().memory_records == []
    assert engine.select_seeds() == []
    assert engine.generate_candidates() == []


def test_missing_memory_falls_back_safely(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    stats = get_runtime_generation_stats()
    stats.reset()

    engine = ControlledMutationEngine()

    assert engine.load_memory().memory_records == []
    assert engine.generate_candidates() == []
    assert stats.snapshot()["mutation_memory_loaded"] == 1


def test_malformed_memory_lines_are_skipped(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", ["{bad json", _record()])

    engine = ControlledMutationEngine().load_memory()

    assert len(engine.memory_records) == 1
    assert len(engine.select_seeds()) == 1


def test_elite_and_promising_records_can_seed_mutations(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [_record(tag="promising", sharpe=0.8), _record(expression="ts_delta(assets_total, 10)", tag="elite", sharpe=1.4, operators=["ts_delta"], fields=["assets_total"], lookbacks=[10])],
    )

    seeds = ControlledMutationEngine().select_seeds()

    assert [seed.quality_tag for seed in seeds[:2]] == ["elite", "promising"]


def test_weak_positive_seed_below_point_seven_rejected(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record(tag="promising", sharpe=0.6)])
    stats = get_runtime_generation_stats()
    stats.reset()

    seeds = ControlledMutationEngine().select_seeds()

    assert seeds == []
    assert stats.snapshot()["mutation_seed_too_weak_rejected"] >= 1


def test_ordinary_mutation_requires_one_sharpe_or_elite(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record(tag="promising", sharpe=0.8)])

    candidates = ControlledMutationEngine().generate_candidates(limit=20)

    assert candidates
    assert {candidate.mutation_type for candidate in candidates} == {"lookback"}


def test_elite_seed_can_use_ordinary_mutation_below_one_sharpe(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record(tag="elite", sharpe=0.8)])

    candidates = ControlledMutationEngine().generate_candidates(limit=20)

    assert any(candidate.mutation_type == "operator" for candidate in candidates)


def test_lookback_mutation_works(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record()])

    candidates = ControlledMutationEngine().generate_candidates(limit=5)

    assert any(candidate.mutation_type == "lookback" and "ts_rank(sales_growth, 5)" in candidate.expression for candidate in candidates)


def test_operator_mutation_stays_within_phase_c_whitelist(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record()])

    candidates = ControlledMutationEngine().generate_candidates(limit=20)
    operator_candidates = [candidate for candidate in candidates if candidate.mutation_type == "operator"]

    assert operator_candidates
    assert all(candidate.expression.split("(", 1)[0] in PHASE_C_MUTATION_OPERATORS for candidate in operator_candidates)


def test_reverse_candidate_is_recognized(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [_record(expression="ts_delta(sales_growth, 20)", tag="reverse_candidate", sharpe=-1.2, operators=["ts_delta"], lookbacks=[20])],
    )
    stats = get_runtime_generation_stats()
    stats.reset()

    seeds = ControlledMutationEngine().select_seeds()

    assert seeds[0].quality_tag == "reverse_candidate"
    assert stats.snapshot()["mutation_reverse_seed_seen"] >= 1


def test_unsafe_reverse_is_not_emitted(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [_record(expression="ts_delta(sales_growth, 20)", tag="reverse_candidate", sharpe=-1.2, operators=["ts_delta"], lookbacks=[20])],
    )

    candidates = ControlledMutationEngine().generate_candidates(limit=20, allow_reverse=False)

    assert all(not candidate.expression.startswith("reverse(") for candidate in candidates)


def test_reverse_candidate_above_minus_one_is_rejected(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [_record(expression="ts_delta(sales_growth, 20)", tag="reverse_candidate", sharpe=-0.8, operators=["ts_delta"], lookbacks=[20])],
    )

    assert ControlledMutationEngine().select_seeds() == []


def test_safe_reverse_only_emitted_for_strong_negative_seed(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [_record(expression="ts_delta(sales_growth, 20)", tag="reverse_candidate", sharpe=-1.2, operators=["ts_delta"], lookbacks=[20])],
    )

    candidates = ControlledMutationEngine().generate_candidates(limit=20, allow_reverse=True)

    assert [candidate.mutation_type for candidate in candidates] == ["reverse"]
    assert candidates[0].expression == "reverse(ts_delta(sales_growth, 20))"


def test_field_mutation_does_not_invent_fields(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record()])
    fields = [
        {"id": "sales_growth", "field_family": "fundamental_income"},
        {"id": "revenue_growth", "field_family": "fundamental_income"},
        {"id": "earnings_event", "field_family": "fundamental_income", "is_event_input": True},
    ]

    candidates = ControlledMutationEngine().generate_candidates(limit=20, compatible_fields=fields)
    field_candidates = [candidate for candidate in candidates if candidate.mutation_type == "field"]

    assert field_candidates
    assert any("revenue_growth" in candidate.expression for candidate in field_candidates)
    assert all("earnings_event" not in candidate.expression for candidate in field_candidates)
    assert all("invented" not in candidate.expression for candidate in field_candidates)


def test_bad_patterns_are_avoided(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record()])
    _write_jsonl(memory_dir / "bad_patterns.jsonl", [{"pattern_scope": "lookback", "pattern_value": "5", "count": 4, "avg_sharpe": -0.8}])

    candidates = ControlledMutationEngine().generate_candidates(limit=20)

    assert all(", 5)" not in candidate.expression for candidate in candidates)


def test_heavy_mutation_requires_one_point_two_sharpe(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [_record(expression="ts_corr(sales_growth, assets_total, 20)", tag="promising", sharpe=1.1, operators=["ts_corr"], fields=["sales_growth", "assets_total"])],
    )
    stats = get_runtime_generation_stats()
    stats.reset()

    candidates = ControlledMutationEngine().generate_candidates(limit=20)

    assert candidates == []
    assert stats.snapshot()["mutation_heavy_seed_threshold_rejected"] >= 1


def test_heavy_mutation_allowed_for_strong_seed(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [_record(expression="ts_corr(sales_growth, assets_total, 20)", tag="promising", sharpe=1.3, operators=["ts_corr"], fields=["sales_growth", "assets_total"])],
    )

    candidates = ControlledMutationEngine().generate_candidates(limit=20)

    assert candidates
    assert all(_primary_operator(candidate.expression) in {"ts_corr", "ts_covariance", "ts_regression"} for candidate in candidates if candidate.mutation_type == "operator")


def test_no_good_seed_causes_safe_fallback(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record(tag="promising", sharpe=0.2)])
    stats = get_runtime_generation_stats()
    stats.reset()

    candidates = ControlledMutationEngine().generate_candidates(limit=20)

    assert candidates == []
    snapshot = stats.snapshot()
    assert snapshot["mutation_seed_too_weak_rejected"] >= 1
    assert snapshot["mutation_quality_fallback_to_economic_base"] >= 1


def test_duplicate_expressions_are_skipped(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [
            _record(expression="ts_rank(sales_growth, 20)"),
            _record(expression="ts_rank(sales_growth, 5)", tag="promising", sharpe=0.5, lookbacks=[5]),
        ],
    )
    stats = get_runtime_generation_stats()
    stats.reset()

    candidates = ControlledMutationEngine().generate_candidates(limit=20)

    assert all(candidate.expression != "ts_rank(sales_growth, 5)" for candidate in candidates)
    assert stats.snapshot()["mutation_duplicate_skipped"] >= 1


def test_mutation_share_defaults_to_twenty_percent(monkeypatch):
    monkeypatch.delenv("WQ_MUTATION_SHARE", raising=False)

    assert parse_mutation_share() == 0.20


def test_invalid_mutation_share_falls_back_safely(monkeypatch):
    for value in ("bad", "-0.1", "0.75"):
        monkeypatch.setenv("WQ_MUTATION_SHARE", value)
        assert parse_mutation_share() == 0.20


def test_all_emitted_expressions_pass_core_safety_checks(monkeypatch, tmp_path):
    memory_dir = _enable(monkeypatch, tmp_path)
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [
            _record(),
            _record(expression="self_corr(sales_growth, assets_total, 20)", operators=["self_corr"]),
            _record(expression="ts_backfill(sales_growth, 20)", operators=["ts_backfill"]),
            _record(expression="OPERATOR1(DATA_FIELD1, 20)"),
        ],
    )

    candidates = ControlledMutationEngine().generate_candidates(limit=30)

    assert candidates
    assert all(is_safe_mutation_expression(candidate.expression) for candidate in candidates)
    assert not any("self_corr" in candidate.expression or "ts_backfill" in candidate.expression for candidate in candidates)


def test_flags_off_legacy_behavior_remains_unchanged(monkeypatch, tmp_path):
    memory_dir = tmp_path / "memory"
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record()])
    monkeypatch.delenv("WQ_MUTATION_ENGINE", raising=False)
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(memory_dir))
    stats = get_runtime_generation_stats()
    stats.reset()

    candidates = ControlledMutationEngine().generate_candidates(limit=10)

    assert candidates == []
    assert stats.snapshot()["mutation_engine_enabled"] == 0


def test_phase_c_mutation_integration_disabled_by_default(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    monkeypatch.delenv("WQ_MUTATION_ENGINE", raising=False)
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(tmp_path / "memory"))
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    expression = builder.build()

    assert expression
    assert stats.snapshot()["mutation_budget_used"] == 0


def test_phase_c_mutation_enabled_can_emit_safe_candidate(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = _enable(monkeypatch, tmp_path)
    monkeypatch.setenv("WQ_MUTATION_SHARE", "0.50")
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record()])
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    emitted = [builder.build() for _ in range(10)]

    assert stats.snapshot()["mutation_budget_used"] >= 1
    assert all(is_safe_mutation_expression(expression) for expression in emitted if expression)


def test_phase_c_mutation_does_not_fill_share_with_weak_seed(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = _enable(monkeypatch, tmp_path)
    monkeypatch.setenv("WQ_MUTATION_SHARE", "0.50")
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record(tag="promising", sharpe=0.4)])
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    emitted = [builder.build() for _ in range(10)]

    assert any(emitted)
    assert builder.mutation_phase_c_builds == 0
    assert stats.snapshot()["mutation_seed_too_weak_rejected"] >= 1


def test_phase_c_mutation_falls_back_to_result_aware_when_no_safe_candidate(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = _enable(monkeypatch, tmp_path)
    monkeypatch.setenv("WQ_MUTATION_SHARE", "0.50")
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record(expression="self_corr(sales_growth, assets_total, 20)", operators=["self_corr"])])
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    expression = builder.build()

    assert expression
    assert "self_corr" not in expression
    assert stats.snapshot()["mutation_fallback_to_result_aware"] >= 1


def test_phase_c_mutation_share_does_not_dominate_generation(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = _enable(monkeypatch, tmp_path)
    monkeypatch.setenv("WQ_MUTATION_SHARE", "0.20")
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record()])

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    emitted = [builder.build() for _ in range(50)]

    assert len([expression for expression in emitted if expression]) >= 30
    assert builder.mutation_phase_c_builds <= 12
    assert builder.mutation_phase_c_builds < builder.total_phase_c_builds


def test_phase_c_mutation_respects_heavy_budget(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = _enable(monkeypatch, tmp_path)
    monkeypatch.setenv("WQ_MUTATION_SHARE", "0.50")
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [_record(expression="ts_corr(sales_growth, assets_total, 20)", operators=["ts_corr"], fields=["sales_growth", "assets_total"], template_family="pairwise_relationship")],
    )

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    emitted = [builder.build() for _ in range(60)]
    counts = Counter("heavy" if _primary_operator(expression) in {"ts_corr", "ts_covariance", "ts_regression"} else "light" for expression in emitted if expression)

    assert counts["heavy"] <= 30
    assert counts["light"] > counts["heavy"]


def test_phase_c_mutation_rejects_unsafe_and_skips_duplicates(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = _enable(monkeypatch, tmp_path)
    monkeypatch.setenv("WQ_MUTATION_SHARE", "0.50")
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [
            _record(expression="ts_rank(sales_growth, 20)"),
            _record(expression="ts_mean(sales_growth, 20)", tag="promising", sharpe=0.5, operators=["ts_mean"]),
            _record(expression="ts_backfill(sales_growth, 20)", operators=["ts_backfill"]),
        ],
    )
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    emitted = [builder.build() for _ in range(20)]

    assert all("ts_backfill" not in expression for expression in emitted if expression)
    snapshot = stats.snapshot()
    assert snapshot["mutation_duplicate_skipped"] >= 1 or snapshot["mutation_rejected_unsafe"] >= 1


def test_phase_c_mutation_flags_off_legacy_behavior_remains_unchanged(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    monkeypatch.delenv("WQ_MUTATION_ENGINE", raising=False)
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(tmp_path / "memory"))

    builder = ControlledTsExpressionBuilder([_op("ts_rank")], [_field("sales_growth")])

    assert builder.mutation_engine is None
    assert builder.build() == "ts_rank(sales_growth, 20)"


def test_phase_c_mutation_emissions_remain_whitelisted(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = _enable(monkeypatch, tmp_path)
    monkeypatch.setenv("WQ_MUTATION_SHARE", "0.50")
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_record()])

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    emitted = [builder.build() for _ in range(30)]
    operators = {_primary_operator(expression) for expression in emitted if expression}

    assert operators
    assert operators.issubset(PHASE_C_MUTATION_OPERATORS)
    assert not any(
        unsafe in expression
        for expression in emitted
        if expression
        for unsafe in ("self_corr", "ts_backfill", "bucket", "reduce_", "group_", "vec_", "power", "quantile", "OPERATOR", "DATA_FIELD")
    )
