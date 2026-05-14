import json
import re

from generation_two.core.controlled_ts_expression_builder import ControlledTsExpressionBuilder
from generation_two.core.economic_alpha_library import get_allowed_lookbacks, get_family_for_field, get_preferred_operators
from generation_two.core.result_aware_generation import ALLOWED_PHASE_C_TS_OPERATORS
from generation_two.core.runtime_generation_stats import get_runtime_generation_stats


def _enable_phase_c(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    monkeypatch.delenv("WQ_RESULT_AWARE_GENERATION", raising=False)
    monkeypatch.delenv("WQ_MUTATION_ENGINE", raising=False)


def _op(name):
    return {"name": name, "definition": f"{name}(input1)", "description": ""}


def _ops(names=None):
    names = names or sorted(ALLOWED_PHASE_C_TS_OPERATORS)
    return [_op(name) for name in names] + [_op("reverse"), _op("subtract")]


def _field(field_id, field_type="matrix"):
    return {"id": field_id, "type": field_type}


def _economic_fields():
    return [
        _field("smart_ests"),
        _field("assets_total"),
        _field("gross_margin"),
        _field("returns_20d"),
    ]


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _memory_record(expression, operators, fields, lookbacks, sharpe=1.5):
    return {
        "alpha_key": expression,
        "expression": expression,
        "metrics": {"sharpe": sharpe},
        "features": {
            "operators": operators,
            "fields": fields,
            "lookbacks": lookbacks,
            "template_family": "memory_backed",
        },
        "labels": {"quality_tag": "elite"},
    }


def _operators_in(expression):
    return set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression))


def _field_args(expression):
    return set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", expression)) - _operators_in(expression)


def test_economic_library_disabled_by_default(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.delenv("WQ_ECONOMIC_ALPHA_LIBRARY", raising=False)
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(["ts_rank", "ts_delta", "ts_mean"]), _economic_fields())
    expression = builder.build()

    assert expression
    assert stats.snapshot()["economic_candidate_emitted"] == 0


def test_explicit_zero_preserves_legacy_behavior(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "0")
    get_runtime_generation_stats().reset()
    fields = _economic_fields()

    disabled = ControlledTsExpressionBuilder(_ops(["ts_rank", "ts_delta", "ts_mean"]), fields)
    zero_flag = ControlledTsExpressionBuilder(_ops(["ts_rank", "ts_delta", "ts_mean"]), fields)

    assert disabled.build() == zero_flag.build()


def test_enabled_can_emit_safe_economic_phase_c_expression(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ECON_FAMILY_EXPLORE_SHARE", "1")
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(["ts_rank", "ts_delta", "ts_mean", "ts_zscore"]), _economic_fields())
    expression = builder.build()

    assert expression
    operators = _operators_in(expression)
    assert operators <= ALLOWED_PHASE_C_TS_OPERATORS
    assert "smart_ests" in expression
    assert stats.snapshot()["economic_candidate_emitted"] == 1


def test_quality_gate_disabled_by_default_does_not_filter_economic_candidate(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ECON_FAMILY_EXPLORE_SHARE", "1")
    monkeypatch.setenv("WQ_ALPHA_MIN_QUALITY_SCORE", "1")
    monkeypatch.delenv("WQ_ALPHA_QUALITY_GATE", raising=False)
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(["ts_delta", "ts_rank"]), [_field("smart_ests")])
    expression = builder.build()

    assert expression == "ts_delta(smart_ests, 5)"
    snapshot = stats.snapshot()
    assert snapshot["economic_candidate_emitted"] == 1
    assert snapshot["alpha_quality_gate_enabled"] == 0
    assert snapshot["alpha_quality_score_computed"] == 0


def test_quality_gate_enabled_scores_and_accepts_candidate(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ALPHA_QUALITY_GATE", "1")
    monkeypatch.setenv("WQ_ALPHA_EXPLORE_SHARE", "1")
    monkeypatch.setenv("WQ_ALPHA_MIN_QUALITY_SCORE", "0")
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(["ts_delta", "ts_rank"]), [_field("smart_ests")])
    expression = builder.build()

    assert expression == "ts_delta(smart_ests, 5)"
    snapshot = stats.snapshot()
    assert snapshot["alpha_quality_gate_enabled"] == 1
    assert snapshot["alpha_quality_score_computed"] >= 1
    assert snapshot["alpha_quality_candidate_accepted"] == 1


def test_quality_gate_rejects_low_score_and_falls_back(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ALPHA_QUALITY_GATE", "1")
    monkeypatch.setenv("WQ_ALPHA_EXPLORE_SHARE", "1")
    monkeypatch.setenv("WQ_ALPHA_MIN_QUALITY_SCORE", "1")
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(["ts_delta", "ts_rank"]), [_field("smart_ests")])
    expression = builder.build()

    assert expression
    snapshot = stats.snapshot()
    assert snapshot["economic_candidate_emitted"] == 0
    assert snapshot["alpha_quality_candidate_rejected"] >= 1
    assert snapshot["alpha_quality_fallback_to_result_aware"] >= 1


def test_quality_gate_rejects_duplicate_economic_candidate(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ALPHA_QUALITY_GATE", "1")
    monkeypatch.setenv("WQ_ALPHA_EXPLORE_SHARE", "1")
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(["ts_delta", "ts_rank"]), [_field("smart_ests")])
    builder.generated_expressions.add("ts_delta(smart_ests, 5)")
    expression_info = builder._build_economic_expression(builder._numeric_fields())

    assert expression_info is None
    snapshot = stats.snapshot()
    assert snapshot["alpha_quality_duplicate_rejected"] >= 1
    assert snapshot["alpha_quality_candidate_rejected"] >= 1


def test_quality_gate_heavy_candidate_requires_higher_score(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ALPHA_QUALITY_GATE", "1")
    monkeypatch.setenv("WQ_ALPHA_EXPLORE_SHARE", "1")
    monkeypatch.setenv("WQ_ECON_HEAVY_SHARE_CAP", "1")
    monkeypatch.setenv("WQ_ALPHA_HEAVY_MIN_SCORE", "0.99")
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(["ts_corr"]), [_field("volatility"), _field("beta")])
    expression_info = builder._build_economic_expression(builder._numeric_fields())

    assert expression_info is None
    snapshot = stats.snapshot()
    assert snapshot["alpha_quality_heavy_rejected"] >= 1
    assert snapshot["alpha_quality_candidate_rejected"] >= 1


def test_economic_generation_is_phase_c_only(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "A")
    monkeypatch.delenv("WQ_ENABLE_PHASE_C", raising=False)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(["ts_rank", "ts_delta"]), _economic_fields())
    expression = builder.build()

    assert expression is None
    assert stats.snapshot()["economic_candidate_emitted"] == 0


def test_economic_generation_does_not_invent_fields(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ECON_FAMILY_EXPLORE_SHARE", "1")
    fields = [_field("innovation_score"), _field("qes_sinc")]

    builder = ControlledTsExpressionBuilder(_ops(["ts_rank", "ts_delta", "ts_zscore"]), fields)
    expression = builder.build()

    assert expression
    allowed_fields = {field["id"] for field in fields}
    assert {token for token in _field_args(expression) if not token.isdigit()} <= allowed_fields


def test_family_operator_and_lookback_compatibility(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ECON_FAMILY_EXPLORE_SHARE", "1")
    get_runtime_generation_stats().reset()

    builder = ControlledTsExpressionBuilder(_ops(["ts_delta", "ts_rank", "ts_mean"]), [_field("smart_ests")])
    expression = builder.build()

    family = get_family_for_field("smart_ests")
    operator = next(iter(_operators_in(expression)))
    lookback = int(re.search(r",\s*(\d+)\)", expression).group(1))
    assert operator in get_preferred_operators(family)
    assert lookback in get_allowed_lookbacks(family)


def test_fallback_when_no_matching_economic_fields(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ECON_FAMILY_EXPLORE_SHARE", "1")
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(["ts_rank", "ts_delta"]), [_field("unmapped_xyz")])
    expression = builder.build()

    assert expression
    snapshot = stats.snapshot()
    assert snapshot["economic_no_matching_fields"] >= 1
    assert snapshot["economic_fallback_to_result_aware"] >= 1


def test_heavy_economic_candidate_is_rejected_when_cap_zero(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ECON_FAMILY_EXPLORE_SHARE", "1")
    monkeypatch.setenv("WQ_ECON_HEAVY_SHARE_CAP", "0")
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(["ts_corr"]), [_field("volatility"), _field("beta")])
    expression_info = builder._build_economic_expression(builder._numeric_fields())

    assert expression_info is None
    assert stats.snapshot()["economic_heavy_rejected"] >= 1


def test_result_aware_strong_memory_beats_economic_generation(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    get_runtime_generation_stats().reset()
    memory_dir = tmp_path / "memory"
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [_memory_record("ts_delta(assets_total, 10)", ["ts_delta"], ["assets_total"], [10])],
    )
    monkeypatch.setenv("WQ_RESULT_AWARE_GENERATION", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(memory_dir))
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ECON_FAMILY_EXPLORE_SHARE", "1")

    builder = ControlledTsExpressionBuilder(_ops(), _economic_fields())
    expression = builder.build()

    assert expression == "ts_delta(assets_total, 10)"
    assert get_runtime_generation_stats().snapshot()["economic_candidate_emitted"] == 0


def test_economic_outputs_reject_unsafe_operators(monkeypatch):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_ECONOMIC_ALPHA_LIBRARY", "1")
    monkeypatch.setenv("WQ_ECON_FAMILY_EXPLORE_SHARE", "1")

    builder = ControlledTsExpressionBuilder(
        _ops(["ts_rank", "ts_delta", "self_corr", "ts_backfill", "bucket"]),
        [_field("pred_surps")],
    )
    expression = builder.build()

    assert expression
    assert not any(unsafe in expression for unsafe in ("self_corr", "ts_backfill", "bucket", "trade_when"))
