import re

from generation_two.core.algorithmic_template_generator import (
    PHASE_C_DETERMINISTIC_OPERATOR_NAMES,
    build_phase_c_deterministic_operator_pool,
    is_phase_c_operator_candidate_allowed,
)
from generation_two.core.controlled_ts_expression_builder import ControlledTsExpressionBuilder
from generation_two.core.runtime_generation_stats import get_runtime_generation_stats
from generation_two.gui.components.workflow_steps.step4_generation import (
    filter_step4_operator_candidates,
    is_step4_success_candidate,
)


APPROVED_TS = set(PHASE_C_DETERMINISTIC_OPERATOR_NAMES)
DISALLOWED = (
    "reduce_avg",
    "reduce_range",
    "group_backfill",
    "vec_avg",
    "bucket",
    "trade_when",
    "power",
    "quantile",
    "signed_power",
    "self_corr",
    "ts_backfill",
    "ts_add",
    "ts_log",
)


def _op(name):
    return {"name": name, "definition": f"{name}(input1)", "description": ""}


def _field(field_id, field_type="matrix"):
    return {"id": field_id, "type": field_type}


def _fields():
    return [_field("sales"), _field("assets"), _field("returns"), _field("cashflow")]


def _operator_names(operators):
    return [operator["name"] for operator in operators]


def test_phase_c_does_not_fall_back_to_original_full_operator_pool(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    stats = get_runtime_generation_stats()
    stats.reset()

    original_pool = [_op(name) for name in DISALLOWED]
    filtered = filter_step4_operator_candidates(original_pool)

    names = set(_operator_names(filtered))
    assert names == APPROVED_TS
    assert not names.intersection(DISALLOWED)
    reasons = stats.snapshot()["rejection_reason_counts"]
    assert reasons["phase_c_operator_pool_fallback_prevented"] >= 1
    assert reasons["phase_c_safe_operator_pool_empty"] >= 1
    assert reasons["phase_c_deterministic_operator_pool_used"] >= 1


def test_phase_c_step4_rejects_disallowed_generic_candidates(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")

    for name in DISALLOWED:
        assert not is_phase_c_operator_candidate_allowed(_op(name)), name

    mixed = [_op("ts_rank"), *[_op(name) for name in DISALLOWED], _op("ts_corr")]
    filtered = filter_step4_operator_candidates(mixed)

    assert _operator_names(filtered) == ["ts_rank", "ts_corr"]


def test_phase_c_deterministic_operator_pool_uses_only_approved_ts_whitelist(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")

    pool = build_phase_c_deterministic_operator_pool([_op("reduce_avg"), _op("bucket")])

    assert _operator_names(pool) == list(PHASE_C_DETERMINISTIC_OPERATOR_NAMES)
    assert set(_operator_names(pool)) == APPROVED_TS


def test_duplicate_retry_changes_operator_field_or_lookback(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder(
        [_op(name) for name in PHASE_C_DETERMINISTIC_OPERATOR_NAMES] + [_op("reverse"), _op("subtract")],
        _fields(),
    )

    first = builder.build()
    second = builder.build()

    assert first
    assert second
    assert second != first


def test_stored_successful_templates_contain_no_unreplaced_operator_placeholders():
    valid, reason = is_step4_success_candidate(
        "OPERATOR1(DATA_FIELD1, 20)",
        "ts_rank(sales, 20)",
    )

    assert not valid
    assert reason == "step4_unreplaced_placeholder"


def test_generated_phase_c_templates_have_explicit_lookbacks(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder(
        [_op(name) for name in PHASE_C_DETERMINISTIC_OPERATOR_NAMES] + [_op("reverse"), _op("subtract")],
        _fields(),
    )

    expressions = [builder.build() for _ in range(8)]
    expressions = [expression for expression in expressions if expression]

    assert expressions
    for expression in expressions:
        assert re.search(r"ts_[a-z_]+\([^)]*,\s*(5|10|20|30|60)\)", expression)
        assert "OPERATOR" not in expression


def test_phase_c_pool_behavior_activated_by_env_flag(monkeypatch):
    monkeypatch.delenv("WQ_EXPR_PHASE", raising=False)
    monkeypatch.setenv("WQ_ENABLE_PHASE_C", "1")

    filtered = filter_step4_operator_candidates([_op("reduce_avg"), _op("ts_mean")])

    assert _operator_names(filtered) == ["ts_mean"]
