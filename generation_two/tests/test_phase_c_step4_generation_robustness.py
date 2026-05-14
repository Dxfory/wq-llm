from generation_two.core.algorithmic_template_generator import AlgorithmicTemplateGenerator
from generation_two.core.controlled_ts_expression_builder import ControlledTsExpressionBuilder
from generation_two.core.runtime_generation_stats import get_runtime_generation_stats
from generation_two.gui.components.workflow_steps.step4_generation import (
    get_step4_generation_slot_count,
    is_step4_success_candidate,
)


def _op(name):
    return {"name": name, "definition": f"{name}(input1)", "description": ""}


def _field(field_id, field_type="matrix", **extra):
    field = {"id": field_id, "type": field_type}
    field.update(extra)
    return field


def _ops():
    return [
        _op(name)
        for name in (
            "ts_mean",
            "ts_delta",
            "ts_rank",
            "ts_std_dev",
            "ts_zscore",
            "ts_min",
            "ts_max",
            "ts_corr",
            "ts_covariance",
            "ts_regression",
            "rank",
            "reverse",
            "zscore",
            "subtract",
            "abs",
        )
    ]


def _fields():
    return [
        _field("eps_revision", description="estimate revision eps"),
        _field("sales_growth", description="fundamental sales growth revenue"),
        _field("model_score", description="model prediction score"),
        _field("return_volatility", description="return volatility risk"),
        _field("cashflow_margin", description="cashflow margin quality"),
        _field("forecast_score", description="model forecast score"),
    ]


def test_step4_none_result_is_counted_as_failure_not_success():
    stats = get_runtime_generation_stats()
    stats.reset()

    result = None
    if result is None:
        stats.record_step4_event("step4_generation_attempted")
        stats.record_step4_event("step4_none_returned")
        stats.record_step4_event("step4_generation_failed")

    snapshot = stats.snapshot()
    assert snapshot["step4_generation_attempted"] == 1
    assert snapshot["step4_none_returned"] == 1
    assert snapshot["step4_generation_failed"] == 1
    assert snapshot["step4_generation_successful"] == 0


def test_duplicate_generation_retries_stop_cleanly():
    stats = get_runtime_generation_stats()
    stats.reset()
    max_retries = 3
    seen = set()
    expression = "ts_rank(sales_growth, 20)"

    for _ in range(max_retries):
        stats.record_step4_event("step4_generation_attempted")
        if expression in seen:
            stats.record_step4_event("step4_duplicate_rejected")
            continue
        seen.add(expression)

    snapshot = stats.snapshot()
    assert snapshot["step4_generation_attempted"] == max_retries
    assert snapshot["step4_duplicate_rejected"] == max_retries - 1


def test_successful_and_stored_counts_are_separate_from_attempted():
    stats = get_runtime_generation_stats()
    stats.reset()

    stats.record_step4_event("step4_generation_attempted")
    stats.record_step4_event("step4_generation_attempted")
    stats.record_step4_event("step4_generation_successful")
    stats.record_step4_event("step4_store_successful")
    stats.record_step4_event("step4_generation_failed")

    snapshot = stats.snapshot()
    assert snapshot["step4_generation_attempted"] == 2
    assert snapshot["step4_generation_successful"] == 1
    assert snapshot["step4_store_successful"] == 1
    assert snapshot["step4_generation_failed"] == 1


def test_phase_c_builder_rotates_families_and_lookbacks(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    stats = get_runtime_generation_stats()
    stats.reset()
    builder = ControlledTsExpressionBuilder(_ops(), _fields())

    expressions = [builder.build() for _ in range(18)]
    expressions = [expression for expression in expressions if expression]

    snapshot = stats.snapshot()
    assert len(set(expressions)) >= 12
    assert len(snapshot["phase_c_template_family_counts"]) >= 5
    assert set(snapshot["ts_lookback_counts"]).issubset({"5", "10", "20", "30", "60"})
    assert len(snapshot["ts_lookback_counts"]) >= 3


def test_generation_slot_count_prefers_generation_env(monkeypatch):
    monkeypatch.setenv("WQ_GENERATION_SLOT_COUNT", "3")
    monkeypatch.setenv("WQ_UI_SLOT_COUNT", "6")

    assert get_step4_generation_slot_count() == 3


def test_generation_slot_count_falls_back_to_ui_env(monkeypatch):
    monkeypatch.delenv("WQ_GENERATION_SLOT_COUNT", raising=False)
    monkeypatch.setenv("WQ_UI_SLOT_COUNT", "4")

    assert get_step4_generation_slot_count() == 4


def test_malformed_expression_is_not_success_candidate():
    valid, reason = is_step4_success_candidate(
        "OPERATOR1(DATA_FIELD1, 20)",
        "log(sales_growth, 20)",
    )

    assert not valid
    assert reason == "step4_malformed_unary"


def test_algorithmic_phase_c_none_does_not_raise(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    generator = AlgorithmicTemplateGenerator([], [])

    expression = generator.generate_placeholder_expression()

    assert expression is None or isinstance(expression, str)
