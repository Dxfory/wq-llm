from generation_two.core.controlled_ts_expression_builder import ControlledTsExpressionBuilder
from generation_two.core.runtime_generation_stats import get_runtime_generation_stats
from generation_two.core.template_generator import TemplateGenerator
from generation_two.ollama.ollama_manager import OllamaManager


def _op(name):
    return {"name": name, "definition": f"{name}(input1)", "description": ""}


def _field(field_id, field_type="matrix", **extra):
    field = {"id": field_id, "type": field_type}
    field.update(extra)
    return field


def _all_ops():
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
            "log",
            "sqrt",
            "add",
            "multiply",
            "divide",
        )
    ]


def _fields():
    return [
        _field("eps_revision", description="estimate revision eps"),
        _field("sales_growth", description="fundamental sales growth revenue"),
        _field("model_score", description="model prediction score"),
        _field("return_volatility", description="return volatility risk"),
    ]


def test_all_deterministic_template_families_emit_parseable_expressions(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder(_all_ops(), _fields())

    for family in (
        "momentum_revision",
        "level_normalization",
        "stability_volatility",
        "fundamental_trend_quality",
        "model_prediction_stability",
        "pairwise_relationship",
    ):
        expression = builder.build(family=family)
        valid, reason = builder.validate_expression_shape(expression)
        assert valid, (family, expression, reason)


def test_phase_c_expression_uses_no_guessed_ts_operators(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder(_all_ops() + [_op("ts_add")], _fields())

    for _ in range(8):
        expression = builder.build()
        if expression:
            assert "ts_add" not in expression
            assert "ts_subtract" not in expression
            assert "ts_multiply" not in expression
            assert "ts_divide" not in expression
            assert "ts_log" not in expression
            assert "ts_sqrt" not in expression


def test_all_ts_calls_include_explicit_lookbacks(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder(_all_ops(), _fields())
    expression = builder.build(family="pairwise_relationship")

    valid, reason = builder.validate_expression_shape(expression)
    assert valid, reason
    assert ", 20)" in expression or ", 60)" in expression


def test_pairwise_ts_expressions_require_two_different_fields(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder(_all_ops(), [_field("sales_growth")])

    assert builder.build(family="pairwise_relationship") is None
    assert builder.last_rejection_reason == "ts_missing_second_field"


def test_event_input_fields_are_rejected_before_construction(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    stats = get_runtime_generation_stats()
    stats.reset()
    builder = ControlledTsExpressionBuilder(_all_ops(), [_field("earnings_event", is_event_input=True)])

    assert builder.build() is None
    snapshot = stats.snapshot()
    assert snapshot["ts_event_field_rejections"] >= 1
    assert snapshot["rejection_reason_counts"]["ts_event_field_rejected"] >= 1


def test_duplicate_expressions_are_regenerated_or_rejected(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder(_all_ops(), _fields())

    first = builder.build(family="level_normalization")
    second = builder.build(family="level_normalization")

    assert first
    assert second is None or second != first


def test_ollama_invalid_selection_falls_back_safely(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    manager = OllamaManager()
    monkeypatch.setattr(manager, "select_operators_and_fields_by_index", lambda *args, **kwargs: None)

    expression = manager.generate_template(
        "test",
        available_operators=_all_ops(),
        available_fields=_fields(),
        use_algorithmic_generation=True,
    )

    assert expression
    assert "OPERATOR" not in expression
    assert "DATA_FIELD" not in expression


def test_generated_expressions_do_not_contain_unreplaced_placeholders(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder(_all_ops(), _fields())

    expression = builder.build()

    assert "OPERATOR" not in expression
    assert "DATA_FIELD" not in expression


def test_unary_extra_parameter_malformed_expressions_are_rejected(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder(_all_ops(), _fields())

    for expression in ("log(sales_growth, 20)", "sqrt(sales_growth, 20)", "abs(sales_growth, 20)"):
        valid, reason = builder.validate_expression_shape(expression)
        assert not valid
        assert reason == "ts_malformed_expression"


def test_binary_missing_input_malformed_expressions_are_rejected(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder(_all_ops(), _fields())

    for expression in ("add(sales_growth)", "subtract(sales_growth)", "multiply(sales_growth)", "divide(sales_growth)"):
        valid, reason = builder.validate_expression_shape(expression)
        assert not valid
        assert reason == "ts_malformed_expression"


def test_template_generator_rejects_guessed_ts_operator_replacement():
    generator = TemplateGenerator()

    result = generator._replace_operator_placeholders(
        "OPERATOR1(DATA_FIELD1, DATA_FIELD2)",
        [{"name": "ts_add"}],
    )

    assert result is None
