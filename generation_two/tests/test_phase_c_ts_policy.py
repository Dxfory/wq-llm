import importlib.util
from pathlib import Path

from generation_two.core.algorithmic_template_generator import AlgorithmicTemplateGenerator
from generation_two.core.controlled_ts_expression_builder import ControlledTsExpressionBuilder
from generation_two.core.expr_phase_policy import filter_operator_pool


class _BuilderStub:
    def __init__(self, expression):
        self.expression = expression
        self.calls = 0
        self.last_rejection_reason = "stub_rejected"

    def build(self):
        self.calls += 1
        return self.expression


class _SafeBuilderStub:
    def build(self):
        return "ts_rank(sales, 20)"


def _op(name, num_inputs=None, output_type=None):
    operator = {"name": name, "definition": f"{name}(input1)", "description": ""}
    if num_inputs is not None:
        operator["num_inputs"] = num_inputs
    if output_type is not None:
        operator["outputType"] = output_type
    return operator


def _field(field_id, field_type="matrix", **extra):
    field = {"id": field_id, "type": field_type}
    field.update(extra)
    return field


def test_phase_c_builder_not_called_in_phase_a_or_b(monkeypatch):
    for phase in ("A", "B"):
        monkeypatch.setenv("WQ_EXPR_PHASE", phase)
        monkeypatch.delenv("WQ_ENABLE_PHASE_C", raising=False)
        builder = _BuilderStub("ts_min(sales, 20)")
        generator = AlgorithmicTemplateGenerator([_op("ts_min")], [_field("sales"), _field("assets")])
        generator.phase_c_ts_builder = builder
        generator.safe_expression_builder = _SafeBuilderStub()

        assert generator.generate_placeholder_expression() == "ts_rank(sales, 20)"
        assert builder.calls == 0


def test_phase_c_builder_runs_when_enabled_by_env_flag(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "B")
    monkeypatch.setenv("WQ_ENABLE_PHASE_C", "1")
    builder = _BuilderStub("ts_min(sales, 20)")
    generator = AlgorithmicTemplateGenerator([_op("ts_min")], [_field("sales"), _field("assets")])
    generator.phase_c_ts_builder = builder
    generator.safe_expression_builder = _SafeBuilderStub()

    assert generator.generate_placeholder_expression() == "ts_min(sales, 20)"
    assert builder.calls == 1


def test_controlled_ts_builder_emits_only_whitelisted_ts_operators(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    allowed = set(ControlledTsExpressionBuilder.CONTROLLED_WHITELIST)

    for name in allowed:
        expression = ControlledTsExpressionBuilder(
            [_op(name, num_inputs=2 if name in ControlledTsExpressionBuilder.BINARY_LOOKBACKS else 1)],
            [_field("assets"), _field("sales")],
        ).build()
        assert expression is not None
        assert expression.split("(", 1)[0] in allowed

    builder = ControlledTsExpressionBuilder([_op("ts_add", num_inputs=2)], [_field("assets"), _field("sales")])
    assert builder.build() is None
    assert builder.last_rejection_reason == "ts_operator_not_whitelisted"


def test_unary_phase_c_ts_operators_include_explicit_lookback(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    expected = {
        "ts_mean": ", 20)",
        "ts_delta": ", 5)",
        "ts_rank": ", 20)",
        "ts_std_dev": ", 20)",
        "ts_zscore": ", 20)",
        "ts_min": ", 20)",
        "ts_max": ", 20)",
    }

    for name, suffix in expected.items():
        expression = ControlledTsExpressionBuilder([_op(name, num_inputs=1)], [_field("sales")]).build()
        assert expression == f"{name}(sales{suffix}"


def test_ts_corr_and_covariance_require_two_fields_plus_lookback(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")

    for name in ("ts_corr", "ts_covariance"):
        expression = ControlledTsExpressionBuilder([_op(name, num_inputs=2)], [_field("assets"), _field("sales")]).build()
        assert expression == f"{name}(assets, sales, 20)"

        builder = ControlledTsExpressionBuilder([_op(name, num_inputs=2)], [_field("sales")])
        assert builder.build() is None
        assert builder.last_rejection_reason == "ts_missing_second_field"


def test_ts_regression_requires_y_x_and_lookback(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    expression = ControlledTsExpressionBuilder([_op("ts_regression", num_inputs=2)], [_field("returns"), _field("sales")]).build()

    assert expression == "ts_regression(returns, sales, 60)"

    builder = ControlledTsExpressionBuilder([_op("ts_regression", num_inputs=2)], [_field("returns")])
    assert builder.build() is None
    assert builder.last_rejection_reason == "ts_missing_second_field"


def test_malformed_phase_c_ts_variants_are_rejected(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder([_op("ts_log", num_inputs=1)], [_field("sales")])

    assert builder.build() is None
    assert builder.last_rejection_reason == "ts_operator_not_whitelisted"


def test_event_fields_are_rejected(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    builder = ControlledTsExpressionBuilder(
        [_op("ts_mean", num_inputs=1)],
        [_field("earnings_event", is_event_input=True)],
    )

    assert builder.build() is None
    assert builder.last_rejection_reason == "ts_event_field_rejected"


def test_compiler_knowledge_pending_is_not_read_by_runtime():
    runtime_files = [
        Path("generation_two/core/algorithmic_template_generator.py"),
        Path("generation_two/core/safe_expression_builder.py"),
        Path("generation_two/ollama/ollama_manager.py"),
    ]

    for path in runtime_files:
        assert "compiler_knowledge_pending" not in path.read_text(encoding="utf-8")


def test_review_compiler_knowledge_rejects_guessed_ts_replacements(tmp_path):
    module = _load_review_tool()
    approved = tmp_path / "approved.json"
    pending = tmp_path / "pending.json"
    approved.write_text('{"rules": []}', encoding="utf-8")
    pending.write_text(
        '{"pending_rules": [{"from": "log", "to": "ts_log(input1, 20)"}, {"replacement": "ts_add(input1, input2)"}]}',
        encoding="utf-8",
    )

    result = module.review_compiler_knowledge(approved, pending)

    assert result["accepted"] is False
    assert any("ts_log" in issue for issue in result["issues"])
    assert any("ts_add" in issue for issue in result["issues"])


def test_generic_fallback_stays_phase_a_safe_in_phase_c(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    operators = [_op("rank"), _op("ts_mean"), _op("ts_min"), _op("group_rank"), _op("vec_avg"), _op("reduce_sum")]

    filtered, counts = filter_operator_pool(operators, context="phase_c_generic_test")
    names = [op["name"] for op in filtered]

    assert names == ["rank", "ts_mean"]
    assert counts["ts"] == 1
    assert counts["group"] == 1
    assert counts["vec"] == 1
    assert counts["reduce"] == 1


def _load_review_tool():
    path = Path("generation_two/tools/review_compiler_knowledge.py")
    spec = importlib.util.spec_from_file_location("review_compiler_knowledge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
