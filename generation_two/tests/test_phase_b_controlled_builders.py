from generation_two.core.algorithmic_template_generator import AlgorithmicTemplateGenerator
from generation_two.core.controlled_group_expression_builder import ControlledGroupExpressionBuilder
from generation_two.core.controlled_reduce_expression_builder import ControlledReduceExpressionBuilder
from generation_two.core.controlled_vector_expression_builder import ControlledVectorExpressionBuilder
from generation_two.core.runtime_generation_stats import get_runtime_generation_stats


class _BuilderStub:
    def __init__(self, expression=None, reason="stub_rejected"):
        self.expression = expression
        self.last_rejection_reason = reason
        self.calls = 0

    def build(self):
        self.calls += 1
        return self.expression


class _SafeBuilderStub:
    def __init__(self, expression):
        self.expression = expression
        self.calls = 0

    def build(self):
        self.calls += 1
        return self.expression


def _op(name, definition=None, num_inputs=None, min_inputs=None):
    op = {
        "name": name,
        "definition": definition or f"{name}(input1)",
        "description": "",
    }
    if num_inputs is not None:
        op["num_inputs"] = num_inputs
    if min_inputs is not None:
        op["min_inputs"] = min_inputs
    return op


def _field(field_id, field_type):
    return {"id": field_id, "type": field_type}


def test_vector_builder_returns_none_on_incompatible_field_type():
    builder = ControlledVectorExpressionBuilder(
        [_op("vec_avg")],
        [_field("sales", "matrix")],
    )

    assert builder.build() is None
    assert builder.last_rejection_reason == "phase_b_vector_no_compatible_field"


def test_group_builder_returns_none_when_group_field_missing():
    builder = ControlledGroupExpressionBuilder(
        [_op("group_rank", "group_rank(input1, group)")],
        [_field("sales", "matrix")],
    )

    assert builder.build() is None
    assert builder.last_rejection_reason == "phase_b_group_missing_group_field"


def test_reduce_builder_returns_none_on_unsupported_arity():
    builder = ControlledReduceExpressionBuilder(
        [_op("reduce_sum", "reduce_sum(input1, filter)", num_inputs=2, min_inputs=2)],
        [_field("analyst_vector", "vector")],
    )

    assert builder.build() is None
    assert builder.last_rejection_reason == "phase_b_reduce_unsupported_arity"


def test_phase_b_builder_never_runs_in_phase_a(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "A")
    monkeypatch.delenv("WQ_ENABLE_PHASE_B", raising=False)
    phase_b_builder = _BuilderStub("vec_avg(analyst_vector)")
    safe_builder = _SafeBuilderStub("ts_rank(sales, 20)")
    generator = AlgorithmicTemplateGenerator([_op("vec_avg")], [_field("analyst_vector", "vector")])
    generator.phase_b_builders = [phase_b_builder]
    generator.safe_expression_builder = safe_builder

    assert generator.generate_placeholder_expression() == "ts_rank(sales, 20)"
    assert phase_b_builder.calls == 0
    assert safe_builder.calls == 1


def test_phase_b_fallback_order_is_preserved(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "B")
    stats = get_runtime_generation_stats()
    stats.reset()

    phase_b_builder = _BuilderStub(None, "phase_b_stub_rejected")
    safe_builder = _SafeBuilderStub("ts_rank(sales, 20)")
    generator = AlgorithmicTemplateGenerator([_op("vec_avg")], [_field("sales", "matrix")])
    generator.phase_b_builders = [phase_b_builder]
    generator.safe_expression_builder = safe_builder

    assert generator.generate_placeholder_expression() == "ts_rank(sales, 20)"
    assert phase_b_builder.calls == 1
    assert safe_builder.calls == 1
    assert stats.snapshot()["rejection_reason_counts"]["phase_b_stub_rejected"] == 1


def test_phase_b_specialized_builder_runs_before_safe_builder(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "B")
    phase_b_builder = _BuilderStub("vec_avg(analyst_vector)")
    safe_builder = _SafeBuilderStub("ts_rank(sales, 20)")
    generator = AlgorithmicTemplateGenerator([_op("vec_avg")], [_field("analyst_vector", "vector")])
    generator.phase_b_builders = [phase_b_builder]
    generator.safe_expression_builder = safe_builder

    assert generator.generate_placeholder_expression() == "vec_avg(analyst_vector)"
    assert phase_b_builder.calls == 1
    assert safe_builder.calls == 0
