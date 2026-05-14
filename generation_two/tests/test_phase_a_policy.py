from generation_two.core.algorithmic_template_generator import AlgorithmicTemplateGenerator
from generation_two.core.expr_phase_policy import filter_operator_pool, get_expr_phase
from generation_two.core.template_generator import TemplateGenerator


def _ops(names):
    return [{"name": name, "definition": f"{name}(input1)", "description": ""} for name in names]


def test_phase_defaults_to_a(monkeypatch):
    monkeypatch.delenv("WQ_EXPR_PHASE", raising=False)
    monkeypatch.delenv("WQ_ENABLE_PHASE_B", raising=False)
    monkeypatch.delenv("WQ_ENABLE_PHASE_C", raising=False)

    assert get_expr_phase() == "A"


def test_phase_a_filters_blocked_operator_families(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "A")
    operators = _ops(
        [
            "rank",
            "group_rank",
            "reduce_sum",
            "vec_avg",
            "trade_when",
            "bucket",
            "ts_rank",
            "ts_sum",
            "add",
            "signed_power",
        ]
    )

    filtered, counts = filter_operator_pool(operators, context="test")
    names = [op["name"] for op in filtered]

    assert names == ["rank", "ts_rank"]
    assert counts["group"] == 1
    assert counts["reduce"] == 1
    assert counts["vec"] == 1
    assert counts["special"] == 2
    assert counts["ts"] == 1
    assert counts["generic_arithmetic"] == 2


def test_algorithmic_selection_prompt_uses_phase_policy(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "A")
    generator = AlgorithmicTemplateGenerator(
        _ops(["rank", "group_rank", "ts_mean", "ts_sum", "divide"]),
        [{"id": "field_a"}, {"id": "field_b"}],
    )

    prompt = generator.get_operator_selection_prompt(
        "OPERATOR1(DATA_FIELD1)",
        generator.operators,
        generator.data_fields,
    )

    assert prompt is not None
    assert "rank" in prompt
    assert "ts_mean" in prompt
    assert "group_rank" not in prompt
    assert "ts_sum" not in prompt
    assert "divide" not in prompt


def test_template_generator_operator_selection_does_not_widen_pool(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "A")
    template_generator = TemplateGenerator()
    operators = _ops(["group_rank", "reduce_sum", "trade_when", "divide"])

    assert template_generator._select_operators_v2(operators, num_operators=2) == []
