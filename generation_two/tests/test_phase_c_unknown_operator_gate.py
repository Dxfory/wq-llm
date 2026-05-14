from generation_two.core.algorithmic_template_generator import (
    AlgorithmicTemplateGenerator,
    final_expression_operator_gate,
)
from generation_two.core.runtime_generation_stats import get_runtime_generation_stats
from generation_two.core.template_generator import TemplateGenerator


def _op(name, num_inputs=1):
    return {"name": name, "definition": f"{name}(input1)", "num_inputs": num_inputs}


def _field(field_id, field_type="matrix"):
    return {"id": field_id, "type": field_type}


def _operators():
    return [
        _op("rank"),
        _op("reverse"),
        _op("zscore"),
        _op("abs"),
        _op("log"),
        _op("sqrt"),
        _op("subtract", num_inputs=2),
        _op("ts_mean"),
        _op("ts_delta"),
        _op("ts_rank"),
        _op("ts_std_dev"),
        _op("ts_zscore"),
        _op("ts_min"),
        _op("ts_max"),
        _op("ts_corr", num_inputs=2),
        _op("ts_covariance", num_inputs=2),
        _op("ts_regression", num_inputs=2),
        _op("ts_add", num_inputs=2),
        _op("ts_log"),
        _op("ts_sqrt"),
        _op("self_corr", num_inputs=2),
    ]


def _fields():
    return [_field("sales"), _field("assets"), _field("returns")]


def test_self_corr_is_rejected_before_simulation_ready_output(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    stats = get_runtime_generation_stats()
    stats.reset()

    generator = AlgorithmicTemplateGenerator(_operators(), _fields())

    assert not generator._is_safe_final_expression("self_corr(sales, assets, 20)")
    snapshot = stats.snapshot()
    assert snapshot["rejection_reason_counts"]["phase_c_non_whitelisted_operator"] >= 1


def test_unknown_operator_is_rejected_before_refeed_or_submission(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    stats = get_runtime_generation_stats()
    stats.reset()

    allowed, reason, rejected = final_expression_operator_gate(
        "made_up_corr(sales, assets, 20)",
        _operators(),
    )

    assert not allowed
    assert reason == "unknown_operator_final_gate"
    assert rejected == ["made_up_corr"]
    assert stats.snapshot()["rejection_reason_counts"]["unknown_operator_final_gate"] >= 1


def test_invalid_phase_c_ts_variants_are_rejected(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")

    for expression in (
        "ts_add(sales, assets)",
        "ts_log(sales, 20)",
        "ts_sqrt(sales, 20)",
    ):
        allowed, reason, rejected = final_expression_operator_gate(expression, _operators())
        assert not allowed
        assert reason == "phase_c_non_whitelisted_operator"
        assert rejected


def test_valid_phase_c_controlled_ts_expression_passes(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")

    allowed, reason, rejected = final_expression_operator_gate(
        "ts_corr(sales, assets, 20)",
        _operators(),
        controlled_source="controlled_ts",
    )

    assert allowed
    assert reason == ""
    assert rejected == []


def test_generic_fallback_remains_phase_a_safe(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")

    allowed, reason, rejected = final_expression_operator_gate(
        "ts_min(sales, 20)",
        _operators(),
        controlled_source="generic",
    )

    assert not allowed
    assert reason == "phase_c_non_whitelisted_operator"
    assert rejected == ["ts_min"]


def test_template_generator_rejects_unknown_before_validator_refeed(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    stats = get_runtime_generation_stats()
    stats.reset()

    class ValidatorStub:
        operators = _operators()

        def compile_template(self, *args, **kwargs):
            raise AssertionError("validator should not receive rejected unknown operators")

    generator = TemplateGenerator()
    generator.template_validator = ValidatorStub()

    result = generator._finalize_simulation_ready_expression(
        "unknown_corr(sales, assets, 20)",
        _operators(),
        _fields(),
    )

    assert result != "unknown_corr(sales, assets, 20)"
    assert result is None or "unknown_corr" not in result
    assert stats.snapshot()["rejection_reason_counts"]["unknown_operator_final_gate"] >= 1


def test_rejection_reason_is_recorded(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    stats = get_runtime_generation_stats()
    stats.reset()

    final_expression_operator_gate("self_corr(sales, assets, 20)", _operators())

    assert stats.snapshot()["rejection_reason_counts"]["phase_c_non_whitelisted_operator"] == 1
