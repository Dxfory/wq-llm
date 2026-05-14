import threading

from generation_two.core.algorithmic_template_generator import AlgorithmicTemplateGenerator
from generation_two.core.runtime_generation_stats import (
    extract_operator_names,
    get_runtime_generation_stats,
)


class _SafeBuilderStub:
    def __init__(self, expression):
        self.expression = expression

    def build(self):
        return self.expression


def _ops(names):
    return [{"name": name, "definition": f"{name}(input1)", "description": ""} for name in names]


def test_runtime_stats_collector_is_thread_safe():
    stats = get_runtime_generation_stats()
    stats.reset()

    def worker():
        for _ in range(100):
            stats.increment("submitted_count")
            stats.record_rejection("duplicate")

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    snapshot = stats.snapshot()
    assert snapshot["submitted_count"] == 500
    assert snapshot["rejection_reason_counts"]["duplicate"] == 500


def test_algorithmic_generation_records_safe_and_placeholder_hits(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "A")
    stats = get_runtime_generation_stats()
    stats.reset()

    generator = AlgorithmicTemplateGenerator(_ops(["rank"]), [{"id": "field_a"}])
    generator.safe_expression_builder = _SafeBuilderStub("ts_rank(field_a, 20)")

    assert generator.generate_placeholder_expression() == "ts_rank(field_a, 20)"
    snapshot = stats.snapshot()
    assert snapshot["safe_builder_hits"] == 1
    assert snapshot["operator_usage_counts"]["ts_rank"] == 1

    generator.safe_expression_builder = _SafeBuilderStub(None)
    assert "OPERATOR" in generator.generate_placeholder_expression(max_operators=1)
    assert stats.snapshot()["algorithmic_placeholder_hits"] == 1


def test_phase_blocked_counts_are_recorded_from_selection_prompt(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "A")
    stats = get_runtime_generation_stats()
    stats.reset()

    generator = AlgorithmicTemplateGenerator(
        _ops(["rank", "group_rank", "reduce_sum", "vec_avg", "ts_sum", "divide"]),
        [{"id": "field_a"}],
    )
    prompt = generator.get_operator_selection_prompt(
        "OPERATOR1(DATA_FIELD1)",
        generator.operators,
        generator.data_fields,
    )

    assert prompt is not None
    counts = stats.snapshot()["phase_blocked_operator_counts"]
    assert counts["group"] == 1
    assert counts["reduce"] == 1
    assert counts["vec"] == 1
    assert counts["ts"] == 1
    assert counts["generic_arithmetic"] == 1


def test_extract_operator_names_ignores_placeholders():
    assert extract_operator_names("OPERATOR1(ts_rank(field_a, 20))") == ["ts_rank"]
