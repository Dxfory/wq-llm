from generation_two.core.runtime_generation_stats import get_runtime_generation_stats
from generation_two.core.template_generator import TemplateGenerator
from generation_two.ollama.ollama_manager import OllamaManager


def _op(name, definition=None):
    return {"name": name, "definition": definition or f"{name}(input1)", "description": ""}


def _field(field_id, **extra):
    field = {"id": field_id, "type": "matrix"}
    field.update(extra)
    return field


def test_incomplete_ollama_placeholder_selection_is_rejected(monkeypatch):
    stats = get_runtime_generation_stats()
    stats.reset()
    manager = OllamaManager()
    monkeypatch.setattr(
        manager,
        "generate",
        lambda *args, **kwargs: '{"operators": {"OPERATOR1": 0}, "fields": {"DATA_FIELD1": 0}}',
    )

    selection = manager.select_operators_and_fields_by_index(
        "OPERATOR1(OPERATOR2(DATA_FIELD1))",
        [_op("rank"), _op("ts_rank")],
        [_field("sales")],
    )

    assert selection is None
    assert stats.snapshot()["rejection_reason_counts"]["missing_placeholder_selection"] == 1


def test_unary_operator_with_extra_numeric_parameter_is_rejected(monkeypatch):
    stats = get_runtime_generation_stats()
    stats.reset()
    manager = OllamaManager()
    monkeypatch.setattr(
        manager,
        "select_operators_and_fields_by_index",
        lambda *args, **kwargs: {"operators": {"OPERATOR1": 0}, "fields": {"DATA_FIELD1": 0}},
    )

    result = manager.replace_placeholders_with_selection(
        "OPERATOR1(DATA_FIELD1, 20)",
        [_op("log")],
        [_field("sales")],
    )

    assert result is None
    assert stats.snapshot()["rejection_reason_counts"]["malformed_unary_extra_param"] == 1


def test_binary_operator_with_missing_input_is_rejected(monkeypatch):
    stats = get_runtime_generation_stats()
    stats.reset()
    manager = OllamaManager()
    monkeypatch.setattr(
        manager,
        "select_operators_and_fields_by_index",
        lambda *args, **kwargs: {"operators": {"OPERATOR1": 0}, "fields": {"DATA_FIELD1": 0}},
    )

    result = manager.replace_placeholders_with_selection(
        "OPERATOR1(DATA_FIELD1)",
        [_op("add", "add(input1, input2)")],
        [_field("sales")],
    )

    assert result is None
    assert stats.snapshot()["rejection_reason_counts"]["operator_arity_mismatch"] == 1


def test_unsafe_event_field_is_not_selected_for_replacement(monkeypatch):
    manager = OllamaManager()
    monkeypatch.setattr(
        manager,
        "generate",
        lambda *args, **kwargs: '{"operators": {"OPERATOR1": 0}, "fields": {"DATA_FIELD1": 0}}',
    )

    result = manager.replace_placeholders_with_selection(
        "OPERATOR1(DATA_FIELD1)",
        [_op("rank")],
        [
            _field("event_surprise", is_event_input=True),
            _field("sales"),
        ],
    )

    assert result == "rank(sales)"
    assert "event_surprise" not in result


def test_fallback_does_not_leave_unreplaced_operator_placeholders():
    stats = get_runtime_generation_stats()
    stats.reset()
    generator = TemplateGenerator()

    result = generator._replace_operator_placeholders(
        "OPERATOR2(DATA_FIELD1)",
        [_op("rank")],
    )

    assert result is None
    assert stats.snapshot()["rejection_reason_counts"]["missing_placeholder_selection"] == 1
