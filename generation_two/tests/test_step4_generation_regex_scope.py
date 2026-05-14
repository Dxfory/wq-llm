from generation_two.gui.components.workflow_steps.step4_generation import (
    get_step4_generation_slot_count,
    get_step4_generation_slots_label_text,
    is_step4_success_candidate,
    normalize_step4_expression_key,
)


def test_expression_normalization_does_not_raise_unboundlocalerror():
    assert normalize_step4_expression_key(" ts_rank( sales,\n20 ) ") == "ts_rank( sales, 20 )"


def test_none_template_does_not_crash_duplicate_normalization():
    assert normalize_step4_expression_key(None) == ""

    valid, reason = is_step4_success_candidate(None)
    assert not valid
    assert reason == "step4_none_or_empty_template"


def test_malformed_template_does_not_crash_duplicate_normalization():
    malformed = {"template": "ts_rank(sales, 20)"}

    assert normalize_step4_expression_key(malformed) == ""

    valid, reason = is_step4_success_candidate("log(sales, 20)", "log(sales, 20)")
    assert not valid
    assert reason == "step4_malformed_unary"


def test_generation_slot_count_env_is_respected_in_display(monkeypatch):
    monkeypatch.setenv("WQ_GENERATION_SLOT_COUNT", "2")
    monkeypatch.setenv("WQ_UI_SLOT_COUNT", "8")

    slot_count = get_step4_generation_slot_count()

    assert slot_count == 2
    assert get_step4_generation_slots_label_text(slot_count) == "Generation Slots (2 concurrent):"
