from generation_two.core.slot_manager import SlotManager, get_ui_slot_count


def test_ui_slot_count_uses_env_value(monkeypatch):
    monkeypatch.setenv("WQ_UI_SLOT_COUNT", "6")

    assert get_ui_slot_count() == 6


def test_ui_slot_count_rejects_invalid_values(monkeypatch):
    monkeypatch.setenv("WQ_UI_SLOT_COUNT", "not-a-number")
    assert get_ui_slot_count(default=7) == 7

    monkeypatch.setenv("WQ_UI_SLOT_COUNT", "0")
    assert get_ui_slot_count(default=7) == 7


def test_slot_manager_accepts_configured_ui_slot_count(monkeypatch):
    monkeypatch.setenv("WQ_UI_SLOT_COUNT", "5")

    manager = SlotManager(max_slots=get_ui_slot_count())

    assert manager.max_slots == 5
    assert len(manager.get_all_slots_status()) == 5
