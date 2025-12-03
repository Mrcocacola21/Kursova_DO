# tests/test_app_line_search_and_stop_reason.py

from ui.dialogs import _humanize_stop_reason
from app import _normalize_line_search_key


def test_normalize_line_search_key_basic() -> None:
    # None / порожнє -> None
    assert _normalize_line_search_key(None) is None
    assert _normalize_line_search_key("") is None

    # default -> None (метод обирає сам)
    assert _normalize_line_search_key("default") is None
    assert _normalize_line_search_key("DEFAULT") is None

    # Прямі відображення
    assert _normalize_line_search_key("dichotomy") == "dichotomy"
    assert _normalize_line_search_key("interval_halving") == "interval_halving"
    assert _normalize_line_search_key("golden_section") == "golden_section"

    # Кубічна інтерполяція з чотирма точками
    assert _normalize_line_search_key("cubic4") == "cubic_4point"
    assert _normalize_line_search_key("cubic_4point") == "cubic_4point"

    # Невідомий ключ — поводимося як default
    assert _normalize_line_search_key("strange_method") is None


def test_humanize_stop_reason_known_codes() -> None:
    assert "Крок став досить малим" in _humanize_stop_reason("step_norm")
    assert "Зміна значення функції" in _humanize_stop_reason("f_change")
    assert "Невідомо" in _humanize_stop_reason(None)


def test_humanize_stop_reason_unknown_code() -> None:
    text = _humanize_stop_reason("something_weird")
    # Має хоча б містити код у дужках
    assert "something_weird" in text
