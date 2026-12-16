"""Settings rows and tray items for the real-time features (hands-free, streaming, mouse, text surfaces)."""

from __future__ import annotations

import os
import sys
import types
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QLineEdit, QSpinBox

import main
import overlay as ov
import settings_window as sw
from config import SkyfallConfig


@pytest.fixture
def saved(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(sw.us, "credential_status", lambda: None)
    monkeypatch.setattr(sw.us, "start_with_windows", lambda: False)
    monkeypatch.setattr(sw.SettingsWindow, "_microphones", staticmethod(list))
    out: list[dict[str, Any]] = []
    monkeypatch.setattr(sw.us, "save_settings", out.append)
    return out


class FakeApp:
    talk_button = "ctrl+shift+space"

    def __init__(self) -> None:
        self.hands_free: list[bool] = []

    def set_hands_free(self, on: bool) -> None:
        self.hands_free.append(on)


def _row_control(win: sw.SettingsWindow, name: str, kind: type) -> Any:
    for label in win.findChildren(QLabel):
        if label.text() == name:
            row = label.parentWidget()
            controls = row.findChildren(kind)
            assert controls, name
            return controls[0]
    raise AssertionError(f"no row {name!r}")


def test_new_rows_save_their_settings(saved: list[dict[str, Any]]) -> None:
    app = FakeApp()
    win = sw.SettingsWindow(SkyfallConfig(USE_GPU=False), lambda: None, lambda: None, talk_button=app)
    win.hands_free_switch.setChecked(True)
    assert app.hands_free == [True]                       # applied at once through the app, no restart bar
    assert not win._pending
    for name, field in (("Act while Claude is still writing", "STREAM_ACTIONS"),
                        ("Pause when you move the mouse", "MOUSE_TAKEOVER")):
        sw_toggle = _row_control(win, name, sw.ToggleSwitch)
        sw_toggle.setChecked(not sw_toggle.isChecked())
        assert saved[-1] == {field: False}
    combo = _row_control(win, "Where text appears", QComboBox)
    combo.setCurrentIndex(1)
    assert saved[-1] == {"TEXT_SURFACES": "capsule"} and win._pending
    wake = _row_control(win, "Wake word", QLineEdit)
    wake.setText("Jarvis")
    wake.editingFinished.emit()
    assert saved[-1] == {"HANDS_FREE_WAKE_WORD": "Jarvis"}
    wake.setText("  123 ")
    wake.editingFinished.emit()
    assert saved[-1] == {"HANDS_FREE_WAKE_WORD": "Jarvis"} and wake.text() == "Skyfall"   # needs letters
    spin = _row_control(win, "Follow-up time", QSpinBox)
    spin.setValue(45)
    assert saved[-1] == {"HANDS_FREE_FOLLOWUP_S": 45}
    style = _row_control(win, "Style", QComboBox)
    assert "orb" in [style.itemData(i) for i in range(style.count())]


def test_hands_free_without_the_app_needs_a_restart(saved: list[dict[str, Any]]) -> None:
    win = sw.SettingsWindow(SkyfallConfig(USE_GPU=False), lambda: None, lambda: None)
    win.hands_free_switch.setChecked(True)
    assert saved[-1] == {"HANDS_FREE": True} and win._pending


def test_tray_voice_items_follow_the_app_state() -> None:
    QApplication.instance() or QApplication([])
    ctl = ov.OverlayController("#FF8A4C", "bottom_center", 4.0, on_command=lambda _t: None,
                               on_stop=lambda: None, on_quit=lambda: None, on_open_logs=lambda: None,
                               idle_handle=False)
    state = {"hands_free": False, "session": False, "muted": False}
    calls: list[Any] = []

    def toggle() -> bool:
        state["session"] = not state["session"]
        calls.append(("conversation", state["session"]))
        return state["session"]

    ctl.add_voice_controls(lambda: (state["hands_free"], state["session"], state["muted"]),
                           on_hands_free=lambda on: calls.append(("hands_free", on)),
                           on_conversation=toggle, on_mute=lambda on: calls.append(("mute", on)))
    names = [a.text() for a in ctl._menu.actions()]
    assert names.index("Hands-free") < names.index("Settings...") if "Settings..." in names else True
    assert not ctl.act_mute.isEnabled()                    # nothing to mute while not listening
    ctl.act_hands_free.trigger()
    assert calls[-1] == ("hands_free", True)
    ctl.act_conversation.trigger()
    ctl.refresh_voice_controls()
    assert ctl.act_conversation.text() == "End conversation" and ctl.act_mute.isEnabled()
    state["muted"] = True
    ctl.refresh_voice_controls()
    assert ctl.act_mute.isChecked()


def test_app_reports_voice_state_for_the_menu() -> None:
    addressee = types.SimpleNamespace(session_open=True, muted=False)
    app = types.SimpleNamespace(voice=types.SimpleNamespace(hands_free=True, addressee=addressee))
    assert main.SkyfallApp._voice_menu_state(app) == (True, True, False)
    assert main.SkyfallApp._voice_menu_state(types.SimpleNamespace(voice=None)) == (False, False, False)
