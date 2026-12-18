"""Settings rows for the control server and the local model (Advanced page)."""

from __future__ import annotations

import os
import sys
import types
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QPushButton

import config
import control_server
import settings_window as sw
from config import SkyfallConfig


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[dict[str, Any]]:
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(sw.us, "credential_status", lambda: None)
    monkeypatch.setattr(sw.us, "start_with_windows", lambda: False)
    monkeypatch.setattr(sw.SettingsWindow, "_microphones", staticmethod(list))
    out: list[dict[str, Any]] = []
    monkeypatch.setattr(sw.us, "save_settings", out.append)
    monkeypatch.setattr(control_server, "TOKENS", control_server.TokenStore(tmp_path / "control_token"))
    monkeypatch.setattr(config, "OVERRIDES", {})
    return out


class FakeTalk:
    talk_button = "ctrl+shift+space"

    def __init__(self) -> None:
        self.applied: list[tuple[str, Any]] = []
        self.control = None
        self.local_planner = None

    def apply_setting(self, field: str, value: Any) -> None:
        self.applied.append((field, value))


def _window(talk: Any = None) -> sw.SettingsWindow:
    return sw.SettingsWindow(SkyfallConfig(USE_GPU=False), lambda: None, lambda: None, talk_button=talk)


def _toggle(win: sw.SettingsWindow, name: str) -> sw.ToggleSwitch:
    for label in win.findChildren(QLabel):
        if label.text() == name:
            return label.parentWidget().findChildren(sw.ToggleSwitch)[0]
    raise AssertionError(name)


def _button(win: sw.SettingsWindow, text: str) -> QPushButton:
    for b in win.findChildren(QPushButton):
        if b.text() == text:
            return b
    raise AssertionError(text)


def _texts(win: sw.SettingsWindow) -> list[str]:
    return [label.text() for label in win.findChildren(QLabel)]


def test_advanced_page_has_the_extra_rows_and_off_by_default(env: list[dict[str, Any]]) -> None:
    win = _window(FakeTalk())
    texts = _texts(win)
    assert any(t.startswith("Off. Nothing is listening") for t in texts)
    assert any("Press Check" in t for t in texts)
    for b in ("Copy token", "Copy Claude Code command", "New token", "Check"):
        _button(win, b)
    assert not config.flag(win.cfg, "CONTROL_SERVER") and config.flag(win.cfg, "CONTROL_SERVER_DRY_RUN")
    assert config.flag(win.cfg, "LOCAL_MODEL") == "off"


def test_the_dry_run_switch_is_live_and_reaches_the_app(env: list[dict[str, Any]]) -> None:
    talk = FakeTalk()
    win = _window(talk)
    dry = _toggle(win, "Control server: dry run only")
    assert dry.isChecked()
    dry.setChecked(False)
    assert config.flag(win.cfg, "CONTROL_SERVER_DRY_RUN") is False
    assert talk.applied[-1] == ("CONTROL_SERVER_DRY_RUN", False)
    assert env[-1] == {"CONTROL_SERVER_DRY_RUN": False} and not win._pending      # no restart needed


def test_the_token_is_masked_and_a_new_one_works_at_once(env: list[dict[str, Any]]) -> None:
    win = _window(FakeTalk())
    _toggle(win, "Let other tools control Skyfall").setChecked(True)
    old = control_server.TOKENS.get()
    assert all(old not in t for t in _texts(win))                                  # never shown in full
    assert any(control_server.mask_token(old) in t for t in _texts(win))
    _button(win, "Copy token").click()
    assert QGuiApplication.clipboard().text() == old
    _button(win, "Copy Claude Code command").click()
    assert old in QGuiApplication.clipboard().text()
    _button(win, "New token").click()
    new = control_server.TOKENS.get()
    assert new != old and control_server.TOKENS.get() == new and len(new) >= 32
    assert all(new not in t for t in _texts(win))


def test_the_model_name_is_saved_live_and_checked(env: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    import local_model  # noqa: PLC0415

    asked: list[tuple[str, str]] = []
    def fake_probe(url: str, model: str, **_k: Any) -> Any:
        asked.append((url, model))
        return types.SimpleNamespace(state="no_model", text=f"Missing. Run: ollama pull {model}")

    monkeypatch.setattr(local_model, "probe", fake_probe)
    win = _window(FakeTalk())
    field = next(e for e in win.findChildren(QLineEdit) if e.placeholderText().startswith("model"))
    field.setText("llama3.2:3b")
    field.editingFinished.emit()
    assert env[-1] == {"LOCAL_MODEL_NAME": "llama3.2:3b"}
    assert config.flag(win.cfg, "LOCAL_MODEL_NAME") == "llama3.2:3b"
    import time  # noqa: PLC0415

    end = time.monotonic() + 3
    while not asked and time.monotonic() < end:
        time.sleep(0.01)
    assert asked and asked[0][1] == "llama3.2:3b" and asked[0][0].startswith("http://127.0.0.1")
