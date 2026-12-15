"""Task-finished / needs-you notifications: a spoken line plus a Windows toast."""

from __future__ import annotations

import os
import sys
import types

import pytest
from PySide6.QtWidgets import QApplication

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main
import overlay as ov


def _app(toasts: bool = True):  # noqa: ANN202
    said: list[str] = []
    shown: list[tuple[str, str, str]] = []
    app = types.SimpleNamespace(
        cfg=types.SimpleNamespace(NOTIFY_TOASTS=toasts),
        speaker=types.SimpleNamespace(say=lambda text, sound=None: said.append((text, sound))),
        ui=types.SimpleNamespace(notify=lambda title, body, kind: shown.append((title, body, kind))))
    return app, said, shown


@pytest.mark.parametrize(("status", "title", "sound"), [
    ("done", "Done", "done"), ("needs_user", "Skyfall needs your answer", "attention"),
    ("limit", "Skyfall needs your answer", "attention"), ("impossible", "Skyfall couldn't do that", "error"),
    ("error", "Something went wrong", "error")])
def test_finished_tasks_are_announced(status: str, title: str, sound: str) -> None:
    app, said, shown = _app()
    main.SkyfallApp._announce_outcome(app, status, "Which folder should I use?", "save the report")
    assert said == [("Which folder should I use?", sound)]
    assert shown == [(title, "Which folder should I use?", main.OUTCOME_KIND[status])]


def test_bare_done_shows_the_command_in_the_toast() -> None:
    app, said, shown = _app()
    main.SkyfallApp._announce_outcome(app, "done", "Done.", "open notepad")
    assert said == [("Done.", "done")]
    assert shown == [("Done", "“open notepad”", "done")]


def test_stopped_tasks_and_disabled_toasts() -> None:
    app, said, shown = _app()
    main.SkyfallApp._announce_outcome(app, "stopped", "Stopped.", "x")
    assert said == [] and shown == []
    app, said, shown = _app(toasts=False)
    main.SkyfallApp._announce_outcome(app, "done", "Done.", "x")
    assert said == [("Done.", "done")] and shown == []


def test_confirmation_is_spoken_and_toasted() -> None:
    app, said, shown = _app()
    main.SkyfallApp._announce_confirm(app, "Permanently delete?", "Shift+Delete skips the Recycle Bin.")
    assert said == [("Permanently delete? Press Enter to allow, or Escape to deny.", "attention")]
    assert shown[0][0] == "Skyfall needs your OK" and shown[0][2] == "confirm"


def test_tray_notification_is_shown_on_the_ui_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    qapp = QApplication.instance() or QApplication([])
    ctl = ov.OverlayController(accent="#FF8A4C", position="bottom_center", autohide_s=4,
                               on_command=lambda _t: None, on_stop=lambda: None, on_quit=lambda: None,
                               on_open_logs=lambda: None)
    calls: list[tuple] = []
    monkeypatch.setattr(ctl.tray, "showMessage", lambda *a: calls.append(a))
    ctl.notify("Done", "x" * 400, "done")
    qapp.processEvents()
    assert calls and calls[0][0] == "Done" and len(calls[0][1]) <= 240 and calls[0][1].endswith("...")
