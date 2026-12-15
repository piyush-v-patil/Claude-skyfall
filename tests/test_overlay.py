"""Overlay result toasts: full text, hover keeps them up, click copies, reading-time autohide."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QGuiApplication, QMouseEvent
from PySide6.QtWidgets import QApplication

import glass
import overlay as ov

LONG = " ".join(["Pune is 24 degrees and sunny with a light breeze from the west."] * 4)


@pytest.fixture(scope="module")
def win() -> ov.OverlayWindow:
    _app = QApplication.instance() or QApplication([])
    return ov.OverlayWindow("#FF8A4C", "bottom_center", 4.0, idle_handle=False)


def test_short_result_is_a_one_line_capsule(win: ov.OverlayWindow) -> None:
    win.set_state("done", {"message": "Saved."})
    w, h = win._desired_size()
    assert h == ov.PILL_H
    assert w < ov.TOAST_MAX_W


def test_long_result_wraps_instead_of_eliding(win: ov.OverlayWindow) -> None:
    win.set_state("done", {"message": LONG})
    w, h = win._desired_size()
    assert w == ov.TOAST_MAX_W
    assert h > ov.PILL_H * 2            # several lines, all of it shown
    assert win.headline == LONG


def test_hover_keeps_result_on_screen(win: ov.OverlayWindow) -> None:
    win.set_state("done", {"message": LONG})
    assert win._hide_timer.isActive()
    win._set_toast_hover(True)
    assert not win._hide_timer.isActive()
    win._set_toast_hover(False)
    assert win._hide_timer.isActive()
    assert win._hide_timer.interval() == 1500


def test_reading_time_scales_with_length(win: ov.OverlayWindow) -> None:
    win.set_state("done", {"message": "Saved."})
    short = win._reading_ms()
    win.set_state("done", {"message": LONG})
    assert win._reading_ms() > short * 2


def test_click_copies_and_last_result_is_kept(win: ov.OverlayWindow) -> None:
    win.set_state("done", {"message": LONG})
    pos = win._pill_rect().center()
    ev = QMouseEvent(QMouseEvent.Type.MouseButtonPress, QPointF(pos), QPointF(pos), Qt.MouseButton.LeftButton,
                     Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    win.mousePressEvent(ev)
    assert QGuiApplication.clipboard().text() == LONG
    win.set_state("idle", {})
    win.show_last_result()
    assert (win.state, win.headline) == ("done", LONG)


@pytest.fixture
def window() -> ov.OverlayWindow:
    _app = QApplication.instance() or QApplication([])
    w = ov.OverlayWindow("#FF8A4C", "bottom_center", 4.0, idle_handle=True)
    yield w
    w.close()


def test_idle_handle_stops_repainting(window: ov.OverlayWindow) -> None:
    window.set_state("done", {"message": "ok"})
    assert window._ticker.isActive()
    window.set_state("idle", {})
    window._fade.stop()
    window._tick()
    assert not window._ticker.isActive()


def test_game_mode_hides_and_restores_the_handle(window: ov.OverlayWindow) -> None:
    window.set_state("idle", {})
    window.set_suppressed(True)
    assert not window.isVisible()
    window.set_state("listening", {})        # talking during a game still shows the capsule
    assert window.isVisible()
    window.set_state("idle", {})
    assert not window.isVisible()
    window.set_suppressed(False)
    assert window.isVisible()


def test_glass_region_is_the_capsule_and_falls_back_when_windows_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _app = QApplication.instance() or QApplication([])
    calls: list[bool] = []
    monkeypatch.setattr(glass, "set_blur", lambda _hwnd, on, tint=None: calls.append(on) or True)
    w = ov.OverlayWindow("#FF8A4C", "bottom_center", 4.0, idle_handle=False, glass_effect=True)
    w.show()
    w.set_state("done", {"message": "Done."})
    _app.processEvents()
    assert calls and calls[-1] is True
    r = w._pill_rect().toAlignedRect()
    region = w.mask().boundingRect()
    assert abs(region.width() - r.width()) <= 2 and abs(region.height() - r.height()) <= 2   # no shadow margin
    w.set_state("idle", {})
    assert calls[-1] is False                                  # no blur behind the resting state
    w.close()

    monkeypatch.setattr(glass, "set_blur", lambda _hwnd, on, tint=None: False)
    w2 = ov.OverlayWindow("#FF8A4C", "bottom_center", 4.0, idle_handle=False, glass_effect=True)
    w2.show()
    w2.set_state("done", {"message": "Done."})
    assert w2.glass is False                                   # solid look instead
    w2.close()
