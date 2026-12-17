"""Marks stay calm: a burst of clicks is one outline, controls that are off screen get nothing, a control
that is briefly missing doesn't make its mark flicker, and nothing lingers when it isn't needed."""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any

import pytest
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_marks_agent import ELEMENTS, MarksUI, _executor, _obs
from test_marks_fuzz import Scr, World, _controller, make_layer, pump

import agent as agent_mod
import marks as mk
from marks_api import RECT_UNKNOWN, Anchor


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def monotonic(self) -> float:
        return self.t


def _run_streamed(ex: agent_mod.ActionExecutor, *steps: dict[str, Any]) -> None:
    """Steps one at a time, as the streaming path runs them while Claude is still writing."""
    run = ex.start_batch(_obs())
    for raw in steps:
        run.step(agent_mod.ActionStep.model_validate(raw))
    run.close()


def _clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(agent_mod, "time", clock)
    return clock


# ------------------------------------------------------------- the agent's rules
def test_a_burst_of_clicks_gets_one_outline(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    ex = _executor(monkeypatch, ui)
    monkeypatch.setattr(agent_mod, "MARK_GAP_S", 0.3)             # the real rule
    clock = _clock(monkeypatch)
    steps = [{"type": "click", "element_id": e} for e in ("e1", "e2", "e5", "e1", "e2", "e5", "e1", "e2")]
    for raw in steps:                                              # 8 clicks, 35 ms apart
        clock.t += 0.035
        _run_streamed(ex, raw)
    assert ui.kinds().count("highlight") == 1
    assert ui.kinds().count("ring") == 0                           # elements get an outline, never a ring


def test_clicks_a_second_apart_each_get_an_outline_but_the_same_one_again_does_not(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    ex = _executor(monkeypatch, ui)
    monkeypatch.setattr(agent_mod, "MARK_GAP_S", 0.3)
    clock = _clock(monkeypatch)
    for element in ("e1", "e2", "e2", "e5"):
        clock.t += 0.8
        _run_streamed(ex, {"type": "click", "element_id": element})
    assert ui.kinds().count("highlight") == 3                      # e2 again within 1.5 s: skipped
    clock.t += 2.0
    _run_streamed(ex, {"type": "click", "element_id": "e5"})
    assert ui.kinds().count("highlight") == 4


def test_no_marks_for_keys_typing_scrolling_or_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    ex = _executor(monkeypatch, ui)
    _run_streamed(ex, {"type": "hotkey", "keys": ["ctrl", "l"]}, {"type": "type", "text": "hello"},
                  {"type": "scroll", "direction": "down"}, {"type": "wait", "ms": 100})
    assert ui.kinds() == []


def test_a_note_is_not_repeated_within_a_task_but_returns_for_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    ex = _executor(monkeypatch, ui)
    clock = _clock(monkeypatch)
    step = {"type": "click", "element_id": "e2", "note": "Pick the second"}
    _run_streamed(ex, step)
    clock.t += 3
    _run_streamed(ex, step)
    assert ui.kinds().count("note") == 1
    ex.new_task()
    clock.t += 3
    _run_streamed(ex, step)
    assert ui.kinds().count("note") == 2


def test_the_page_sized_element_is_never_outlined(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    ex = _executor(monkeypatch, ui)
    _run_streamed(ex, {"type": "click", "element_id": "e4"})        # the whole page
    assert "highlight" not in ui.kinds()
    assert any(e.id == "e4" for e in ELEMENTS)


# --------------------------------------------------------------- the layer
def test_a_control_off_every_screen_gets_no_mark(qapp: QApplication) -> None:
    layer = make_layer(World(__import__("random").Random(1), [Scr()]))
    gone = Anchor(rect=(-32000, -32000, -31900, -31960), element_id="e1#1", hwnd=101, pid=1010)
    try:
        assert layer.highlight(gone) is False
        assert layer.note(gone, "Here it is") is False
        pump(qapp, 0.05)
        assert not layer.hl.isVisible() and not layer.note_win.isVisible()
        layer.pin(gone, "Open", 1)
        pump(qapp, 0.05)
        pin = layer.pinned[0]
        assert not pin.highlight.isVisible() and not pin.note.isVisible()
        # it scrolls into view: now it shows
        layer.rect_source = lambda _a: (300, 300, 400, 340)
        layer._tick()
        pump(qapp, 0.3)
        assert pin.highlight.isVisible() and pin.note.isVisible()
    finally:
        layer.close()


def test_a_control_missing_for_a_blink_keeps_its_mark(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    layer = make_layer(World(__import__("random").Random(1), [Scr()]))
    answers: list[Any] = [(300, 300, 400, 340)]
    layer.rect_source = lambda _a: answers[0]
    a = Anchor(rect=(300, 300, 400, 340), element_id="e1#1")
    try:
        layer.pin(a, "Open", 1)
        pump(qapp, 0.3)
        pin = layer.pinned[0]
        assert pin.highlight.isVisible()
        answers[0] = None                                   # one lookup misses...
        layer._tick()
        pump(qapp, 0.1)
        assert pin.highlight.isVisible()                    # ...no flicker
        answers[0] = RECT_UNKNOWN
        layer._tick()
        assert pin.highlight.isVisible()
        answers[0] = None                                   # missing for good
        layer._tick()
        pin.extra["none_since"] -= mk.LOST_GRACE_S + 0.1
        layer._tick()
        pump(qapp, 0.1)
        assert not pin.highlight.isVisible() and not pin.note.isVisible()
        answers[0] = (300, 320, 400, 360)                   # and it comes back
        layer._tick()
        pump(qapp, 0.3)
        assert pin.highlight.isVisible() and pin.note.isVisible()
    finally:
        layer.close()


def test_a_lost_mark_does_not_flash_back_when_game_mode_ends(qapp: QApplication) -> None:
    layer = make_layer(World(__import__("random").Random(1), [Scr()]))
    layer.rect_source = lambda _a: None
    try:
        layer.pin(Anchor(rect=(300, 300, 400, 340), element_id="e1#1"), "Open", 1)
        pin = layer.pinned[0]
        layer._tick()
        pin.extra["none_since"] -= mk.LOST_GRACE_S + 0.1
        layer._tick()
        pump(qapp, 0.1)
        assert pin.extra.get("lost")
        layer.set_suppressed(True)
        layer.set_suppressed(False)
        pump(qapp, 0.2)
        assert not pin.highlight.isVisible() and not pin.note.isVisible()
    finally:
        layer.close()


def test_no_lookup_thread_is_left_when_nothing_is_pinned(qapp: QApplication) -> None:
    layer = mk.MarksLayer("#FF8A4C", screens=lambda: [Scr()], pointer=lambda: None,
                          rect_source=lambda _a: (300, 300, 400, 340),
                          window_frame=lambda _h: None, window_visible=lambda _h: True)
    try:
        layer.pin(Anchor(rect=(300, 300, 400, 340), element_id="e1#1", hwnd=5, pid=50), "Open", 1)
        layer._tick()
        pump(qapp, 0.2)
        assert any(t.name.startswith("marks-rects") for t in threading.enumerate())
        layer.clear()
        pump(qapp, 0.2)
        assert layer._pool is None
        deadline = time.monotonic() + 2
        while any(t.name.startswith("marks-rects") for t in threading.enumerate()) and time.monotonic() < deadline:
            pump(qapp, 0.05)
        assert not any(t.name.startswith("marks-rects") for t in threading.enumerate())
    finally:
        layer.close()


def test_on_screen_helper() -> None:
    screens = [Scr(), Scr(1600, 1920, 1080)]
    assert mk.on_screen(QRectF(10, 10, 50, 50), screens)
    assert mk.on_screen(QRectF(1590, 10, 50, 50), screens)           # straddling two screens
    assert not mk.on_screen(QRectF(-32000, -32000, 100, 40), screens)
    assert not mk.on_screen(QRectF(0, 5000, 100, 40), screens)
    assert not mk.on_screen(QRectF(float("nan"), 0, 10, 10), screens)


# ------------------------------------------------------------- the controller
def test_clicks_close_together_share_one_ring(qapp: QApplication) -> None:
    ctl = _controller()
    try:
        ctl.clicked(300, 300)
        pump(qapp, 0.02)
        first = ctl.click_ring.pos()
        ctl.clicked(900, 500)                                        # 20 ms later: same ring, not a jump
        pump(qapp, 0.02)
        assert ctl.click_ring.pos() == first
        pump(qapp, 0.4)
        ctl.clicked(900, 500)
        pump(qapp, 0.05)
        assert ctl.click_ring.pos() != first
    finally:
        ctl.close()
