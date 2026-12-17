"""Marks review fixes: slow lookups keep marks in place, lighter window tracking, notes beside list rows,
Esc twice to clear, the send review in game mode, and closing at shutdown."""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRectF, QSizeF
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_marks import AREA, _controller, _layer, _pump
from test_marks_agent import FakeComElement

import agent as agent_mod
import marks as mk
import os_control as osc
from config import SkyfallConfig
from marks_api import RECT_UNKNOWN, Anchor
from perception import Observation, UiaWalker, UIElement


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


# ------------------------------------------------------ 1. slow or busy lookups
def test_a_busy_or_slow_lookup_keeps_the_mark_where_it_was() -> None:
    walker = UiaWalker(SkyfallConfig(USE_GPU=False))
    try:
        walker._walk_map = {"e1": FakeComElement((10, 20, 110, 50))}
        key = walker.pin_element("e1")
        walker._busy.set()                                       # Skyfall is reading the screen
        assert walker.element_rect(key, timeout_s=2) == RECT_UNKNOWN
        walker._busy.clear()
        gate = threading.Event()
        slow = walker._exec.submit(gate.wait)                    # the UIA thread is stuck in an app
        assert walker.element_rect(key, timeout_s=0.05) == RECT_UNKNOWN
        assert walker.element_rect(key, timeout_s=0.05) == RECT_UNKNOWN   # and nothing more is queued
        assert walker._exec._work_queue.qsize() <= 1
        gate.set()
        slow.result(timeout=2)
        time.sleep(0.05)
        assert walker.element_rect(key, timeout_s=2) == (10, 20, 110, 50)
    finally:
        walker.shutdown()


def test_unknown_keeps_a_pinned_mark_and_none_hides_it(qapp: QApplication) -> None:
    rect: list[Any] = [RECT_UNKNOWN]
    layer = _layer(rect_source=lambda _a: rect[0])
    layer.pin(Anchor(rect=(700, 400, 820, 430), element_id="e1#1"), "Here", None)
    pin = layer.pinned[0]
    layer._refresh_rects()
    assert pin.note.isVisible() and pin.rect == (700, 400, 820, 430)
    rect[0] = None
    layer._refresh_rects()
    pin.extra["none_since"] -= mk.LOST_GRACE_S + 0.1              # gone for longer than a blip
    layer._refresh_rects()
    assert not pin.note.isVisible()
    layer.close()


def test_no_lookups_while_a_task_runs(qapp: QApplication) -> None:
    calls: list[Anchor] = []
    layer = _layer(rect_source=lambda a: calls.append(a) or (700, 400, 820, 430))
    layer.pin(Anchor(rect=(700, 400, 820, 430), element_id="e1#1"), "Here", None)
    layer.set_busy(True)
    layer._tick()
    assert calls == []
    layer.set_busy(False)                                         # the task ended: look once at once
    assert len(calls) == 1
    layer.close()


def test_the_controller_marks_tasks_as_busy(qapp: QApplication) -> None:
    ctl = _controller()
    ctl.state("thinking", {})
    _pump(qapp)
    assert ctl.marks.busy
    ctl.state("done", {"message": "ok"})
    _pump(qapp)
    assert not ctl.marks.busy
    ctl.close()


# ------------------------------------------------------ 2. only whole-window events
def test_window_hook_skips_caret_and_child_object_events() -> None:
    hooked = {e for lo, hi in osc._WINEVENT_RANGES for e in range(lo, hi + 1)}
    assert osc.EVENT_OBJECT_LOCATIONCHANGE not in hooked
    assert osc.EVENT_OBJECT_HIDE not in hooked
    assert {osc.EVENT_SYSTEM_FOREGROUND, osc.EVENT_SYSTEM_MOVESIZESTART, osc.EVENT_SYSTEM_MOVESIZEEND,
            osc.EVENT_SYSTEM_MINIMIZESTART, osc.EVENT_SYSTEM_MINIMIZEEND, osc.EVENT_OBJECT_DESTROY,
            osc.EVENT_OBJECT_CLOAKED, osc.EVENT_OBJECT_UNCLOAKED} <= hooked


# ------------------------------------------------------ 3. tracking cadence
def test_tracking_slows_down_after_a_few_seconds(qapp: QApplication) -> None:
    layer = _layer(rect_source=lambda _a: (700, 400, 820, 430))
    layer.pin(Anchor(rect=(700, 400, 820, 430), element_id="e1#1"), "Here", None)
    assert layer._track.isActive() and layer._track.interval() == mk.TRACK_FAST_MS
    layer._boost_until = time.monotonic() - 1
    layer._tick()
    assert layer._track.interval() == mk.TRACK_SLOW_MS
    layer._on_win_event(osc.EVENT_SYSTEM_MINIMIZEEND, 42)        # a window event: fast again for a while
    layer.pin(Anchor(rect=(100, 100, 200, 130)), "Two", None)
    assert layer._track.interval() == mk.TRACK_FAST_MS
    layer.close()


def test_hidden_pins_are_not_queried_and_game_mode_stops_tracking(qapp: QApplication) -> None:
    calls: list[str] = []
    layer = _layer(rect_source=lambda a: calls.append(a.element_id) or (700, 400, 820, 430))
    layer.pin(Anchor(rect=(700, 400, 820, 430), element_id="e1#1", hwnd=5), "Here", None)
    layer.pinned[0].hidden = True
    layer._refresh_rects()
    assert calls == []
    layer.pinned[0].hidden = False
    layer.set_suppressed(True)
    assert not layer._track.isActive()
    layer._tick()
    assert calls == []
    layer.set_suppressed(False)
    assert layer._track.isActive()
    layer.close()


def test_guide_marks_nobody_closed_go_after_ten_minutes(qapp: QApplication) -> None:
    layer = _layer()
    layer.pin(Anchor(rect=(700, 400, 820, 430)), "Old", None)
    layer.pin(Anchor(rect=(100, 100, 200, 130)), "New", None)
    layer.pinned[0].extra["t"] = time.monotonic() - mk.PIN_MAX_AGE_S - 1
    layer._tick()
    assert [p.text for p in layer.pinned] == ["New"]
    layer.close()


# ------------------------------------------------------ 4. notes beside list rows
ROWS = [QRectF(90, 120 + 54 * i, 520, 40) for i in range(3)]       # three flight rows


def test_a_note_on_a_mid_list_row_goes_beside_it() -> None:
    target = ROWS[1]
    box, side = mk.place_box(target, QSizeF(150, 34), AREA, nearby=[ROWS[0], ROWS[2]])
    assert side == "right" and box.left() >= target.right()
    assert not box.intersects(ROWS[0]) and not box.intersects(ROWS[2])


def test_a_row_at_the_right_edge_gets_its_note_on_the_left() -> None:
    target = QRectF(1080, 300, 510, 36)
    box, side = mk.place_box(target, QSizeF(150, 34), AREA)
    assert side == "left" and box.right() <= target.left()


def test_a_full_width_row_gets_its_note_below_aligned_to_its_right_end() -> None:
    target = QRectF(10, 300, 1580, 40)
    box, side = mk.place_box(target, QSizeF(150, 34), AREA)
    assert side in ("bottom", "top") and abs(box.right() - target.right()) < 1


def test_covering_a_neighbour_counts_against_a_side() -> None:
    target = QRectF(1200, 300, 390, 36)                           # no room on the right
    neighbour = QRectF(1000, 300, 180, 36)                         # a control just left of the row
    box, side = mk.place_box(target, QSizeF(150, 34), AREA, nearby=[neighbour])
    assert side == "bottom" and not box.intersects(neighbour)


def test_buttons_are_not_rows() -> None:
    assert not mk.is_wide(QRectF(0, 0, 80, 40)) and mk.is_wide(QRectF(0, 0, 520, 40))
    assert not mk.is_wide(QRectF(0, 0, 900, 200))                  # a tall panel is not a row


def test_the_agent_sends_nearby_controls_with_an_anchor() -> None:
    mon = osc.Monitor(0, r"\\.\DISPLAY1", osc.Rect(0, 0, 1600, 900), osc.Rect(0, 0, 1600, 860), True)
    rows = [UIElement(f"e{i}", "ListItem", f"Flight {i}", osc.Rect(90, 120 + 54 * i, 610, 160 + 54 * i))
            for i in range(3)]
    pane = UIElement("e9", "Pane", "Results", osc.Rect(0, 0, 1600, 900))
    far = UIElement("e8", "Button", "Help", osc.Rect(1400, 800, 1500, 840))
    obs = Observation(seq=1, captured_ms=0.0, monitor=mon, frame=np.zeros((4, 4, 3), np.uint8), image=b"",
                      img_w=1600, img_h=900, fg_hwnd=0, window_title="Flights", process="msedge.exe",
                      elements=[*rows, pane, far])
    near = agent_mod.nearby_rects(obs, rows[1])
    assert (90, 120, 610, 160) in near and (90, 228, 610, 268) in near
    assert (0, 0, 1600, 900) not in near and (1400, 800, 1500, 840) not in near


# ------------------------------------------------------ 6. the send review in game mode
def test_the_send_review_shows_even_in_game_mode(qapp: QApplication) -> None:
    layer = _layer()
    layer.set_suppressed(True)
    layer.show_review(Anchor(rect=(700, 400, 820, 430)), "Sending in 3 s", 3.0)
    assert layer.review.isVisible() and layer.review_hl.isVisible()
    layer.set_suppressed(True)                                    # suppressing again keeps it up
    assert layer.review.isVisible()
    layer.hide_review()
    layer.close()


# ------------------------------------------------------ 7. shutdown
def test_closing_the_controller_stops_the_marks(qapp: QApplication) -> None:
    ctl = _controller()
    ctl.marks.pin(Anchor(rect=(700, 400, 820, 430), element_id="e1#1"), "Here", None)
    assert ctl.marks._track.isActive()
    ctl.close()
    assert not ctl.marks._track.isActive() and not ctl.marks._follow.isActive()


def test_pointer_side_swap_only_between_right_and_left_for_rows() -> None:
    target = ROWS[1]
    order = mk.side_order(target, QPointF(target.right() - 5, target.center().y()))
    assert order == ["left", "right", "bottom", "top"]
