"""On-screen marks: placement, what each setting shows, pinned marks that follow their window, the review
countdown and the controller's thread-safe surface."""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest
from PySide6.QtCore import QPointF, QRect, QRectF, QSizeF
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import marks as mk
import os_control as osc
import overlay as ov
from marks_api import Anchor

AREA = QRectF(0, 0, 1600, 900)


class Scr:
    def __init__(self, x: int = 0, w: int = 1600, h: int = 900, dpr: float = 1.0) -> None:
        self.x, self.w, self.h, self.dpr = x, w, h, dpr

    def geometry(self) -> QRect:
        return QRect(self.x, 0, self.w, self.h)

    def availableGeometry(self) -> QRect:  # noqa: N802 - Qt name
        return QRect(self.x, 0, self.w, self.h - 40)

    def devicePixelRatio(self) -> float:  # noqa: N802 - Qt name
        return self.dpr


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _pump(qapp: QApplication, n: int = 4) -> None:
    for _ in range(n):
        qapp.processEvents()


def _layer(**kw: object) -> mk.MarksLayer:
    kw.setdefault("screens", lambda: [Scr()])
    kw.setdefault("pointer", lambda: None)
    kw.setdefault("async_refresh", False)
    kw.setdefault("window_frame", lambda _h: None)
    kw.setdefault("window_visible", lambda _h: True)
    layer = mk.MarksLayer("#FF8A4C", **kw)   # type: ignore[arg-type]
    layer.motion = False
    return layer


# ------------------------------------------------------------------ placement
def test_note_goes_beside_the_target_away_from_the_pointer() -> None:
    target = QRectF(700, 400, 80, 40)                                  # a button, not a row
    box, side = mk.place_box(target, QSizeF(160, 34), AREA, pointer=QPointF(740, 600))   # pointer below
    assert side == "top" and box.bottom() <= target.top() and AREA.contains(box)
    box, side = mk.place_box(target, QSizeF(160, 34), AREA, pointer=QPointF(740, 200))   # pointer above
    assert side == "bottom" and box.top() >= target.bottom()


@pytest.mark.parametrize("target", [QRectF(1500, 850, 90, 30), QRectF(0, 0, 90, 30), QRectF(1520, 0, 80, 30),
                                    QRectF(0, 860, 120, 30), QRectF(10, 400, 1580, 60)])
def test_note_stays_on_screen_and_never_covers_its_target(target: QRectF) -> None:
    box, _side = mk.place_box(target, QSizeF(180, 40), AREA)
    inner = AREA.adjusted(mk.EDGE_PAD, mk.EDGE_PAD, -mk.EDGE_PAD, -mk.EDGE_PAD)
    assert inner.contains(box)
    assert box.intersected(target).isEmpty()


def test_note_avoids_the_capsule_and_other_marks() -> None:
    target = QRectF(700, 400, 120, 30)
    capsule = QRectF(500, 440, 600, 120)            # right under the target
    box, side = mk.place_box(target, QSizeF(160, 34), AREA, avoid=[capsule])
    assert side != "bottom" and box.intersected(capsule).isEmpty()


def test_physical_rects_map_per_screen() -> None:
    screens = [Scr(0, 1920, 1080, 1.0), Scr(1920, 1707, 960, 1.5)]       # 2560x1440 at 150%
    assert mk.native_rect_to_logical((100, 100, 200, 140), screens) == QRectF(100, 100, 100, 40)
    r = mk.native_rect_to_logical((1920 + 300, 150, 1920 + 450, 210), screens)
    assert r == QRectF(1920 + 200, 100, 100, 40)


# --------------------------------------------------------------------- modes
def test_smart_mode_shows_highlights_notes_and_points(qapp: QApplication) -> None:
    layer = _layer()
    a = Anchor(rect=(700, 400, 820, 430))
    assert layer.highlight(a) and layer.hl.isVisible()
    assert layer.note(a, "Cheapest: 4,210", 2) and layer.note_win.isVisible()
    assert layer.pin(a, "Here", 1)
    assert layer.covers(760, 415) and not layer.covers(100, 100)
    layer.close()


def test_asked_mode_only_points_and_off_shows_nothing(qapp: QApplication) -> None:
    layer = _layer(mode="asked")
    a = Anchor(rect=(700, 400, 820, 430))
    assert not layer.highlight(a) and not layer.note(a, "x", 1)
    assert layer.pin(a, "Night light", None)
    layer.set_mode("off")
    assert not layer.pinned and not layer.pin(a, "x", None)
    layer.close()


def test_at_most_four_pinned_and_notes_dont_cover_other_controls(qapp: QApplication) -> None:
    layer = _layer()
    removed: list[str] = []
    layer.removed.connect(removed.append)
    ids = [layer.pin(Anchor(rect=(600, 100 + 50 * i, 800, 130 + 50 * i)), f"Step {i + 1}", i + 1) for i in range(5)]
    assert len(layer.pinned) == mk.MAX_PINNED and removed == [ids[0]]
    targets = [QRectF(p.highlight.target) for p in layer.pinned]
    for pin in layer.pinned:
        for t in targets:
            assert pin.note.box.intersected(t).isEmpty(), pin.text
    layer.clear()
    assert not layer.pinned and len(removed) == 5
    layer.close()


def test_closing_a_pinned_note_removes_it(qapp: QApplication) -> None:
    layer = _layer()
    mid = layer.pin(Anchor(rect=(700, 400, 820, 430)), "Here", None)
    layer.pinned[0].note.closed.emit()
    assert not layer.pinned and not layer._track.isActive()
    layer.close()
    del mid


def test_no_timers_without_pinned_marks(qapp: QApplication) -> None:
    layer = _layer()
    layer.highlight(Anchor(rect=(700, 400, 820, 430)))
    assert not layer._track.isActive() and not layer._follow.isActive()
    layer.pin(Anchor(rect=(700, 400, 820, 430)), "Here", None)
    assert layer._track.isActive()
    layer.clear()
    assert not layer._track.isActive() and not layer._follow.isActive()
    layer.close()


# ------------------------------------------------------------------ tracking
def test_pinned_mark_follows_its_window_and_hides_when_it_is_away(qapp: QApplication) -> None:
    state = {"frame": (500, 300, 1100, 700), "visible": True}
    layer = _layer(window_frame=lambda _h: state["frame"], window_visible=lambda _h: state["visible"])
    layer.pin(Anchor(rect=(700, 400, 820, 430), hwnd=42, pid=7), "Here", 1)
    pin = layer.pinned[0]
    state["frame"] = (560, 340, 1160, 740)                    # the window moved by (60, 40)
    layer._apply_visibility_and_frames()
    assert pin.rect == (760, 440, 880, 470)
    assert pin.highlight.target.left() == 760
    state["visible"] = False                                  # minimised / another app in front
    layer._apply_visibility_and_frames()
    assert pin.hidden and not pin.note.isVisible()
    state["visible"] = True
    layer._apply_visibility_and_frames()
    assert not pin.hidden and pin.note.isVisible()
    layer.close()


def test_rect_source_moves_the_mark_and_hides_it_when_scrolled_away(qapp: QApplication) -> None:
    where: dict[str, tuple[int, int, int, int] | None] = {"r": (700, 400, 820, 430)}
    layer = _layer(rect_source=lambda _a: where["r"])
    layer.pin(Anchor(rect=(700, 400, 820, 430), element_id="e5"), "Here", None)
    pin = layer.pinned[0]
    where["r"] = (700, 300, 820, 330)                         # the page scrolled
    layer._tick()
    assert pin.rect == (700, 300, 820, 330) and pin.highlight.target.top() == 300
    where["r"] = None                                         # scrolled out of view
    layer._tick()
    assert pin.note.isVisible()                               # one missed lookup is a blip, not a scroll
    pin.extra["none_since"] -= mk.LOST_GRACE_S + 0.1          # still gone after the grace period
    layer._tick()
    assert not pin.note.isVisible()
    where["r"] = (700, 350, 820, 380)                         # back again
    layer._tick()
    assert pin.note.isVisible() and pin.rect == (700, 350, 820, 380)
    layer.close()


def test_dragging_a_window_follows_only_between_move_start_and_end(qapp: QApplication) -> None:
    layer = _layer()
    layer.pin(Anchor(rect=(700, 400, 820, 430), hwnd=42, pid=7), "Here", None)
    layer._on_win_event(osc.EVENT_SYSTEM_FOREGROUND, 42)               # not a drag: one update, no follow
    assert not layer._follow.isActive()
    layer._on_win_event(osc.EVENT_SYSTEM_MOVESIZESTART, 42)
    assert layer._follow.isActive()
    layer._on_win_event(osc.EVENT_SYSTEM_MOVESIZEEND, 42)
    assert not layer._follow.isActive()
    layer._on_win_event(osc.EVENT_SYSTEM_MOVESIZESTART, 42)            # a lost "move ended" can't run forever
    layer._follow_since = time.monotonic() - mk.FOLLOW_MAX_S - 1
    layer._follow_tick()
    assert not layer._follow.isActive()
    layer.close()


def test_game_mode_hides_marks_and_brings_pins_back(qapp: QApplication) -> None:
    layer = _layer()
    layer.pin(Anchor(rect=(700, 400, 820, 430)), "Here", None)
    layer.set_suppressed(True)
    assert not layer.pinned[0].note.isVisible()
    assert not layer.highlight(Anchor(rect=(1, 1, 50, 50)))
    layer.set_suppressed(False)
    assert layer.pinned[0].note.isVisible()
    layer.close()


def test_paint_cost(qapp: QApplication) -> None:
    layer = _layer()
    a = Anchor(rect=(700, 400, 820, 430))
    layer.note(a, "Cheapest: 4,210", 3)
    layer.pin(Anchor(rect=(300, 200, 400, 230)), "Open Display", 1)
    layer.show_review(Anchor(rect=(1300, 700, 1400, 740)), "Sending", 3)
    for w in (layer.note_win, layer.pinned[0].note, layer.review, layer.hl):
        w.reveal = 1.0
        w.grab()                                              # first paint warms the shared shadow cache
        w.grab()
        assert w.paint_ms < 15                                # generous for a busy CI box; ~0.6 ms offscreen at 2x
    layer.close()


# ----------------------------------------------------------- the controller
def _controller(**kw: object) -> ov.OverlayController:
    ctl = ov.OverlayController(accent="#FF8A4C", position="bottom_center", autohide_s=4,
                               on_command=lambda _t: None, on_stop=lambda: None, on_quit=lambda: None,
                               on_open_logs=lambda: None, confirm_flag=threading.Event(), **kw)  # type: ignore[arg-type]
    ctl.marks.screens = lambda: [Scr()]
    ctl.marks.window_frame = lambda _h: None
    ctl.marks.window_visible = lambda _h: True
    return ctl


def test_controller_point_and_clear_from_another_thread(qapp: QApplication) -> None:
    ctl = _controller()
    out: list[str] = []
    t = threading.Thread(target=lambda: out.append(ctl.point(Anchor(rect=(700, 400, 820, 430), element_id="e3"),
                                                             "Night light", 2)))
    t.start()
    t.join()
    _pump(qapp)
    assert out[0] and [m.compact() for m in ctl.marks_shown()] == [{"id": out[0], "text": "Night light", "n": 2,
                                                                     "on": "e3"}]
    assert ctl.marks.pinned and ctl.marks.pinned[0].id == out[0]
    ctl.marks.pinned[0].note.closed.emit()                    # the X
    _pump(qapp)
    assert ctl.marks_shown() == []
    ctl.point(Anchor(rect=(700, 400, 820, 430)), "Here", None)
    ctl.clear_marks()
    _pump(qapp)
    assert ctl.marks_shown() == [] and not ctl.marks.pinned


def test_escape_twice_clears_marks_only_when_no_task_runs(qapp: QApplication) -> None:
    ctl = _controller()
    ctl.point(Anchor(rect=(700, 400, 820, 430)), "Here", None)
    _pump(qapp)
    assert not ctl.escape_pressed(busy=True) and ctl.marks_shown()
    assert not ctl.escape_pressed(busy=False) and ctl.marks_shown()   # one Esc is for the app's menu
    ctl._last_idle_esc = time.monotonic() - 2                         # too slow: still just one Esc
    assert not ctl.escape_pressed(busy=False) and ctl.marks_shown()
    assert ctl.escape_pressed(busy=False)                              # twice within a second: clear
    _pump(qapp)
    assert not ctl.marks_shown() and not ctl.marks.pinned
    assert not ctl.escape_pressed(busy=False)                 # nothing left: Esc is just Esc


def test_review_runs_out_then_goes_ahead(qapp: QApplication) -> None:
    ctl = _controller()
    t0 = time.monotonic()
    assert ctl.review(Anchor(rect=(700, 400, 820, 430)), "Sending", 0.2) is True
    assert time.monotonic() - t0 >= 0.19
    assert ctl.review(Anchor(rect=(700, 400, 820, 430)), "Sending", 0) is True      # off: at once


@pytest.mark.parametrize("how", ["esc", "enter", "cancel", "abort", "takeover"])
def test_review_can_be_stopped_or_sent_now(qapp: QApplication, how: str) -> None:
    ctl = _controller()
    result: list[bool] = []
    t = threading.Thread(target=lambda: result.append(ctl.review(Anchor(rect=(700, 400, 820, 430)), "Sending", 5)))
    t.start()
    end = time.monotonic() + 2
    while not ctl.review_pending and time.monotonic() < end:
        time.sleep(0.01)
    assert ctl.confirm_flag is not None and ctl.confirm_flag.is_set()   # Enter / Esc are routed to it
    try:
        if how == "esc":
            ctl.resolve_confirm(False)
        elif how == "enter":
            ctl.resolve_confirm(True)
        elif how == "cancel":
            assert ctl.escape_pressed(busy=True)
        elif how == "abort":
            osc.ABORT_EVENT.set()
        else:
            osc.TAKEOVER_EVENT.set()
        t.join(2)
    finally:
        osc.ABORT_EVENT.clear()
        osc.TAKEOVER_EVENT.clear()
    assert result == [how == "enter"]
    assert not ctl.review_pending and not ctl.confirm_flag.is_set()
    _pump(qapp)


def test_ring_only_for_bare_points_and_not_when_marks_are_off(qapp: QApplication,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    ctl = _controller()
    seen: list[tuple[int, int]] = []
    monkeypatch.setattr(ctl.click_ring, "flash_at_native", lambda x, y: seen.append((x, y)))
    ctl.highlight(Anchor(rect=(700, 400, 820, 430)))
    ctl.clicked(760, 415)                                     # the control already has its outline
    ctl.clicked(100, 100)                                     # a bare point: ring
    _pump(qapp)
    assert seen == [(100, 100)]
    ctl.set_marks_mode("off")
    _pump(qapp)
    ctl.clicked(300, 300)
    _pump(qapp)
    assert seen == [(100, 100)] and ctl.point(Anchor(x=1, y=1), "x", None) == ""


def test_empty_note_takes_the_note_down_and_rect_source_is_keyed(qapp: QApplication) -> None:
    ctl = _controller()
    a = Anchor(rect=(700, 400, 820, 430), element_id="e12#3")
    ctl.note(a, "Needs your OK", 30)
    _pump(qapp)
    assert ctl.marks.note_win.isVisible()
    ctl.note(a, "", 0.0)                                      # the prompt was answered
    _pump(qapp)
    assert ctl.marks.note_win._anim.endValue() == 0.0 or not ctl.marks.note_win.isVisible()
    keys: list[str] = []
    ctl.set_rect_source(lambda key: keys.append(key) or (700, 300, 820, 330))
    ctl.marks._async = False
    ctl.point(a, "Here", None)
    _pump(qapp)
    ctl.marks._tick()
    assert keys == ["e12#3"] and ctl.marks.pinned[0].rect == (700, 300, 820, 330)


def test_text_scale_and_input_active(qapp: QApplication) -> None:
    ctl = _controller(text_scale=1.25)
    assert ctl.subtitles is not None and ctl.subtitles.scale == 1.25 and ctl.marks.scale == 1.25
    ctl.set_text_scale(1.5)
    _pump(qapp)
    assert ctl.subtitles.scale == 1.5 and ctl.marks.scale == 1.5
    ctl.point(Anchor(rect=(700, 400, 820, 430)), "Here", None)
    _pump(qapp)
    ctl.input_active(True)
    assert ctl.marks.pinned[0].note._input_active
    ctl.input_active(False)
    assert not ctl.marks.pinned[0].note._input_active


def test_game_mode_from_the_capsule_reaches_the_marks(qapp: QApplication) -> None:
    ctl = _controller()
    ctl.window.set_suppressed(True)
    assert ctl.marks.suppressed
    ctl.window.set_suppressed(False)
    assert not ctl.marks.suppressed
