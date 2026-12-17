"""One owner per kind of text: the top bar says the words, the capsule says the status.

These drive the real OverlayController through whole sessions and assert that no string is shown on
two surfaces at once, that the bar never overlaps a capsule at the top of the screen, and that the
tray's "Show last result" reaches the top bar.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterator

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import QRectF
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

import overlay as ov

_app = QApplication.instance() or QApplication([])


def _pump(ms: int = 90) -> None:
    end = time.time() + ms / 1000
    while time.time() < end:
        _app.processEvents()
        time.sleep(0.005)


def _controller(position: str, text_surfaces: str, autohide_s: float = 60.0) -> ov.OverlayController:
    ctl = ov.OverlayController("#FF8A4C", position, autohide_s, on_command=lambda t: None, on_stop=lambda: None,
                               on_quit=lambda: None, on_open_logs=lambda: None, text_surfaces=text_surfaces)
    ctl.window._anim.setDuration(10)                 # no waiting for the capsule's glide in tests
    return ctl


def _capsule_strings(ctl: ov.OverlayController) -> list[str]:
    w = ctl.window
    return [s.strip() for s in (w.headline, w.subline, *[step.label for step in w.steps]) if s and s.strip()]


def _bar_text(ctl: ov.OverlayController) -> str:
    sub = ctl.subtitles
    return sub.text if sub is not None and sub.isVisible() else ""


def _overlap_report(ctl: ov.OverlayController) -> list[str]:
    """Strings that two surfaces show at once (either containing the other, ignoring case)."""
    bar = _bar_text(ctl).lower()
    return [s for s in _capsule_strings(ctl) if len(s) > 2 and bar and (s.lower() in bar or bar in s.lower())]


def _session(ctl: ov.OverlayController) -> Iterator[str]:
    """Every state of one task, yielding after each so the test can look at the surfaces."""
    ctl.caption("open spotify and play my focus playlist")
    ctl.state("listening", {})
    yield "listening"
    ctl.state("thinking", {"model": "claude-haiku-5-5", "command": "open spotify and play my focus playlist"})
    yield "thinking"
    for piece in ("Opening ", "Spotify ", "and searching ", "for your focus playlist"):
        ctl.stream_text(piece)
    yield "intent"
    ctl.plan(["Open Spotify", "Click search", "Type focus"])
    ctl.state("acting", {})
    ctl.step(0, "running")
    yield "acting"
    ctl.state("observing", {})
    yield "observing"
    ctl.state("done", {"message": "Playing your focus playlist on Spotify.",
                       "command": "open spotify and play my focus playlist"})
    yield "done"
    ctl.state("question", {"message": "Which of the two Budget.xlsx files should I use?"})
    yield "question"
    ctl.state("error", {"message": "Couldn't find a Save button."})
    yield "error"


@pytest.mark.parametrize("position", ["top_center", "bottom_center", "bottom_right"])
def test_no_text_is_shown_on_two_surfaces(position: str) -> None:
    ctl = _controller(position, "split")
    for name in _session(ctl):
        _pump()
        assert _overlap_report(ctl) == [], f"{name}: {_overlap_report(ctl)} on both surfaces"
        if name in ("listening", "thinking", "intent", "observing", "done", "question", "error"):
            # status only: no headline or subline prose in the capsule in split mode
            assert ctl.window.headline == "" and ctl.window.subline == "", (name, _capsule_strings(ctl))


def test_the_capsule_alone_carries_the_words_in_capsule_mode() -> None:
    ctl = _controller("bottom_center", "capsule")
    assert ctl.subtitles is None and not ctl.window.compact_text
    for name in _session(ctl):
        _pump()
        if name == "done":
            assert ctl.window.headline == "Playing your focus playlist on Spotify."


def test_the_bar_says_what_was_asked_while_thinking_and_the_reply_at_the_end() -> None:
    ctl = _controller("bottom_center", "split")
    seen: dict[str, tuple[str, str]] = {}
    for name in _session(ctl):
        _pump()
        sub = ctl.subtitles
        seen[name] = (sub.kind, sub.text)
    assert seen["thinking"][0] in ("you", "intent") and "spotify" in seen["thinking"][1].lower()
    assert seen["intent"][0] == "intent" and "Opening Spotify" in seen["intent"][1]
    assert seen["done"] == ("reply", "Playing your focus playlist on Spotify.")
    assert seen["error"][0] == "reply" and "Save button" in seen["error"][1]


def test_a_typed_command_is_echoed_by_the_bar_while_thinking() -> None:
    ctl = _controller("bottom_center", "split")
    ctl.state("thinking", {"model": "claude-haiku-5-5", "command": "lock the screen"})
    _pump()
    assert ctl.subtitles.kind == "intent" and ctl.subtitles.text == "lock the screen"
    assert ctl.window.subline == ""


def _rects(ctl: ov.OverlayController) -> tuple[QRectF, QRectF]:
    w = ctl.window
    g, pr = w.geometry(), w._pill_rect()
    capsule = QRectF(g.x() + pr.x(), g.y() + pr.y(), pr.width(), pr.height())
    sub = ctl.subtitles
    sg = sub.geometry()
    bw, bh = sub.box_size()
    return capsule, QRectF(sg.x() + (sg.width() - bw) / 2, sg.y() + ov.BAR_MARGIN, bw, bh)


def test_the_bar_never_overlaps_a_capsule_at_the_top() -> None:
    ctl = _controller("top_center", "split")
    for name in _session(ctl):
        _pump(140)
        if ctl.subtitles.isVisible():
            capsule, bar = _rects(ctl)
            assert not capsule.intersects(bar), (name, capsule, bar)
    ctl.state("done", {"message": "ok"})
    ctl.window._set_toast_hover(True)
    ctl.window._relayout()
    _pump(140)
    capsule, bar = _rects(ctl)
    assert capsule.height() > ov.PILL_H and not capsule.intersects(bar)      # the card with buttons too


def test_a_result_is_an_icon_until_hovered_then_the_buttons_and_the_command() -> None:
    ctl = _controller("bottom_center", "split")
    ctl.state("done", {"message": "Saved the file.", "command": "save this as notes.txt"})
    _pump()
    w = ctl.window
    assert w._target[0] <= ov.COMPACT_W + 1 and w.full_text == "Saved the file."
    w._set_toast_hover(True)
    w._relayout()
    _pump()
    assert w._target[0] >= 440 and w.copy_btn.isVisibleTo(w) and not w.expand_btn.isVisibleTo(w)
    w.copy_btn.click()
    assert QGuiApplication.clipboard().text() == "Saved the file."       # Copy has the whole reply


def test_show_last_result_reaches_the_top_bar() -> None:
    ctl = _controller("bottom_center", "split")
    ctl.state("done", {"message": "Playing your focus playlist on Spotify.", "command": "x"})
    _pump()
    ctl.subtitles.clear()
    _pump(320)
    assert not ctl.subtitles.isVisible()
    ctl.show_last_result()
    _pump()
    assert ctl.subtitles.kind == "reply" and "focus playlist" in ctl.subtitles.text
    assert ctl.window.headline == ""


def test_reading_time_follows_the_real_text_even_when_the_capsule_is_just_an_icon() -> None:
    ctl = _controller("bottom_center", "split", autohide_s=4.0)
    ctl.state("done", {"message": "ok"})
    short = ctl.window._reading_ms()
    ctl.state("done", {"message": " ".join(["word"] * 60)})
    assert ctl.window._reading_ms() > short


def test_marks_avoid_what_is_drawn_not_the_whole_transparent_window() -> None:
    ctl = _controller("bottom_center", "split")
    ctl.state("thinking", {"model": "claude-haiku-5-5", "command": "x"})
    ctl.stream_text("Opening Spotify")
    _pump()
    rects = ctl._mark_avoid()
    assert rects, "the capsule and the bar are on screen"
    assert all(r.width() < ov.CANVAS_W and r.height() < ov.CANVAS_H / 2 for r in rects), rects
