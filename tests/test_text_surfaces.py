"""The two text surfaces: subtitles at the top of the screen and a label at the mouse pointer."""

from __future__ import annotations

import os
import sys
import time

import pytest
from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cursor_label as cl
import overlay as ov
import subtitles as sb
from config import SkyfallConfig

SCREEN = QRect(0, 0, 1600, 900)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _controller(mode: str = "split") -> ov.OverlayController:
    ctl = ov.OverlayController(accent="#FF8A4C", position="bottom_center", autohide_s=4,
                               on_command=lambda _t: None, on_stop=lambda: None, on_quit=lambda: None,
                               on_open_logs=lambda: None, text_surfaces=mode)
    if ctl.subtitles is not None:
        ctl.subtitles.screen_rect = SCREEN
    return ctl


def _pump(qapp: QApplication) -> None:
    for _ in range(3):
        qapp.processEvents()


def test_default_and_validation() -> None:
    assert SkyfallConfig(USE_GPU=False).TEXT_SURFACES == "split"
    with pytest.raises(ValueError):
        SkyfallConfig(USE_GPU=False, TEXT_SURFACES="banner").validate()


def test_words_go_to_the_subtitles_and_steps_to_the_pointer(qapp: QApplication) -> None:
    ctl = _controller()
    sub, label = ctl.subtitles, ctl.cursor_label
    assert sub is not None and label is not None and ctl.window.compact_text
    ctl.state("listening", {})
    ctl.caption("open spotify and")
    ctl.caption("open spotify and play")
    _pump(qapp)
    assert sub.kind == "you" and sub.text == "open spotify and play" and sub.status == "Listening"
    assert ctl.window.caption == ""                               # not repeated in the capsule
    ctl.state("thinking", {"command": "open spotify"})
    ctl.stream_text("Opening ")
    ctl.stream_text("Spotify")
    _pump(qapp)
    assert sub.kind == "intent" and sub.text == "Opening Spotify" and sub.status == "Thinking"
    ctl.plan([])
    ctl.plan_add("Open Spotify")
    ctl.state("acting", {})
    ctl.step(0, "running")
    _pump(qapp)
    assert label.isVisible() and label.text == "Open Spotify" and sub.status == "Working"
    ctl.state("observing", {})
    _pump(qapp)
    assert label._hide_timer.isActive()                          # fades out shortly after the batch
    long = "Spotify is open and your focus playlist is playing. It has 42 songs, about 2 hours of music."
    ctl.state("done", {"message": long})
    _pump(qapp)
    assert sub.kind == "reply" and sub.status == "Done" and long.startswith(sub.text)
    assert ctl.window.full_text == long and len(ctl.window.headline) <= ov.COMPACT_CHARS + 1
    assert ctl.window.last_result == ("done", long)              # "Show last result" brings it all back


def test_capsule_mode_keeps_everything_in_the_capsule(qapp: QApplication) -> None:
    ctl = _controller("capsule")
    assert ctl.subtitles is None and ctl.cursor_label is None and not ctl.window.compact_text
    ctl.state("listening", {})
    ctl.caption("open spotify")
    _pump(qapp)
    assert ctl.window.caption == "open spotify"
    msg = "Spotify is open and your focus playlist is playing. It has 42 songs."
    ctl.state("done", {"message": msg})
    _pump(qapp)
    assert ctl.window.headline == msg


def test_live_words_settle_and_replies_are_paced(qapp: QApplication) -> None:
    bar = sb.SubtitleBar()
    bar.screen_rect = SCREEN
    bar.show_user("open spot")
    bar.show_user("open spotify please")
    assert bar._stable == len("open")                            # "spotify" was re-heard, "please" is new
    reply = " ".join(["This is a sentence that keeps going for a while to fill the line."] * 6)
    bar.show_reply(reply)
    pieces = [bar.text, *bar._chunks]
    assert len(pieces) > 1 and " ".join(pieces) == " ".join(reply.split())
    assert all(bar._fits(p) for p in pieces)                     # each fits three lines
    assert bar._chunk_timer.interval() >= sb.MIN_CHUNK_S * 1000
    w, _h = bar.content_size()
    assert w <= sb.MAX_W                                          # never a full-width banner
    short = sb.SubtitleBar()
    short.screen_rect = SCREEN
    short.show_reply("Done. Saved notes.txt to Documents.")
    assert short.text == "Done. Saved notes.txt to Documents." and not short._chunks   # whole, at once


def test_intent_is_one_line_with_the_newest_words(qapp: QApplication) -> None:
    bar = sb.SubtitleBar()
    bar.screen_rect = SCREEN
    bar.show_intent("word " * 120 + "the end")
    layout, tops, _ = bar._lines()
    assert len(tops) == 1 and layout.text().endswith("the end")


def test_label_follows_the_pointer_and_flips_at_edges(qapp: QApplication) -> None:
    pos = {"p": QPoint(400, 300)}
    label = cl.CursorLabel(cursor_pos=lambda: pos["p"], screen_at=lambda _p: SCREEN)
    label.show_label("Click “Send”")
    assert label.isVisible() and label._follow.isActive()
    x, y = label.x() + cl.MARGIN, label.y() + cl.MARGIN               # the pill's own top-left
    assert x > 400 and y > 300                                        # below-right of the pointer
    pos["p"] = QPoint(1590, 890)                                      # bottom-right corner
    label.follow()
    x, y = label.x() + cl.MARGIN, label.y() + cl.MARGIN
    assert x + label.width() - 2 * cl.MARGIN < 1590 and y + cl.PILL_H < 890   # flipped left and up
    label.show_label("Type “" + "x" * 200 + "”")
    assert label.width() < cl.MAX_TEXT_W + 80                         # long labels are elided
    label.hide_now()
    assert not label.isVisible() and not label._follow.isActive()     # no polling while hidden


def test_place_near_stays_on_screen() -> None:
    for cursor in (QPoint(0, 0), QPoint(1599, 0), QPoint(0, 899), QPoint(1599, 899), QPoint(800, 450)):
        top_left = cl.place_near(cursor, (200, 64), SCREEN)
        pill = QRect(top_left.x() + cl.MARGIN, top_left.y() + cl.MARGIN, 200 - 2 * cl.MARGIN, 64 - 2 * cl.MARGIN)
        assert SCREEN.contains(pill), cursor


def test_click_ring_and_paint_cost(qapp: QApplication) -> None:
    ring = cl.ClickRing()
    ring.flash_at(QPoint(500, 400))
    assert ring.isVisible() and ring.geometry().center().x() in (499, 500, 501)
    bar = sb.SubtitleBar()
    bar.screen_rect = SCREEN
    bar.set_status("Done")
    bar.show_reply("It's 24 degrees and sunny in Pune right now, with a light breeze from the west.")
    bar._reveal = 1.0
    t0 = time.perf_counter()
    for _ in range(20):
        bar.grab()
    assert (time.perf_counter() - t0) / 20 < 0.02                     # generous bound for slow CI
