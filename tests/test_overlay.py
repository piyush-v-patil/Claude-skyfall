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

import overlay as ov
import settings_window as sw
from config import SkyfallConfig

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


@pytest.mark.parametrize("style", ov.STYLES)
def test_every_style_draws_every_state(style: str) -> None:
    _app = QApplication.instance() or QApplication([])
    w = ov.OverlayWindow("#FF8A4C", "bottom_center", 4.0, idle_handle=True, style=style)
    w.show()
    for state, info in (("listening", {}), ("transcribing", {}), ("thinking", {"model": "haiku"}),
                        ("acting", {"message": "Clicking Save"}), ("done", {"message": "Done."}),
                        ("question", {"message": "Which folder?"}), ("error", {"message": "No network"}),
                        ("idle", {})):
        w.set_state(state, info)
        w.push_level(0.6)
        w._tick()
        assert not w.grab().isNull()
    w.close()


def test_island_sits_at_the_top_and_edge_glow_follows_the_state() -> None:
    _app = QApplication.instance() or QApplication([])
    island = ov.OverlayWindow("#FF8A4C", "bottom_center", 4.0, idle_handle=False, style="island")
    assert island.position == "top_center"
    island.close()
    edge = ov.OverlayWindow("#FF8A4C", "bottom_center", 4.0, idle_handle=False, style="edge")
    edge.show()
    edge.set_state("listening", {})
    assert edge.edges is not None and edge.edges.visible
    edge.set_state("done", {"message": "Done."})
    assert not edge.edges.visible                          # the glow is for listening and working only
    edge.close()
    assert ov.OverlayWindow("#FF8A4C", "bottom_center", 4.0, style="nonsense").style == "refined"


@pytest.mark.parametrize("style", ov.STYLES)
def test_live_caption_widens_the_capsule_and_clears(style: str) -> None:
    _app = QApplication.instance() or QApplication([])
    w = ov.OverlayWindow("#FF8A4C", "bottom_center", 4.0, idle_handle=False, style=style)
    w.show()
    w.set_state("listening", {})
    plain_w = w._desired_size()[0]
    w.set_caption("open spotify and play some focus music")
    assert w.caption and w._desired_size()[0] >= plain_w
    w._tick()
    assert not w.grab().isNull()
    w.set_caption("x " * 300)                                  # very long: capped, newest words kept
    assert w._desired_size()[0] <= ov.TOAST_MAX_W
    w.set_state("transcribing", {})
    assert w.caption                                           # stays until the final text arrives
    w.set_state("thinking", {})
    assert w.caption == ""
    w.set_caption("late caption")                              # ignored outside listening
    assert w.caption == ""
    w.close()


def test_dictation_box_is_steady_and_marks_settled_words() -> None:
    _app = QApplication.instance() or QApplication([])
    w = ov.OverlayWindow("#FF8A4C", "bottom_center", 4.0, idle_handle=False, style="refined")
    w.show()
    w.set_state("listening", {})
    widths, heights = set(), []
    for text in ("open", "open spotify", "open spotify and play some focus music and then turn the volume down",
                 "open spotify and play some focus music and then turn the volume down to about thirty percent "
                 "and remind me in an hour to take a break", "open spotify"):
        w.set_caption(text)
        wd, ht = w._desired_size()
        widths.add(wd)
        heights.append(ht)
    assert len(widths) == 1                                   # never jumps sideways
    assert heights == sorted(heights)                         # grows a line at a time, never shrinks back
    w.set_caption("open spotify and play")
    w.set_caption("open spotify and pay music")               # a re-read changed the tail
    assert w.caption[: w._caption_stable] == "open spotify and"   # settled words stay white
    w._tick()
    img = w.grab().toImage()
    assert not img.isNull()
    w.close()


def test_capsule_is_click_through_only_while_skyfall_sends_input(win: ov.OverlayWindow,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(ov.osc, "set_click_through", lambda hwnd, on: calls.append(on))
    win._click_through = False
    for state in ("thinking", "acting", "observing", "done", "idle"):
        win.set_state(state, {"message": "ok"})
    assert calls == []                      # Stop and the result buttons stay clickable
    win.set_input_active(True)
    win.set_input_active(True)
    win.set_input_active(False)
    assert calls == [True, False]


def test_result_toolbar_and_static_paint(window: ov.OverlayWindow) -> None:
    window.set_state("done", {"message": LONG, "command": "Check weather"})
    window._tick()
    assert not window._ticker.isActive()
    window._set_toast_hover(True)
    window._on_anim(1.0)
    assert window.retry_btn.isVisible() and not window.reply_btn.isVisible()
    window.copy_btn.click()
    assert QGuiApplication.clipboard().text() == LONG
    window.pin_btn.click()
    window._set_toast_hover(False)
    assert window.pinned and not window._hide_timer.isActive()
    normal_width = window._desired_size()[0]
    window.expand_btn.click()
    assert window._desired_size()[0] > normal_width
    window.close_btn.click()
    assert window.state == "idle" and not window.pinned and not window.expanded
    assert all(button.isHidden() for button in window.tools)


def test_retry_requires_review_and_reply_is_blank(window: ov.OverlayWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    submitted = []
    window.command_submitted.connect(submitted.append)
    monkeypatch.setattr(ov.osc, "foreground_window", lambda: 17)
    monkeypatch.setattr(ov.osc, "focus_window", lambda _: True)
    monkeypatch.setattr(ov.osc, "set_no_activate", lambda *_: None)
    window.set_state("error", {"command": "Open Claude", "message": "Timeout"})
    window._set_toast_hover(True)
    window._on_anim(1.0)
    window.retry_btn.click()
    assert window.state == "command" and window.input.selectedText() == "Open Claude"
    window.set_state("question", {"message": "Which file?"})
    window._set_toast_hover(True)
    window._on_anim(1.0)
    assert window.reply_btn.isVisible() and window.retry_btn.isHidden()
    window.reply_btn.click()
    assert window.state == "command" and window.input.text() == ""
    assert not submitted


def test_progress_controls(window: ov.OverlayWindow) -> None:
    stopped = []
    window.stop_requested.connect(lambda: stopped.append(True))
    window.set_state("thinking", {"command": "Search"})
    window.set_plan(["Open", "Search"])
    window.set_state("acting", {})
    window.set_step(0, "done")
    window.set_step(1, "running")
    window._on_anim(1.0)
    assert window.stop_btn.isVisible()
    window.stop_btn.click()
    assert stopped == [True]
    window.set_state("stopped", {})
    assert window.stop_btn.isHidden()


def test_settings_navigation_and_status(monkeypatch: pytest.MonkeyPatch) -> None:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(sw.us, "credential_status", lambda: None)
    monkeypatch.setattr(sw.us, "start_with_windows", lambda: False)
    monkeypatch.setattr(sw.SettingsWindow, "_microphones", staticmethod(list))
    from quick_commands import QuickCommands  # noqa: PLC0415

    quick = QuickCommands()
    monkeypatch.setattr(sw.us, "save_settings", lambda _: None)
    status = ["Loading…"]
    w = sw.SettingsWindow(SkyfallConfig(USE_GPU=False), lambda: None, lambda: None, quick=quick,
                          speech_status=lambda: status[0])
    w.show()
    assert w.speech_label.text() == "Loading…"
    status[0] = "Whisper small.en · CPU"
    for index, button in enumerate(w.navigation):
        button.click()
        assert w.pages.currentIndex() == index
        assert sum(item.isChecked() for item in w.navigation) == 1
    assert w.speech_label.text() == status[0]
    w.groups.setPlainText("start work = notepad")
    w.aliases.setPlainText("glob = claude")
    w._save_local()
    assert quick.shortcuts == {"start work": ("notepad",)}
    assert quick.corrections == {"glob": "claude"}
    quick.remember("volume up")
    w.refresh_local()
    assert w.history.toPlainText() == "volume up"
    w._clear_recent()
    assert not quick.recent and not w.history.toPlainText()
    w.close()


def test_review_learns_only_submitted_voice_edits(window: ov.OverlayWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ov.osc, "foreground_window", lambda: 17)
    monkeypatch.setattr(ov.osc, "focus_window", lambda _: True)
    monkeypatch.setattr(ov.osc, "set_no_activate", lambda *_: None)
    edits = []
    window.correction_submitted.connect(lambda *args: edits.append(args))
    window.review_command("Open Claude", "open glob")
    window.close_command_bar()
    window.open_command_bar(17)
    window.input.setText("Open Chrome")
    window._submit()
    assert not edits
    window.set_state("done", {"command": "open glob", "message": "Opened Glob", "voice": True})
    window._retry()
    window.input.setText("Open Claude")
    window._submit()
    assert edits == [("open glob", "Open Claude")]
