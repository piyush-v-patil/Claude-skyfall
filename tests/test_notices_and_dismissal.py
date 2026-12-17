"""Short notices, dismissing a result, the status word, late captions and the Windows toast rule.

These drive the real OverlayController (offscreen) and main's helpers with fakes.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication

import main
import overlay as ov

_app = QApplication.instance() or QApplication([])


def _pump(ms: int = 120) -> None:
    end = time.time() + ms / 1000
    while time.time() < end:
        _app.processEvents()
        time.sleep(0.005)


def _controller(text_surfaces: str = "split", position: str = "bottom_center") -> ov.OverlayController:
    ctl = ov.OverlayController("#FF8A4C", position, 60.0, on_command=lambda t: None, on_stop=lambda: None,
                               on_quit=lambda: None, on_open_logs=lambda: None, text_surfaces=text_surfaces)
    ctl.window._anim.setDuration(10)
    return ctl


def _running(ctl: ov.OverlayController) -> None:
    ctl.state("thinking", {"model": "m", "command": "open youtube"})
    ctl.stream_text("Opening YouTube")
    ctl.plan(["Press Ctrl+T", "Type youtube.com"])
    ctl.state("acting", {})
    ctl.step(0, "running")
    _pump()


# ------------------------------------------------------------------ notices
def test_a_notice_never_replaces_a_running_tasks_card_or_words() -> None:
    ctl = _controller()
    _running(ctl)
    ctl.notice("Busy - press Esc twice to stop the current task", "error")
    _pump()
    sub = ctl.subtitles
    assert sub is not None and "Busy" in sub.text and sub.status == "Problem"
    assert ctl.window.state == "acting" and [s.label for s in ctl.window.steps] == ["Press Ctrl+T", "Type youtube.com"]
    ctl.NOTICE_S = 0.05
    ctl._end_notice(ctl._notice_gen)                       # what the timer does a moment later
    _pump()
    assert sub.kind == "intent" and sub.text == "Opening YouTube" and sub.status == "Working"
    ctl.close()


def test_idle_messages_are_notices_and_a_new_word_wins_over_one() -> None:
    ctl = _controller()
    ctl.state("idle", {"message": "Didn't catch that"})
    _pump()
    assert ctl.subtitles is not None and ctl.subtitles.text == "Didn't catch that"
    assert ctl.subtitles.status == "Note" and ctl.window.state == "idle"
    ctl.close()


def test_capsule_mode_shows_a_notice_as_a_short_pill_and_it_goes_away() -> None:
    ctl = _controller("capsule")
    ctl.state("idle", {"message": "Text size 125%"})
    _pump()
    assert ctl.window.state == "ready" and ctl.window.headline == "Text size 125%"
    assert ctl.window._hide_timer.isActive() and ctl.window._hide_timer.interval() <= ov.READY_MS
    ctl.close()


def test_capsule_mode_notice_during_a_task_is_restored() -> None:
    ctl = _controller("capsule")
    _running(ctl)
    ctl.window.headline = "Opening YouTube"
    ctl.notice("Busy - press Esc twice", "error")
    _pump()
    assert ctl.window.headline == "Busy - press Esc twice" and ctl.window.state == "acting"
    assert len(ctl.window.steps) == 2
    ctl.window._end_notice()
    assert ctl.window.headline == "Opening YouTube"
    ctl.close()


def test_the_ready_pill_goes_away_by_itself() -> None:
    ctl = _controller()
    ctl.state("ready", {"message": "Skyfall ready"})
    _pump()
    assert ctl.window.state == "ready"
    assert ctl.window._hide_timer.isActive() and ctl.window._hide_timer.interval() <= 4000
    ctl.close()


# ------------------------------------------------------------- dismissing
def test_closing_the_capsule_result_takes_the_top_bar_down_too() -> None:
    ctl = _controller()
    ctl.state("done", {"message": "Saved the file.", "command": "x"})
    _pump()
    assert ctl.subtitles is not None and ctl.subtitles.text == "Saved the file."
    ctl.window.close_btn.click()                         # the capsule's own Close button
    _pump(600)
    assert not (ctl.subtitles.isVisible() and ctl.subtitles.text)
    ctl.close()


def test_the_capsules_auto_hide_does_not_cut_a_reply_that_is_still_being_read() -> None:
    ctl = _controller()
    ctl.state("done", {"message": "One. Two. Three. Four. Five. Six.", "command": "x"})
    _pump()
    ctl.window.set_state("idle", {"auto": True})         # the capsule's hide timer fired
    _pump()
    assert ctl.subtitles is not None and ctl.subtitles.kind == "reply" and ctl.subtitles.text
    ctl.close()


def test_leaving_the_typed_command_bar_says_what_happened() -> None:
    ctl = _controller()
    _running(ctl)
    ctl.window.bar_cancel_state = ("question", {"message": "Stopped so you can type."})
    ctl.open_command_bar(0)
    _pump()
    ctl.window.input.clear()
    ctl.window._submit()
    _pump()
    sub = ctl.subtitles
    assert sub is not None and sub.kind == "reply" and sub.text.startswith("Stopped so you can type")
    ctl.close()


# ------------------------------------------------------------ status word
def test_one_status_word_for_the_whole_task_and_none_swapped_under_a_reply() -> None:
    ctl = _controller()
    sub = ctl.subtitles
    assert sub is not None
    seen = []
    for turn in range(3):
        ctl.state("thinking", {"model": "m", "command": "x" if turn == 0 else ""})
        _pump(30)
        seen.append(sub.status)
        ctl.state("acting", {})
        ctl.state("observing", {})
        _pump(30)
        seen.append(sub.status)
    assert seen == ["Thinking", "Working", "Working", "Working", "Working", "Working"]
    ctl.state("done", {"message": "All done with that. " * 8, "command": "x"})
    _pump()
    assert (sub.kind, sub.status) == ("reply", "Done")
    ctl.state("observing", {})                           # a late event while the reply is being read
    _pump()
    assert sub.kind == "reply" and sub.status == "Done"
    ctl.close()


def test_new_words_replace_a_reply_and_bring_their_own_status_word() -> None:
    ctl = _controller()
    sub = ctl.subtitles
    assert sub is not None
    ctl.state("done", {"message": "Old answer. " * 8, "command": "x"})
    _pump()
    ctl.state("thinking", {"model": "m"})
    ctl.state("acting", {})
    ctl.stream_text("Working on the new thing")
    _pump()
    assert sub.kind == "intent" and sub.status == "Working"
    ctl.close()


def test_a_late_caption_does_not_replace_the_working_intent() -> None:
    ctl = _controller()
    ctl.state("transcribing", {})
    ctl.state("thinking", {"model": "m", "command": "open spotify"})
    ctl.stream_text("Opening Spotify")
    _pump()
    ctl.caption("open spotify")
    _pump()
    assert ctl.subtitles is not None and ctl.subtitles.kind == "intent" and ctl.subtitles.text == "Opening Spotify"
    ctl.close()


# -------------------------------------------------- main: busy notice, voice, toast
def _fake_app(ui: object, busy: bool = False) -> types.SimpleNamespace:
    lock = threading.Lock()
    if busy:
        lock.acquire()
    said: list[str] = []
    return types.SimpleNamespace(
        cfg=types.SimpleNamespace(NOTIFY_TOASTS=True), ui=ui, _busy=lock, _lifecycle=threading.Lock(),
        speaker=types.SimpleNamespace(stop=lambda: None, say=lambda text, sound=None: said.append(text)),
        said=said)


class _Ui:
    def __init__(self, shows: bool = True) -> None:
        self.notices: list[tuple[str, str]] = []
        self.states: list[tuple[str, dict]] = []
        self.toasts: list[tuple[str, str, str]] = []
        self.shows = shows

    def notice(self, text: str, kind: str = "info", speak: bool = False) -> None:
        self.notices.append((text, kind))

    def state(self, name: str, info: dict) -> None:
        self.states.append((name, info))

    def notify(self, title: str, body: str, kind: str) -> None:
        self.toasts.append((title, body, kind))

    def shows_text(self) -> bool:
        return self.shows


def test_a_second_command_while_busy_is_a_notice_not_an_error_state() -> None:
    ui = _Ui()
    app = _fake_app(ui, busy=True)
    assert main.SkyfallApp.start_task(app, "another", None, {}) is False
    assert ui.notices == [("Busy - press Esc twice to stop the current task", "error")] and ui.states == []


def test_voice_errors_during_a_task_are_notices() -> None:
    ui = _Ui()
    app = _fake_app(ui, busy=True)
    main.SkyfallApp._voice_state(app, "error", {"message": "Command too long. Try under 30 seconds."})
    main.SkyfallApp._voice_state(app, "listening", {})
    assert ui.notices == [("Command too long. Try under 30 seconds.", "error")] and ui.states == [("listening", {})]
    idle_app = _fake_app(ui, busy=False)
    main.SkyfallApp._voice_state(idle_app, "error", {"message": "Microphone unavailable: x"})
    assert ui.states[-1] == ("error", {"message": "Microphone unavailable: x"})


@pytest.mark.parametrize(("shows", "elapsed", "toasted"), [
    (True, 3.0, False),          # the reply is on screen and spoken: no third copy
    (False, 3.0, True),          # game mode: the overlay can't show it
    (True, 120.0, True),         # a long task: you have probably looked away
])
def test_the_windows_toast_is_not_a_third_copy(shows: bool, elapsed: float, toasted: bool) -> None:
    ui = _Ui(shows)
    app = _fake_app(ui)
    main.SkyfallApp._announce_outcome(app, "done", "Playing your focus playlist.", "open spotify", elapsed)
    assert app.said == ["Playing your focus playlist."]          # the spoken reply is unchanged
    assert bool(ui.toasts) is toasted


def test_the_overlay_says_whether_it_shows_text() -> None:
    ctl = _controller()
    assert ctl.shows_text()
    ctl.window.set_suppressed(True)
    assert not ctl.shows_text()
    ctl.close()
