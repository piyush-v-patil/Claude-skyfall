"""App side of on-screen marks: the overlay's own voice controls, Esc to clear, typing to redirect a
running task, settings rows, and starting early at a pause while you're still talking."""

from __future__ import annotations

import dataclasses
import os
import queue
import sys
import threading
import time
import types
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QComboBox

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_hands_free import BLOCK, room, voice

import main
import quick_commands as qc
import settings_window as sw
import user_settings as us
import voice_input
from config import SkyfallConfig


# ------------------------------------------------------------ voice controls
@pytest.mark.parametrize(("said", "kind"), [
    ("Clear the marks", ("clear_marks", 0)), ("hide the notes please", ("clear_marks", 0)),
    ("clear the screen", ("clear_marks", 0)), ("get rid of those arrows", ("clear_marks", 0)),
    ("Make the text bigger", ("text_size", 1)), ("bigger text", ("text_size", 1)),
    ("make the text a little smaller", ("text_size", -1)), ("reset the text size", ("text_size", 0)),
    ("close the notes", None), ("delete the notes", None), ("open notes", None), ("clear history", None),
])
def test_overlay_controls_are_recognised_without_catching_app_commands(said: str, kind: Any) -> None:
    assert qc.ui_command(said) == kind


def test_text_size_steps_and_guide_followups() -> None:
    assert qc.next_text_scale(1.0, 1) == 1.15 and qc.next_text_scale(1.0, -1) == 0.9
    assert qc.next_text_scale(2.0, 1) == 2.0 and qc.next_text_scale(0.75, -1) == 0.75
    assert qc.next_text_scale(1.5, 0) == 1.0
    for said in ("next", "What's next?", "ok next step", "what do I do now", "continue"):
        assert qc.is_guide_followup(said), said
    assert not qc.is_guide_followup("open the next tab")


class FakeUI:
    def __init__(self, marks: bool = True) -> None:
        self.cleared = 0
        self.marks = marks
        self.scale: float | None = None
        self.states: list[tuple[str, Any]] = []
        self.bar: list[int] = []

    def clear_marks(self) -> None:
        self.cleared += 1
        self.marks = False

    def marks_shown(self) -> list[Any]:
        return [object()] if self.marks else []

    def set_text_scale(self, scale: float) -> None:
        self.scale = scale

    def state(self, name: str, info: dict) -> None:
        self.states.append((name, info.get("message")))

    def open_command_bar(self, hwnd: int) -> None:
        self.bar.append(hwnd)


def _app(ui: FakeUI | None = None, busy: bool = False) -> Any:
    app = types.SimpleNamespace(ui=ui or FakeUI(), cfg=SkyfallConfig(USE_GPU=False), _busy=threading.Lock(),
                                _text_scale=1.0, log=types.SimpleNamespace(debug=lambda *a, **k: None),
                                started=[], interrupted=[], quick=None, _text_spec=None,
                                speaker=types.SimpleNamespace(stop=lambda: None),
                                perception=types.SimpleNamespace(target_window=lambda: 42))
    if busy:
        app._busy.acquire()
    for name in ("_ui_command", "set_text_scale", "_clear_marks", "_marks_visible", "_new_command",
                 "_on_text_command", "_run_text_command", "_on_single_esc", "_watch_single_esc",
                 "_on_text_hotkey", "_voice_stop", "_cancel_words_on"):
        setattr(app, name, getattr(main.SkyfallApp, name).__get__(app))
    app._try_quick = lambda text, source: False
    app.start_task = lambda text, spec, meta: app.started.append((text, meta))
    app._interrupt_with = lambda text, meta: app.interrupted.append((text, meta))
    return app


def test_voice_controls_clear_marks_and_resize_text(monkeypatch: pytest.MonkeyPatch) -> None:
    saved: dict[str, Any] = {}
    monkeypatch.setattr("user_settings.save_settings", saved.update)
    app = _app()
    assert app._ui_command("clear the marks") and app.ui.cleared == 1
    assert app._ui_command("make the text bigger")
    assert app.ui.scale == 1.15 and saved["TEXT_SCALE"] == 1.15 and app._text_scale == 1.15
    assert app._ui_command("reset the text size") and app.ui.scale == 1.0
    assert not app._ui_command("open notepad")
    app._on_text_command("make the text smaller")
    assert app.started == [] and app.ui.scale == 0.9                   # never sent to Claude


def test_a_new_command_clears_old_marks_but_next_keeps_them() -> None:
    app = _app()
    app._on_text_command("open notepad")
    assert app.ui.cleared == 1 and app.started == [("open notepad", {"source": "text"})]
    app.ui.marks = True
    app._on_text_command("next")
    assert app.ui.cleared == 1 and app.started[-1][0] == "next"         # guide follow-up: marks stay


def test_typing_while_busy_redirects_the_task() -> None:
    app = _app(busy=True)
    aborted: list[Any] = []
    app._lifecycle = threading.Lock()
    app.agent = types.SimpleNamespace(task_serial=7, abort=lambda **k: aborted.append(k))
    app.ui.window = types.SimpleNamespace()
    app._on_text_hotkey()
    assert app.ui.bar == [42]                                           # the bar opens during a task
    # ...and the task stops at once, so Skyfall's keystrokes can't land in the bar you're typing in
    assert aborted == [{"reason": "interrupt", "task": 7}]
    state, info = app.ui.window.bar_cancel_state                        # an empty bar says how to go on
    assert state == "question" and "continue" in info["message"]
    app._on_text_command("actually use Firefox")
    assert app.interrupted == [("actually use Firefox", {"source": "text"})] and app.started == []


def test_interrupt_dispatches_typed_words_as_typed() -> None:
    calls: list[Any] = []
    app = types.SimpleNamespace(
        _lifecycle=threading.Lock(), _pending_interrupt=None, _busy=threading.Lock(), _task_thread=None,
        agent=types.SimpleNamespace(task_serial=1, abort=lambda **k: None),
        speaker=types.SimpleNamespace(stop=lambda: None),
        _run_text_command=lambda text, spec, meta: calls.append(("text", text, meta)),
        _on_voice_command=lambda text, spec, meta: calls.append(("voice", text, meta)))
    main.SkyfallApp._interrupt_with(app, "use Firefox", {"source": "text"})
    end = time.monotonic() + 2
    while not calls and time.monotonic() < end:
        time.sleep(0.01)
    assert calls == [("text", "use Firefox", {"source": "text", "interrupting": True})]


def test_single_esc_clears_marks_only_when_idle() -> None:
    fired: list[int] = []
    q: queue.SimpleQueue[Any] = queue.SimpleQueue()
    hk = types.SimpleNamespace(_register_esc=lambda: fired.append(1), _queue=q)
    app = _app()
    app.hotkeys = hk
    app._watch_single_esc()
    hk._register_esc()                                                  # what the keyboard hook calls
    assert fired == [1]                                                 # the kill-switch count still runs
    q.get_nowait()()                                                    # the dispatcher runs ours
    assert app.ui.cleared == 1
    busy = _app(busy=True)
    busy._on_single_esc()
    assert busy.ui.cleared == 0                                         # during a task Esc is the kill switch


# ------------------------------------------------------------ early start
def _early_listener(monkeypatch: pytest.MonkeyPatch, partial: str, final: str,
                    **cfg_kw: Any) -> tuple[voice_input.VoiceCommandListener, list[tuple[str, dict]]]:
    cfg = dataclasses.replace(SkyfallConfig(), ECHO_CANCEL=False, AUDIO_DUCK_MODE="off", HANDS_FREE=False,
                              LIVE_CAPTIONS=True, AUDIO_MIN_MS=0, EARLY_START=True, **cfg_kw)
    commands: list[tuple[str, dict]] = []
    lst = voice_input.VoiceCommandListener(
        cfg, speculative_capture=lambda: None,
        on_command=lambda text, _spec, meta: commands.append((text, meta)),
        on_state=lambda *_: None, on_level=lambda _v: None, on_caption=lambda _t: None)
    lst.recorder._stream = object()
    monkeypatch.setattr(lst.transcriber, "transcribe", lambda _a, partial_=False, **k: final
                        if not k.get("partial", partial_) else partial)
    monkeypatch.setattr(voice_input, "has_speech", lambda _a: True)
    return lst, commands


def _feed(lst: voice_input.VoiceCommandListener, audio: np.ndarray) -> None:
    for i in range(0, audio.size - BLOCK + 1, BLOCK):
        lst.recorder._callback(audio[i:i + BLOCK].reshape(-1, 1), BLOCK, None, None)


def _wait(cond: Any, s: float = 3.0) -> None:
    end = time.monotonic() + s
    while not cond() and time.monotonic() < end:
        time.sleep(0.02)


def test_early_start_sends_at_a_pause_and_the_rest_follows_up(monkeypatch: pytest.MonkeyPatch) -> None:
    lst, commands = _early_listener(monkeypatch, "open notepad", "open notepad and type hello")
    lst.on_press()
    _feed(lst, np.concatenate([voice(1.2), room(0.6)]))                # you pause after "open notepad"
    _wait(lambda: commands)
    assert commands and commands[0][0] == "open notepad" and commands[0][1]["early"]
    _feed(lst, voice(1.0))                                              # ...and keep talking
    lst.on_release(postroll=False)
    _wait(lambda: len(commands) == 2)
    assert commands[1][0] == "open notepad and type hello" and commands[1][1]["early_followup"]
    lst.stop()


def test_early_start_sends_nothing_more_when_you_said_nothing_new(monkeypatch: pytest.MonkeyPatch) -> None:
    lst, commands = _early_listener(monkeypatch, "open notepad", "Open Notepad.")
    lst.on_press()
    _feed(lst, np.concatenate([voice(1.2), room(0.6)]))
    _wait(lambda: commands)
    lst.on_release(postroll=False)
    time.sleep(0.4)
    assert [c[0] for c in commands] == ["open notepad"]
    lst.stop()


@pytest.mark.parametrize(("partial", "tail"), [
    ("open notepad and", 0.6),           # stops mid-phrase: wait for the rest
    ("open notepad", 0.0),               # still talking: no pause yet
])
def test_early_start_waits_for_a_real_pause_and_a_whole_command(monkeypatch: pytest.MonkeyPatch,
                                                                partial: str, tail: float) -> None:
    lst, commands = _early_listener(monkeypatch, partial, "open notepad and type hello")
    lst.on_press()
    _feed(lst, np.concatenate([voice(1.2), room(tail)]) if tail else voice(1.2))
    time.sleep(0.8)
    assert commands == []
    lst.on_release(postroll=False)
    _wait(lambda: commands)
    assert [c[0] for c in commands] == ["open notepad and type hello"]
    assert not commands[0][1].get("early_followup")
    lst.stop()


def test_early_start_is_off_by_default_and_needs_captions(monkeypatch: pytest.MonkeyPatch) -> None:
    assert SkyfallConfig().EARLY_START is False
    lst, _ = _early_listener(monkeypatch, "open notepad", "open notepad")
    assert lst.early_start
    off, _ = _early_listener(monkeypatch, "x y", "x y")
    off.early_start = False
    assert not off.early_start
    cfg = dataclasses.replace(SkyfallConfig(), LIVE_CAPTIONS=False, EARLY_START=True, ECHO_CANCEL=False)
    no_captions = voice_input.VoiceCommandListener(cfg, lambda: None, lambda *_: None, lambda *_: None,
                                                   lambda _v: None, on_caption=lambda _t: None)
    assert not no_captions.early_start
    for x in (lst, off):
        x.stop()


def test_early_start_never_fires_for_talk_not_meant_for_skyfall(monkeypatch: pytest.MonkeyPatch) -> None:
    lst, commands = _early_listener(monkeypatch, "open notepad", "open notepad")
    lst._phase, lst._auto, lst._quiet, lst._caption_gen = "recording", True, False, 1
    audio = np.concatenate([voice(1.2), room(0.6)])
    lst._maybe_start_early("open notepad", audio, woke=False, gen=1)    # no wake word, no session, no window
    assert commands == []
    lst._maybe_start_early("open notepad", audio, woke=True, gen=1)     # "Skyfall, open notepad"
    assert commands and commands[0][1]["addressed"] == "wake"
    lst._phase = "idle"
    lst.stop()


def test_voice_command_routes_early_followups_and_controls() -> None:
    seen: list[Any] = []
    app = _app(busy=True)
    app._interrupt_with = lambda text, meta: seen.append(("interrupt", text))
    app.voice = None
    main.SkyfallApp._on_voice_command(app, "open notepad and type hello", None,
                                      {"early_followup": True, "hands_free": False})
    assert seen == [("interrupt", "open notepad and type hello")]
    main.SkyfallApp._on_voice_command(app, "clear the marks", None, {"hands_free": True})
    assert app.ui.cleared == 1 and len(seen) == 1                       # a control: never interrupts


# ------------------------------------------------------------ settings rows
def test_settings_rows_save_the_right_types(monkeypatch: pytest.MonkeyPatch) -> None:
    _qapp = QApplication.instance() or QApplication([])
    saved: dict[str, Any] = {}
    monkeypatch.setattr(sw.us, "save_settings", saved.update)
    applied: list[Any] = []
    talk = types.SimpleNamespace(set_text_scale=applied.append, set_early_start=applied.append,
                                 talk_button="ctrl+shift+space")
    win = sw.SettingsWindow.__new__(sw.SettingsWindow)
    sw.QWidget.__init__(win)
    win.cfg, win._talk, win._pending = SkyfallConfig(USE_GPU=False), talk, False
    win.restart_bar = types.SimpleNamespace(show=lambda: None)
    row = win._value_combo_row("REVIEW_SENDS_S", "Review before sending", "",
                               [(0.0, "Off"), (2.0, "2 seconds"), (3.0, "3 seconds")], True)
    combo = row.findChild(QComboBox)
    assert combo.currentData() == 3.0                                   # the default: 3 seconds
    combo.setCurrentIndex(0)
    assert saved["REVIEW_SENDS_S"] == 0.0 and isinstance(saved["REVIEW_SENDS_S"], float)
    size_row = win._text_size_row()
    size_row.findChild(QComboBox).setCurrentIndex(2)
    assert applied == [1.15]                                            # applied live through the app
    early = win._early_start_row()
    toggle = early.findChildren(sw.ToggleSwitch)[0]
    assert toggle.isEnabled() and not toggle.isChecked()               # off by default
    toggle.setChecked(True)
    assert applied[-1] is True
    win.cfg = SkyfallConfig(USE_GPU=False, LIVE_CAPTIONS=False)
    off_row = win._early_start_row()
    assert off_row.findChildren(sw.ToggleSwitch)[0].isEnabled()       # never greyed out: it turns captions on


def test_overlay_options_are_passed_only_where_supported() -> None:
    def old(accent: str = "", position: str = "") -> None: ...

    def new(accent: str = "", marks_mode: str = "smart", text_scale: float = 1.0) -> None: ...

    assert main._supported(old, marks_mode="asked", text_scale=1.3) == {}
    assert main._supported(new, marks_mode="asked", text_scale=1.3) == {"marks_mode": "asked", "text_scale": 1.3}


def test_single_esc_goes_to_the_overlay_when_it_handles_esc() -> None:
    calls: list[bool] = []
    app = _app(busy=True)
    app.ui.escape_pressed = lambda busy: calls.append(busy) or True
    app._on_single_esc()
    assert calls == [True] and app.ui.cleared == 0                     # the overlay decides (review cancel)


def test_early_start_switch_is_never_greyed_out_and_turns_captions_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The switch used to be disabled whenever Live captions were off, so it could not be turned on."""
    QApplication.instance() or QApplication([])
    saved: list[dict[str, object]] = []
    monkeypatch.setattr(us, "save_settings", lambda d: saved.append(dict(d)))
    monkeypatch.setattr(us, "load_settings", lambda: {})

    class FakeApp:
        def __init__(self) -> None:
            self.calls: list[tuple[str, bool]] = []

        def set_early_start(self, on: bool) -> None:
            self.calls.append(("early", on))

        def set_live_captions(self, on: bool) -> None:
            self.calls.append(("captions", on))

        talk_button = "ctrl+shift+space"

    app = FakeApp()
    cfg = SkyfallConfig(USE_GPU=False, LIVE_CAPTIONS=False, EARLY_START=False)
    win = sw.SettingsWindow(cfg, on_restart=lambda: None, on_open_logs=lambda: None, talk_button=app)
    early, captions = win._early_switch, win._captions_switch
    assert early.isEnabled() and not early.isChecked() and not captions.isChecked()
    early.setChecked(True)                                       # the user turns it on
    assert app.calls == [("early", True)]
    assert captions.isChecked()                                  # it turned the captions on too
    captions.setChecked(False)                                   # captions off: early start goes with them
    assert app.calls[-1] == ("captions", False) and not early.isChecked()
