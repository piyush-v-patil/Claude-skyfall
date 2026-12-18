"""Claude-Skyfall entry point.

    python main.py                      # overlay + hotkeys + voice (GPU if available)
    python main.py --cpu                # force the CPU pipeline
    python main.py --debug-frames       # save annotated screenshots under logs/
    python main.py --no-voice           # text command bar only
    python main.py --run "open notepad and type hello"   # one-shot, then exit

The desktop shortcut runs skyfall.pyw with pythonw.exe instead: same app, no console
window (output goes to logs/console.log). Settings live in the tray icon menu.

Hotkeys:  Ctrl+Shift+Space (hold) talk · Ctrl+Shift+Enter type · Esc Esc stop
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from concurrent.futures import Future
from typing import Any

# os_control must be imported first: it sets Per-Monitor-V2 DPI awareness
# before Qt, dxcam or anything else creates a window or queries the screen.
import os_control as osc


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Claude-Skyfall desktop agent")
    ap.add_argument("--cpu", action="store_true", help="force USE_GPU=False")
    ap.add_argument("--debug-frames", action="store_true", help="save annotated frames (DEBUG_SAVE_FRAMES)")
    ap.add_argument("--no-voice", action="store_true", help="disable the microphone / Whisper")
    ap.add_argument("--run", metavar="COMMAND", help="run one command, then exit")
    ap.add_argument("--log-level", default=None, help="DEBUG, INFO, WARNING")
    ap.add_argument("--wait-pid", type=int, default=0, help=argparse.SUPPRESS)  # used by Restart
    return ap.parse_args()


_INSTANCE_MUTEX = 0


def _wait_for_exit(pid: int, timeout_s: float = 20.0) -> None:
    import ctypes  # noqa: PLC0415

    synchronize = 0x00100000
    handle = ctypes.windll.kernel32.OpenProcess(synchronize, False, pid)
    if handle:
        ctypes.windll.kernel32.WaitForSingleObject(handle, int(timeout_s * 1000))
        ctypes.windll.kernel32.CloseHandle(handle)


def _claim_single_instance() -> bool:
    """One Skyfall per user session: a second launch just points at the tray icon."""
    import ctypes  # noqa: PLC0415

    global _INSTANCE_MUTEX
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    _INSTANCE_MUTEX = kernel32.CreateMutexW(None, False, "Local\\Claude-Skyfall-Instance")
    already_exists = 183
    if ctypes.get_last_error() == already_exists:
        ctypes.windll.user32.MessageBoxW(
            None, "Claude-Skyfall is already running.\n\nIts icon is in the system tray "
            "(click ^ next to the clock). Click it to open Settings.", "Claude-Skyfall", 0x40)
        return False
    return True


def _setup_logging(level: str) -> None:
    from rich.logging import RichHandler  # noqa: PLC0415

    from telemetry import CONSOLE  # noqa: PLC0415

    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(message)s",
                        datefmt="%H:%M:%S",
                        handlers=[RichHandler(console=CONSOLE, show_path=False, rich_tracebacks=True,
                                              markup=False)])
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "comtypes", "faster_whisper", "PIL",
                  "onnx_asr", "huggingface_hub", "phonemizer", "kokoro_onnx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _show_notice(ui: Any, text: str, kind: str = "info", speak: bool = False) -> None:
    """A brief message that never replaces a running task's card (the overlay's notice())."""
    notice = getattr(ui, "notice", None)
    if notice is not None:
        notice(text, kind, speak)
    else:                                           # no overlay to show it (tests, headless)
        ui.state("error" if kind == "error" else "idle", {"message": text})


def _toast_worth_it(ui: Any, elapsed_s: float) -> bool:
    """The reply is already on screen (and spoken): a Windows notification would be a third copy.
    It is for when the overlay can't show it (game mode) or you have probably looked away."""
    shows = getattr(ui, "shows_text", None)
    if shows is None or not shows():
        return True
    return elapsed_s >= LONG_TASK_TOAST_S


def _app_for_notes(spoken: str) -> str | None:
    """A spoken app name ("excel", "google chrome") -> the process name notes are filed under."""
    from quick_commands import APP_ALIASES, PROCESS_ALIASES  # noqa: PLC0415

    q = " ".join(spoken.lower().split())
    return PROCESS_ALIASES.get(q) or PROCESS_ALIASES.get(APP_ALIASES.get(q, q))


def lessons_command(app: Any, text: str) -> bool:
    """"Remember that in Excel the Save button is at the top" / "forget the notes for Excel"."""
    import lessons  # noqa: PLC0415
    from config import flag  # noqa: PLC0415

    store = lessons.shared()

    def known(cand: str) -> str | None:
        key = lessons.app_key(cand).replace(" ", "")
        return _app_for_notes(cand) or (key if key in store.apps() else None)

    teach = lessons.parse_teach(text, known)
    if teach is None:
        return False
    if not flag(app.cfg, "LESSONS_MEMORY"):
        _show_notice(app.ui, "Notes are turned off in Settings")
        return True
    if teach.kind == "forget":
        n = store.forget(teach.app) if teach.app else store.clear()
        _show_notice(app.ui, f"Forgot {n} note{'s' if n != 1 else ''}" if n else "No notes to forget")
        return True
    who = teach.app or (osc.foreground_process() if osc.IS_WINDOWS else "")
    if not who:
        _show_notice(app.ui, "Say which app: remember that in Excel ...", "error")
        return True
    _show_notice(app.ui, "Got it, I'll remember that" if store.add(who, teach.note, taught=True)
                 else "I already have that note")
    return True


class SkyfallApp:
    def __init__(self, cfg, app, args: argparse.Namespace) -> None:  # noqa: ANN001
        from agent import SkyfallAgent  # noqa: PLC0415
        from overlay import OverlayController  # noqa: PLC0415
        from perception import Perception  # noqa: PLC0415
        from telemetry import SessionLogger  # noqa: PLC0415
        from voice_input import VoiceCommandListener  # noqa: PLC0415

        self.cfg = cfg
        self.app = app
        self.args = args
        self.log = logging.getLogger("skyfall.main")
        self.session = SessionLogger(cfg.LOG_DIR, cfg.KEEP_SESSIONS, cfg.DEBUG_SAVE_FRAMES)
        file_handler = logging.FileHandler(self.session.dir / "skyfall.log", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(file_handler)

        self.perception = Perception(cfg)
        self.perception.start()

        self._busy = threading.Lock()
        self._lifecycle = threading.Lock()  # Reset cancellation before accepting the next command.
        self._pending_interrupt: tuple[str, dict] | None = None    # hands-free: the newest words win
        self._task_thread: threading.Thread | None = None
        self._task_token: object | None = None

        self.hotkeys = osc.GlobalHotkeys(
            voice_hotkey=cfg.HOTKEY_VOICE, text_hotkey=cfg.HOTKEY_TEXT, kill_window_ms=cfg.KILL_WINDOW_MS,
            on_voice_press=self._on_voice_press, on_voice_release=self._on_voice_release,
            on_text=self._on_text_hotkey, on_kill=self._on_kill, on_confirm=self._on_confirm_key)
        self._watch_single_esc()
        self._text_scale = float(cfg.TEXT_SCALE)

        self.ui = OverlayController(**_supported(OverlayController, marks_mode=cfg.MARKS_MODE,
                                                 text_scale=cfg.TEXT_SCALE),
            accent=cfg.OVERLAY_ACCENT, position=cfg.OVERLAY_POSITION, autohide_s=cfg.OVERLAY_AUTOHIDE_SEC,
            on_command=self._on_text_command, on_stop=self._on_kill, on_quit=self.app.quit,
            on_open_logs=self.open_logs,
            confirm_flag=self.hotkeys.confirm_pending, idle_handle=cfg.OVERLAY_IDLE_HANDLE,
            hint=_hint(cfg.HOTKEY_VOICE, cfg.HOTKEY_TEXT),
            on_settings=self.open_settings, on_update=lambda: self.check_for_updates(interactive=True),
            text_surfaces=cfg.TEXT_SURFACES,
            style=cfg.OVERLAY_STYLE)
        self._settings_window: Any = None

        from speech_output import Speaker  # noqa: PLC0415

        if cfg.USE_GPU and cfg.STT_ENGINE == "parakeet":
            from parakeet import prefer_cuda_runtime  # noqa: PLC0415

            prefer_cuda_runtime()
        self.speaker = Speaker(cfg.SPEAK_RESULTS, cfg.TTS_VOICE, cfg.TTS_SPEED, sounds=cfg.DONE_SOUND)
        self.speaker.preload()
        # Task finished or Skyfall needs the user: a Windows notification plus a short spoken line.
        self.ui.on_confirm_needed = self._announce_confirm
        self.perception.ignore_hwnds.add(self.ui.window.hwnd)
        # Persistent marks (guide mode, answers) re-find their element as the window scrolls or moves.
        set_rect_source = getattr(self.ui, "set_rect_source", None)
        rect_source = getattr(self.perception, "element_rect", None)
        if set_rect_source is not None and rect_source is not None:
            set_rect_source(rect_source)

        self.agent = SkyfallAgent(cfg, self.perception, self.ui, self.session)
        self.agent.warm_up()

        self.voice: VoiceCommandListener | None = None
        if cfg.ENABLE_VOICE:
            self.voice = VoiceCommandListener(
                cfg, speculative_capture=self._speculative_capture, on_command=self._on_voice_command,
                on_state=self._voice_state, on_level=self.ui.level, on_caption=self.ui.caption,
                sound_at=lambda: self.speaker.sound_at, is_speaking=lambda: self.speaker.speaking,
                on_barge_in=self.speaker.stop, on_speech_start=self._warm_up_for_command,
                speaking_since=lambda: self.speaker.started_at)
            self.voice.start()
            self.voice.transcriber.hints = self._speech_hints
            # What Skyfall says, so its own words coming back through the microphone aren't a command.
            self.speaker.on_say = self.voice.addressee.spoke
        if self.voice is not None:
            self.ui.add_voice_controls(self._voice_menu_state, on_hands_free=self.set_hands_free,
                                       on_conversation=self.toggle_conversation, on_mute=self.set_mic_muted)
        self._talk_spec = cfg.HOTKEY_VOICE
        self._wire_mic_switch(cfg.HOTKEY_VOICE)

        self._text_spec: Future | None = None

        # Instant commands: open/switch apps, windows, media, volume, web search with no AI.
        # The same app list lets Claude open apps and sites directly (open_app / open_url), no typing.
        self.quick = None
        if osc.IS_WINDOWS:
            from quick_commands import QuickCommands, WindowsActions  # noqa: PLC0415
            from user_settings import settings_dir  # noqa: PLC0415

            self.quick = QuickCommands(WindowsActions(), cache_file=settings_dir() / "start_apps.json")
            self.quick.start()
            self.agent.executor.opener = self.quick
            self.quick.set_vocab(self.cfg.SPEECH_VOCAB)

        # ---- integr: the local-model tier (inert unless switched on) and the control server (off by default)
        self.local_planner = None
        self.control = None
        self._start_integrations()

        self.ui.window.correction_submitted.connect(self._learn_correction)
        self.hotkeys.start()

        # A quiet update check shortly after start: the tray item says so if one is waiting.
        self._update_notified = False
        self._updating = False
        timer = threading.Timer(20.0, lambda: self.check_for_updates(interactive=False))
        timer.daemon = True          # never keeps a quitting Skyfall alive
        timer.start()

        # Game mode: watch for a full-screen game or video in front (cheap Win32 probe, 1 Hz).
        self._game_mode = False
        self._game_votes = 0
        self._game_since = 0.0
        self._gpu_released = False
        if cfg.GAME_MODE:
            from PySide6.QtCore import QTimer  # noqa: PLC0415

            self._game_timer = QTimer()
            self._game_timer.setInterval(1000)
            self._game_timer.timeout.connect(self._poll_game_mode)
            self._game_timer.start()

    # ------------------------------------------------------------ capture
    def _speculative_capture(self, hwnd: int | None = None) -> Any:
        try:
            return self.perception.observe(hwnd=hwnd)
        except Exception as exc:  # noqa: BLE001 - speculative: the task re-observes on failure
            self.log.debug("speculative capture failed: %s", exc)
            return None

    # ------------------------------------------------------------ hotkeys
    def _on_voice_press(self) -> None:
        self.speaker.stop()                 # the user is talking: Skyfall stops talking
        if self.voice is None:
            return
        if self._busy.locked() and not self._cancel_words_on():
            return                          # (with cancel words on, you can hold the key to say "stop")
        self.voice.on_press()

    def _on_voice_release(self, postroll: bool = True) -> None:
        if self.voice is not None:
            self.voice.on_release(postroll)

    def _warm_up_for_command(self) -> None:
        """You started talking (or typing): make sure the connection to Claude is ready to go."""
        keep_warm = getattr(self.agent, "keep_warm", None)
        if keep_warm is not None:
            try:
                keep_warm()
            except Exception:
                self.log.debug("keep_warm failed", exc_info=True)

    def _on_text_hotkey(self) -> None:
        self.speaker.stop()
        if self._busy.locked():
            # Typing while Skyfall works redirects it, like talking does. The task stops the moment the
            # bar opens (its keystrokes would otherwise land in the bar, which now has the focus); what
            # you type carries on as a follow-up in the same conversation, and an empty bar leaves it
            # stopped where it was, so "continue" picks it up.
            with self._lifecycle:
                if self._busy.locked():
                    self.agent.abort(reason="interrupt", task=self.agent.task_serial)
            self._text_spec = None
            window = getattr(self.ui, "window", None)
            if window is not None:
                window.bar_cancel_state = ("question", {"message": "Stopped so you can type. "
                                                                  "Say or type \u201ccontinue\u201d to carry on."})
            self.ui.open_command_bar(self.perception.target_window())
            return
        prev_fg = self.perception.target_window()
        threading.Thread(target=self._warm_up_for_command, name="keep-warm", daemon=True).start()
        # Look at the screen while the command is typed; a stale look is discarded when the task starts.
        fut: Future = Future()

        def _run() -> None:
            fut.set_result(self._speculative_capture(prev_fg))

        threading.Thread(target=_run, name="spec-capture", daemon=True).start()
        self._text_spec = fut
        self.ui.open_command_bar(prev_fg)

    def _on_kill(self) -> None:
        self.speaker.stop()
        if self.voice is not None:
            self.voice.cancel()
        with self._lifecycle:
            self.agent.abort()
            if not self._busy.locked():
                osc.ABORT_EVENT.clear()
        from telemetry import print_event  # noqa: PLC0415

        print_event("■ kill switch", style="bold red")

    def _on_confirm_key(self, allow: bool) -> None:
        self.ui.resolve_confirm(allow)

    # ------------------------------------------------------------ commands
    def _learn_correction(self, original: str, edited: str) -> None:
        if self.quick is None or not self.cfg.QUICK_COMMANDS:
            return
        try:
            if self.quick.learn(original, edited) and self._settings_window is not None:
                self._settings_window.refresh_local()
        except (OSError, ValueError):
            self.log.warning("Could not save the app correction")

    def _on_text_command(self, text: str) -> None:
        spec, self._text_spec = self._text_spec, None
        if self._ui_command(text):
            return
        if self._busy.locked():
            self._interrupt_with(text, {"source": "text"})
            return
        self._run_text_command(text, spec, {"source": "text"})

    def _run_text_command(self, text: str, spec: Future | None, meta: dict) -> None:
        self._new_command(text)
        if self._try_quick(text, "text"):
            return
        self.start_task(text, spec, meta)

    # --------------------------------------------------- on-screen marks
    def _ui_command(self, text: str) -> bool:
        """"Clear the marks", "make the text bigger": Skyfall's own on-screen controls, done at once."""
        from quick_commands import next_text_scale, ui_command  # noqa: PLC0415

        if lessons_command(self, text):
            return True
        found = ui_command(text)
        if found is None:
            return False
        kind, step = found
        if kind == "clear_marks":
            self._clear_marks()
            _show_notice(self.ui, "Cleared")
            return True
        self.set_text_scale(next_text_scale(self._text_scale, step))
        return True

    def set_text_scale(self, scale: float) -> None:
        """Size of the top bar and mark text, now and after restarts (voice command or Settings)."""
        from user_settings import save_settings  # noqa: PLC0415

        self._text_scale = max(0.75, min(2.0, float(scale)))
        save_settings({"TEXT_SCALE": self._text_scale})
        apply = getattr(self.ui, "set_text_scale", None)
        if apply is not None:
            try:
                apply(self._text_scale)
            except Exception:
                self.log.debug("set_text_scale failed", exc_info=True)
        _show_notice(self.ui, f"Text size {round(self._text_scale * 100)}%"
                     + ("" if apply is not None else " (after a restart)"))

    def _clear_marks(self) -> None:
        clear = getattr(self.ui, "clear_marks", None)
        if clear is not None:
            try:
                clear()
            except Exception:
                self.log.debug("clear_marks failed", exc_info=True)

    def _marks_visible(self) -> bool:
        shown = getattr(self.ui, "marks_shown", None)
        try:
            return bool(shown()) if shown is not None else False
        except Exception:  # noqa: BLE001 - a missing overlay feature just means no marks
            return False

    def _new_command(self, text: str) -> None:
        """A new command starts from a clean screen: the marks of the last answer or guide go, unless you
        are following a guide ("next", "what's next"), when Skyfall needs them until it looks again."""
        from quick_commands import is_guide_followup  # noqa: PLC0415

        if not is_guide_followup(text):
            self._clear_marks()

    def _watch_single_esc(self) -> None:
        """One Esc with marks on screen and no task running clears them. Esc is never swallowed (the app in
        front still gets it), and Esc twice is still the kill switch."""
        hk = self.hotkeys
        register = getattr(hk, "_register_esc", None)
        queue = getattr(hk, "_queue", None)
        if register is None or queue is None:
            return

        def on_esc() -> None:
            register()
            queue.put(self._on_single_esc)      # runs on the dispatcher thread, never in the keyboard hook

        hk._register_esc = on_esc  # noqa: SLF001

    def _on_single_esc(self) -> None:
        """One Esc: cancels a pending send review, or clears pinned marks when no task is running."""
        escape = getattr(self.ui, "escape_pressed", None)
        if escape is not None:
            try:
                escape(busy=self._busy.locked())
            except Exception:
                self.log.debug("escape_pressed failed", exc_info=True)
            return
        if not self._busy.locked() and self._marks_visible():
            self._clear_marks()

    def set_marks_mode(self, mode: str) -> None:
        """On-screen marks: smart | asked | off, now and after restarts (Settings)."""
        from user_settings import save_settings  # noqa: PLC0415

        save_settings({"MARKS_MODE": mode})
        apply = getattr(self.ui, "set_marks_mode", None)
        if apply is not None:
            apply(mode)

    def set_early_start(self, on: bool) -> None:
        """Start acting at a pause while you're still talking (Settings). Applies at once.

        It reads the live captions, so turning it on turns them on too."""
        from user_settings import save_settings  # noqa: PLC0415

        changes: dict[str, bool] = {"EARLY_START": bool(on)}
        if on:
            changes["LIVE_CAPTIONS"] = True
        if self.voice is not None:
            if on:
                self.voice.set_captions(True)
            self.voice.early_start = bool(on) and self.voice.captions_enabled
        save_settings(changes)

    def set_live_captions(self, on: bool) -> None:
        """Live captions on or off (Settings). Applies at once; early start needs them, so it goes off too."""
        from user_settings import save_settings  # noqa: PLC0415

        changes: dict[str, bool] = {"LIVE_CAPTIONS": bool(on)}
        if not on:
            changes["EARLY_START"] = False
        if self.voice is not None:
            self.voice.set_captions(on)
        save_settings(changes)

    def _on_voice_command(self, text: str, spec: Future | None, meta: dict) -> None:
        from telemetry import print_event  # noqa: PLC0415

        print_event(f"🎙  “{text}”  (STT {meta.get('stt_ms', 0):.0f} ms on {meta.get('stt_device')})"
                    + ("  [early]" if meta.get("early") else ""), style="bold")
        if self._voice_stop(text, meta):
            return
        if self._ui_command(text):
            return
        if (self._busy.locked() and not meta.get("interrupting") and not meta.get("hands_free")
                and self._cancel_words_on()):
            self._interrupt_with(text, meta)        # you held the talk key while it worked: a correction
            return
        if meta.get("early_followup") and self._busy.locked() and not meta.get("interrupting"):
            # You kept talking after Skyfall had already started on the first part: the whole sentence
            # goes in as a follow-up that adjusts or replaces what it started.
            self._interrupt_with(text, meta)
            return
        if meta.get("hands_free") and self._busy.locked() and not meta.get("interrupting"):
            # Talking to Skyfall while it works stops the task and carries on with your new words, but only
            # when it was clearly for Skyfall (the wake word, or an open conversation) and echo cancellation
            # is running: without it, a video or call the task opened could be heard as you. Otherwise the
            # talk key or Esc Esc are the way in.
            voice = self.voice
            if meta.get("addressed") in ("wake", "session") and voice is not None and voice.echo_ready():
                self._interrupt_with(text, meta)
            else:
                self.log.debug("hands-free words while working ignored (addressed by %s)", meta.get("addressed"))
            return
        text, meta = self._fix_heard_names(text, meta)
        self._new_command(text)
        if self._try_quick(text, "voice"):
            return
        self.start_task(text, spec, {"source": "voice", **meta})

    def _speech_hints(self) -> list[str]:
        """A few app names for the Whisper prompt: the ones in open windows first, then shortest Start-menu names."""
        if self.quick is None:
            return []
        with self.quick._lock:                           # noqa: SLF001
            names = [a.name for a in self.quick.apps]
        return sorted((n for n in names if len(n) <= 24 and len(n.split()) <= 3), key=len)[:25]

    def _fix_heard_names(self, text: str, meta: dict) -> tuple[str, dict]:
        """Misheard app names ("open crow") are corrected before anything runs; Claude is told what was heard."""
        from config import flag  # noqa: PLC0415

        if self.quick is None or not flag(self.cfg, "FUZZY_APP_NAMES") or not self.cfg.QUICK_COMMANDS:
            return text, meta
        try:
            fix = self.quick.fix_names(text)
        except Exception:
            self.log.exception("name correction failed")
            return text, meta
        if not fix.changed:
            return text, meta
        self.log.info("heard %r, understood %r", text, fix.text)
        from telemetry import print_event  # noqa: PLC0415

        print_event(f"✎  “{fix.original}” → “{fix.text}”", style="dim")
        return fix.text, {**meta, "heard_as": fix.original}

    # ----------------------------------------------------- stop words and corrections
    def _cancel_words_on(self) -> bool:
        from config import flag  # noqa: PLC0415

        return bool(flag(self.cfg, "SPEECH_CANCEL_WORDS"))

    def _voice_stop(self, text: str, meta: dict) -> bool:
        """A bare "stop" / "cancel" / "never mind" / "wait": while a task runs it cancels the task; it is
        not a new command for Claude. While Skyfall is only talking, it stops the talking. Anything else
        said while a task runs is a correction (see _on_voice_command and _interrupt_with)."""
        from turn_taking import is_stop_phrase  # noqa: PLC0415

        if not self._cancel_words_on() or meta.get("interrupting") or not is_stop_phrase(text):
            return False
        with self._lifecycle:
            self._pending_interrupt = None      # a correction said just before "stop" is dropped too
        if self._busy.locked():
            self.speaker.stop()
            with self._lifecycle:
                if self._busy.locked():
                    self.agent.abort(reason="stop", task=self.agent.task_serial)
            self.log.info("task cancelled by voice (%r)", text)
            return True
        if self.speaker.speaking:
            self.speaker.stop()                 # it was only talking: it stops, nothing else happens
        else:
            self.log.info("%r heard with nothing to stop; not sent to Claude", text)
        return True                             # a bare stop word is never a paid command ("stop the music" is not one)

    # ------------------------------------------------------------ hands-free
    def set_hands_free(self, on: bool) -> None:
        """Hands-free listening on/off, now and after restarts (Settings / tray)."""
        from user_settings import save_settings  # noqa: PLC0415

        if self.voice is not None:
            self.voice.set_hands_free(on)
        save_settings({"HANDS_FREE": bool(on)})

    def _voice_menu_state(self) -> tuple[bool, bool, bool]:
        """(hands-free on, conversation open, muted), for the tray menu."""
        v = self.voice
        if v is None:
            return False, False, False
        return bool(v.hands_free), bool(v.addressee.session_open), bool(v.addressee.muted)

    def set_conversation(self, on: bool) -> None:
        """Open or close a conversation session: everything said is a command until it is closed,
        muted, or idle (like Skydive's session). Not saved: each session is opened on purpose."""
        if self.voice is not None:
            self.voice.set_conversation(on)
            _show_notice(self.ui, "Conversation on - just talk" if on else "Conversation ended")   # never covers a task

    def toggle_conversation(self) -> bool:
        """For a hotkey or tray item. Returns whether a session is now open."""
        on = self.voice is not None and not self.voice.addressee.session_open
        self.set_conversation(on)
        return on

    def set_mic_muted(self, on: bool) -> None:
        """Mute hands-free listening (the talk key still works)."""
        if self.voice is not None:
            self.voice.set_muted(on)

    def _interrupt_with(self, text: str, meta: dict) -> None:
        """Hands-free: you spoke while Skyfall was working. Stop that task and carry on with what you
        just said, in the same conversation (Claude sees it as a follow-up that adjusts the task).
        Said twice quickly: one stop, and the newest words win."""
        with self._lifecycle:
            already = self._pending_interrupt is not None
            self._pending_interrupt = (text, meta)
            task = self.agent.task_serial
        if already:
            return                              # the stop in progress will run these newer words

        def run() -> None:
            self.speaker.stop()
            with self._lifecycle:
                if self._busy.locked():         # it may have just finished on its own
                    self.agent.abort(reason="interrupt", task=task)
            thread = self._task_thread
            if thread is not None:
                thread.join(timeout=10)
            deadline = time.monotonic() + 3.0
            while self._busy.locked() and time.monotonic() < deadline:
                time.sleep(0.02)                # the worker releases it right after the thread ends
            with self._lifecycle:
                if not self._busy.locked():
                    osc.ABORT_EVENT.clear()
                pending, self._pending_interrupt = self._pending_interrupt, None
            if pending is not None:
                said, said_meta = pending
                if said_meta.get("source") == "text":
                    self._run_text_command(said, None, {**said_meta, "interrupting": True})
                else:
                    self._on_voice_command(said, None, {"hands_free": True, **said_meta, "interrupting": True})

        threading.Thread(target=run, name="interrupt", daemon=True).start()

    def _open_followup_after(self, status: str, wait_s: float = 30.0) -> None:
        """After an answer (done) or a question, you can reply without the wake word for a short while.
        Never after a task was stopped, paused, interrupted or failed: then nothing is waiting for an
        answer, and ordinary talk must not become a command. The window starts once Skyfall has finished
        speaking (you can't reply before it has asked), and the top bar says it is listening."""
        voice = getattr(self, "voice", None)
        if voice is None or status not in ("done", "needs_user"):
            return

        def run() -> None:
            deadline = time.monotonic() + wait_s
            while self.speaker.speaking and time.monotonic() < deadline:
                time.sleep(0.05)
            voice.open_followup()
            ui = getattr(self, "ui", None)
            if ui is not None and getattr(voice, "listening_hands_free", False):
                ui.followup_open(float(self.cfg.HANDS_FREE_FOLLOWUP_S))

        threading.Thread(target=run, name="follow-up", daemon=True).start()

    def _say_on_it_later(self, token: object) -> threading.Timer:
        """Hands-free: if Claude is still working 1.2 s in and nothing has been said, say "On it." """
        def fire() -> None:
            if self._task_token is token and self._busy.locked() and not self.speaker.speaking:
                self.speaker.say("On it.")

        timer = threading.Timer(ON_IT_AFTER_S, fire)
        timer.daemon = True
        timer.start()
        return timer

    def start_task(self, command: str, spec: Future | None, meta: dict) -> bool:
        self.speaker.stop()
        with self._lifecycle:
            accepted = self._busy.acquire(blocking=False)
        if not accepted:
            _show_notice(self.ui, "Busy - press Esc twice to stop the current task", "error")
            return False
        token = object()
        self._task_token = token
        on_it = (self._say_on_it_later(token)
                 if meta.get("hands_free") and self.cfg.SPEAK_RESULTS else None)

        def _worker() -> None:
            status = "error"
            try:
                obs = None
                if spec is not None:
                    try:
                        obs = spec.result(timeout=1.5)
                    except Exception:  # noqa: BLE001
                        obs = None
                outcome = self.agent.run_task(command, obs, meta)
                status = outcome.status
                if outcome.status == "done" and self.quick is not None and self.cfg.QUICK_COMMANDS:
                    self.quick.remember(command)
                self._announce_outcome(outcome.status, outcome.message, command, outcome.wall_ms / 1000.0)
            except Exception:
                self.log.exception("task failed")
            finally:
                if on_it is not None:
                    on_it.cancel()
                self._task_token = None
                self._open_followup_after(status)    # hands-free: a reply can follow without the wake word
                with self._lifecycle:
                    osc.ABORT_EVENT.clear()
                    self._busy.release()
                if self.args.run:
                    self.app.quit()

        self._task_thread = threading.Thread(target=_worker, name="agent-task", daemon=True)
        self._task_thread.start()
        return True

    # ------------------------------------------------------ instant commands
    def _try_quick(self, text: str, source: str) -> bool:
        """Everyday commands done on the PC at once, without Claude. False: let Claude handle it."""
        if self.quick is None or not self.cfg.QUICK_COMMANDS or self._busy.locked():
            return False
        try:
            from quick_commands import REPEAT, normalise  # noqa: PLC0415

            repeat = normalise(text) in REPEAT
            if repeat:
                recent = self.quick.recent
                if not recent:
                    _show_notice(self.ui, "No recent command to repeat.", "error", speak=True)
                    return True
                text, previous = recent[0]
                if previous is None:
                    self.ui.call_soon(lambda: self.ui.window.review_command(text))
                    return True
            plan = self.quick.local_plan(text, source == "voice")
            if repeat and plan != previous:
                self.ui.call_soon(lambda: self.ui.window.review_command(text))
                return True
            if plan is None and source == "voice":
                suggested = self.quick.suggestion(text)
                if suggested:
                    self.ui.call_soon(lambda: self.ui.window.review_command(suggested, text))
                    return True
            if plan and plan.kind == "missing":
                _show_notice(self.ui, f"Check these names in Local commands: {plan.target}", "error", speak=True)
                return True
        except Exception:
            self.log.exception("instant command check failed")
            if self._is_personal(text):
                # Your own shortcuts and corrections stay on this PC: never hand them to Claude.
                _show_notice(self.ui, "Could not check the local command. Please try again.", "error", speak=True)
                return True
            return False                        # anything else: Claude handles it as usual
        if plan is None:
            if self._try_open_then(text, source):
                return True
            planner = getattr(self, "local_planner", None)       # optional small local model (integr)
            if planner is not None and planner.eligible(text):
                return self._start_local_plan(text, source, planner)
            return False
        target = self.perception.target_window()
        self.speaker.stop()

        def run() -> None:
            t0 = time.perf_counter()
            try:
                label = self.quick.run(plan, target)
            except Exception:
                self.log.exception("instant command failed: %s", plan.kind)
                label = None
            ms = (time.perf_counter() - t0) * 1000
            self.session.event("quick_command", action=plan.kind, command=text, ok=label is not None, ms=round(ms, 1))
            if label is None:
                if plan.personal or repeat:
                    _show_notice(self.ui, "Could not finish the local command. Check the open apps.", "error",
                                 speak=True)
                    return
                self.start_task(text, None, {"source": source, "quick_fallback": plan.kind})
                return
            self.agent.note_finished(text, "done")
            self.quick.remember(text, plan)
            self._open_followup_after("done")
            self.ui.state("done", {"message": label, "command": text, "voice": source == "voice"})
            self.speaker.say("", sound="done")

        threading.Thread(target=run, name="quick-command", daemon=True).start()
        return True

    # ---------------------------------------------- integr: local model tier and control server
    def _start_integrations(self) -> None:
        import config as config_mod  # noqa: PLC0415

        cfg = self.cfg
        if self.quick is not None:
            from local_model import LocalPlanner  # noqa: PLC0415

            self.local_planner = LocalPlanner(lambda name: config_mod.flag(cfg, name), self.quick.match)
            self.local_planner.start()                # a background check, only if it is switched on
        if config_mod.flag(cfg, "CONTROL_SERVER"):
            self._start_control_server()

    def apply_setting(self, field: str, value: Any) -> None:
        """Called by Settings > Advanced after a switch changes (the value is already live in config)."""
        if field != "CONTROL_SERVER":
            return
        if not value:
            server, self.control = self.control, None
            if server is not None:
                threading.Thread(target=server.stop, name="control-stop", daemon=True).start()
                self.log.info("control server stopped")
        elif self.control is None:
            self._start_control_server()

    def _start_control_server(self) -> None:
        import config as config_mod  # noqa: PLC0415
        from control_server import TOKENS, AppBridge, ControlServer  # noqa: PLC0415

        cfg = self.cfg

        def dry_run() -> bool:
            return bool(config_mod.flag(cfg, "CONTROL_SERVER_DRY_RUN"))

        def on_event(kind: str, data: dict) -> None:           # tool names and outcomes only, never a body
            self.session.event(kind, **data)

        server_ref: list[ControlServer] = []
        bridge = AppBridge(agent=self.agent, perception=self.perception, ui=self.ui, session=self.session,
                           busy=self._busy, lifecycle=self._lifecycle, dry_run=dry_run,
                           port=lambda: server_ref[0].port if server_ref else cfg.CONTROL_SERVER_PORT)
        server = ControlServer(bridge, TOKENS, cfg.CONTROL_SERVER_PORT, dry_run, on_event)
        server_ref.append(server)
        try:
            server.start()
        except OSError as exc:
            self.log.warning("control server could not start: %s", exc)
            _show_notice(self.ui, f"Control server could not start (port {cfg.CONTROL_SERVER_PORT} in use?)",
                         "error")
            return
        self.control = server
        self.log.info("control server on (%s)", "dry run" if dry_run() else "can operate the PC")

    def _start_local_plan(self, text: str, source: str, planner: Any) -> bool:
        """Ask the small local model about a short command, off the UI thread (it can take up to 1.5 s). It acts
        only when it is sure and the target exists; otherwise Claude gets the command as usual."""
        target = self.perception.target_window()
        self.speaker.stop()

        def run() -> None:
            t0 = time.perf_counter()
            try:
                plan = planner.plan(text)
            except Exception:
                self.log.exception("local model failed")
                plan = None
            ms = (time.perf_counter() - t0) * 1000
            self.session.event("local_model", action=plan.kind if plan else "fallthrough", command=text,
                               ok=plan is not None, ms=round(ms, 1))
            if plan is None:
                self.start_task(text, None, {"source": source, "local_model": "fallthrough"})
                return
            try:
                label = self.quick.run(plan, target)
            except Exception:
                self.log.exception("local model action failed: %s", plan.kind)
                label = None
            if label is None:
                self.start_task(text, None, {"source": source, "quick_fallback": plan.kind})
                return
            self.agent.note_finished(text, "done")
            self._open_followup_after("done")
            self.ui.state("done", {"message": label, "command": text, "voice": source == "voice"})
            self.speaker.say("", sound="done")

        threading.Thread(target=run, name="local-model-command", daemon=True).start()
        return True

    def _is_personal(self, text: str) -> bool:
        """Is this one of the user's own shortcuts or learned corrections?"""
        try:
            from quick_commands import normalise, parse  # noqa: PLC0415

            if normalise(text) in self.quick.shortcuts:
                return True
            spoken = parse(text)
            return bool(spoken and spoken.kind == "open" and spoken.target in self.quick.corrections)
        except Exception:  # noqa: BLE001 - when in doubt, keep it local
            return True

    def _try_open_then(self, text: str, source: str) -> bool:
        """"open Spotify and play focus music": open Spotify here at once, and let Claude do the rest
        while it starts. Saves Claude a whole look-and-act round just to open the app."""
        try:
            split = self.quick.match_open_then(text)
        except Exception:
            self.log.exception("instant command check failed")
            return False                        # Claude does the whole command instead
        if split is None:
            return False
        plan, _rest = split
        self.speaker.stop()

        def run() -> None:
            before = osc.front_signature()
            try:
                label = self.quick.run(plan)
            except Exception:
                self.log.exception("instant open failed: %s", plan.kind)
                label = None
            meta: dict = {"source": source}
            if label is not None:
                meta.update(done_already=label, quick_prefix=plan.kind)
                # Let a starting app come up before Claude's first look (a switch is instant).
                deadline = time.monotonic() + (0.0 if plan.kind == "focus" else 4.0)
                while time.monotonic() < deadline and osc.front_signature() == before:
                    time.sleep(0.03)
            self.session.event("quick_command", action=f"{plan.kind}+claude", command=text, ok=label is not None)
            self.start_task(text, None, meta)

        threading.Thread(target=run, name="quick-open", daemon=True).start()
        return True

    # ------------------------------------------------------ notifications
    def _voice_state(self, name: str, info: dict) -> None:
        """What the voice listener reports. While a task runs, its errors ("Command too long") are notices:
        they must not replace the task's card."""
        if name == "error" and self._busy.locked() and info.get("message"):
            _show_notice(self.ui, str(info["message"]), "error")
            return
        self.ui.state(name, info)

    def _announce_outcome(self, status: str, message: str, command: str = "", elapsed_s: float = 0.0) -> None:
        """When a task ends: say it and, when the overlay can't show it, a Windows notification."""
        if status == "paused":
            # You moved the mouse: you know why it stopped, so just a soft chime (no voice, no toast).
            self.speaker.say("", sound="attention")
            return
        kind = OUTCOME_KIND.get(status)
        if kind is None or not message:
            return
        self.speaker.say(message, sound={"done": "done", "question": "attention"}.get(kind, "error"))
        if self.cfg.NOTIFY_TOASTS and _toast_worth_it(self.ui, elapsed_s):
            # A bare "Done." says nothing in a notification: show which command finished instead.
            bare = message.strip().rstrip(".!").lower() in ("done", "ok", "all done")
            body = f"\u201c{command.strip()}\u201d" if bare and command.strip() else message
            self.ui.notify(TOAST_TITLES[kind], body, kind)

    def _announce_confirm(self, title: str, detail: str) -> None:
        """Skyfall is waiting for Allow / Deny on a risky action."""
        self.speaker.say(f"{title} Press Enter to allow, or Escape to deny.", sound="attention")
        if self.cfg.NOTIFY_TOASTS:
            self.ui.notify("Skyfall needs your OK", f"{title} {detail}\nEnter allows, Esc denies.", "confirm")

    # -------------------------------------------------------- talk button
    def _wire_mic_switch(self, spec: str) -> None:
        if self.voice is None:
            return
        uses_switch = osc.parse_talk_binding(spec)[0] == "micswitch"
        # The switch itself adds the wait for silence, so no extra post-roll on release.
        self.voice.recorder.on_switch = (
            (lambda on: self._on_voice_press() if on else self._on_voice_release(postroll=False))
            if uses_switch else None)

    def set_talk_button(self, spec: str) -> str:
        """Use ``spec`` as the talk trigger from now on (saved; no restart). Returns its label."""
        from user_settings import save_settings  # noqa: PLC0415

        osc.parse_talk_binding(spec)                  # raises ValueError for unusable keys
        self.hotkeys.set_voice_hotkey(spec)
        self._wire_mic_switch(spec)
        self._talk_spec = spec
        save_settings({"HOTKEY_VOICE": spec})
        hint = _hint(spec, self.cfg.HOTKEY_TEXT)
        self.ui.call_soon(lambda: setattr(self.ui.window, "hint", hint))
        self.log.info("talk button set to %s", spec)
        return osc.talk_binding_label(spec)

    def detect_talk_button(self, timeout_s: float = 10.0) -> dict:
        """Wait for the user to press their push-to-talk button: a key, a mouse button or a mic switch."""
        from concurrent.futures import TimeoutError as FutureTimeout  # noqa: PLC0415

        found: Future = Future()

        def report(spec: str | None) -> None:
            if not found.done():
                found.set_result(spec)

        recorder = self.voice.recorder if self.voice is not None else None
        previous = recorder.on_switch if recorder is not None else None
        if recorder is not None:
            recorder.on_switch = lambda on: report("micswitch") if on else None
        self.hotkeys.capture_next(report)
        try:
            spec = found.result(timeout=timeout_s)
        except FutureTimeout:
            spec = None
        finally:
            self.hotkeys.cancel_capture()
            if recorder is not None:
                recorder.on_switch = previous
        if spec is None:
            return {"spec": None, "error": "No button press was detected."}
        try:
            osc.parse_talk_binding(spec)
        except ValueError as exc:
            return {"spec": None, "error": str(exc)}
        return {"spec": spec, "label": osc.talk_binding_label(spec)}

    @property
    def talk_button(self) -> str:
        return self._talk_spec

    # ------------------------------------------------------------ updates
    def check_for_updates(self, interactive: bool) -> None:
        """Check GitHub in the background; with ``interactive``, report and offer to install."""
        if self._updating:
            return

        def _work() -> None:
            import updater  # noqa: PLC0415

            result = updater.check()
            self.ui.call_soon(lambda: self._update_checked(result, interactive))

        threading.Thread(target=_work, name="update-check", daemon=True).start()

    def _update_checked(self, result: Any, interactive: bool) -> None:
        self.ui.mark_update_available(result.available)
        if not interactive:
            if result.available and not self._update_notified:
                self._update_notified = True
                self.ui.tray.showMessage("Claude-Skyfall", "An update is available. Right-click the tray "
                                         "icon and choose Update available to install it.")
            return
        from PySide6.QtWidgets import QMessageBox  # noqa: PLC0415

        from settings_window import STYLE  # noqa: PLC0415

        box = QMessageBox()
        box.setWindowTitle("Claude-Skyfall updates")
        box.setWindowIcon(self.ui.tray.icon())
        box.setStyleSheet(STYLE + "QMessageBox QLabel { min-width: 340px; padding: 4px 2px; }")
        box.setText(result.summary)
        if result.error or not result.available:
            if result.error:
                box.setInformativeText("You can still update by running the install command again.")
            box.setStandardButtons(QMessageBox.StandardButton.Ok)
            box.exec()
            return
        if self._busy.locked():
            box.setInformativeText("Finish or stop the current task first, then update.")
            box.setStandardButtons(QMessageBox.StandardButton.Ok)
            box.exec()
            return
        box.setInformativeText("Skyfall will close, update in a small window, and open again when it is done. "
                               "Your settings and sign-in are kept.")
        update_btn = box.addButton("Update now", QMessageBox.ButtonRole.AcceptRole)
        update_btn.setProperty("kind", "primary")
        update_btn.style().unpolish(update_btn)
        update_btn.style().polish(update_btn)
        box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(update_btn)
        box.exec()
        if box.clickedButton() is not update_btn:
            return
        import updater  # noqa: PLC0415

        try:
            updater.start_update(os.getpid())
        except Exception as exc:  # noqa: BLE001
            self.log.warning("could not start the updater: %s", exc)
            QMessageBox.warning(None, "Claude-Skyfall", f"Couldn't start the update: {exc}")
            return
        self._updating = True
        self.log.info("updating: quitting so the installer can replace files")
        self.app.quit()

    # ---------------------------------------------------------- game mode
    def _poll_game_mode(self) -> None:
        ignore = {self.ui.window.hwnd}
        if self._settings_window is not None:
            ignore.add(int(self._settings_window.winId()))
        # A running task may open full-screen windows itself: that is not a game.
        full = not self._busy.locked() and osc.fullscreen_app_in_front(ignore)
        self._game_votes = max(-2, min(2, self._game_votes + (1 if full else -1)))
        if not self._game_mode and self._game_votes >= 2:
            self._game_mode, self._game_since = True, time.monotonic()
            self.log.info("game mode on: a full-screen app is in front")
            self.ui.window.set_suppressed(True)
        elif self._game_mode and self._game_votes <= -2:
            self._game_mode = False
            self.log.info("game mode off")
            self.ui.window.set_suppressed(False)
            if self._gpu_released:
                self._gpu_released = False
                if self.voice is not None:
                    threading.Thread(target=self.voice.transcriber.restore_gpu, name="gpu-restore",
                                     daemon=True).start()
        elif self._game_mode and not self._gpu_released and time.monotonic() - self._game_since > GAME_GPU_RELEASE_S:
            # Still gaming after a while: give the game our GPU memory.
            self._gpu_released = True
            def _release() -> None:
                if self.voice is not None:
                    self.voice.transcriber.release_gpu()
                self.perception.trim_gpu()
            threading.Thread(target=_release, name="gpu-release", daemon=True).start()

    # ------------------------------------------------------------ shutdown
    def open_settings(self) -> None:
        from settings_window import SettingsWindow  # noqa: PLC0415 - only when asked for

        if self._settings_window is None:
            self._settings_window = SettingsWindow(
                self.cfg, on_restart=self.restart, on_open_logs=self.open_logs,
                icon=self.ui.tray.icon(),
                speech_status=self.voice.transcriber.status if self.voice is not None else None,
                on_mic_test=self.voice.test_microphone if self.voice is not None else None,
                speaker=self.speaker, talk_button=self, quick=self.quick)
        win = self._settings_window
        win.show()
        win.raise_()
        win.activateWindow()

    def open_logs(self) -> None:
        os.startfile(str(self.session.dir.parent))  # noqa: S606 - opens Explorer

    def restart(self) -> None:
        """Start a fresh, console-less Skyfall (it waits for this one to exit), then quit."""
        import subprocess  # noqa: PLC0415

        from user_settings import CREATE_NO_WINDOW, gui_command  # noqa: PLC0415

        cmd = [*gui_command(), "--wait-pid", str(os.getpid())]
        subprocess.Popen(cmd, creationflags=CREATE_NO_WINDOW, close_fds=True)  # noqa: S603 - fixed argv
        self.app.quit()

    def shutdown(self) -> None:
        self.log.info("shutting down")
        self.speaker.close()
        self.hotkeys.stop()
        if self.voice is not None:
            self.voice.stop()
        control = getattr(self, "control", None)
        if control is not None:
            control.stop()                  # no new requests while Skyfall quits
        self.agent.abort()
        if self._task_thread is not None:
            self._task_thread.join(timeout=3)
        close_ui = getattr(self.ui, "close", None)
        if close_ui is not None:
            close_ui()                      # the marks' window hooks, timers and lookup thread
        self.perception.stop()
        self.agent.close()
        self.session.close()


ON_IT_AFTER_S = 1.2          # hands-free: say "On it." if a task is still going this long after it started

LONG_TASK_TOAST_S = 45.0          # after this long you have probably looked away: notify even if the overlay shows it
OUTCOME_KIND = {"done": "done", "needs_user": "question", "limit": "question", "impossible": "failed",
                "refusal": "failed", "error": "error"}             # "stopped": you did that, so no notice
TOAST_TITLES = {"done": "Done", "question": "Skyfall needs your answer", "failed": "Skyfall couldn't do that",
                "error": "Something went wrong"}
GAME_GPU_RELEASE_S = 20.0   # full-screen this long -> move the speech model to system RAM


def _supported(cls: Any, **kwargs: Any) -> dict[str, Any]:
    """The keyword arguments ``cls`` accepts (newer overlay options are passed only where they exist)."""
    import inspect  # noqa: PLC0415

    try:
        params = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        return {}
    return {k: v for k, v in kwargs.items() if k in params}


def _hint(voice: str, text: str) -> str:
    """Hover hint on the resting handle. Generic on purpose: the user may have several shortcuts."""
    return "Push to talk  \u00b7  click to type"


def _key_label(hotkey: str) -> str:
    """'ctrl+shift+space' -> 'Ctrl+Shift+Space'."""
    return "+".join(part.strip().capitalize() for part in hotkey.split("+"))


def main() -> int:
    args = _parse_args()
    if not osc.IS_WINDOWS:
        print("Claude-Skyfall drives the Windows desktop and only runs on Windows 10 2004+ / Windows 11.")
        return 2

    if args.wait_pid:
        _wait_for_exit(args.wait_pid)
    if not _claim_single_instance():
        return 0

    from config import load_config  # noqa: PLC0415

    overrides: dict[str, Any] = {}
    if args.cpu:
        overrides["USE_GPU"] = False
    if args.no_voice:
        overrides["ENABLE_VOICE"] = False
    if args.debug_frames:
        overrides["DEBUG_SAVE_FRAMES"] = True
    _setup_logging(args.log_level or os.environ.get("SKYFALL_LOG_LEVEL", "INFO"))
    cfg = load_config(**overrides)

    from PySide6.QtCore import QTimer  # noqa: PLC0415
    from PySide6.QtWidgets import QApplication  # noqa: PLC0415

    from telemetry import print_banner, print_event  # noqa: PLC0415

    app = QApplication(sys.argv)
    app.setApplicationName("Claude-Skyfall")
    app.setQuitOnLastWindowClosed(False)

    # Not connected to Claude yet: ask once, in a window, before starting the agent.
    from user_settings import credential_status  # noqa: PLC0415

    if credential_status() is None:
        from PySide6.QtGui import QIcon  # noqa: PLC0415

        from overlay import make_tray_icon_pixmap  # noqa: PLC0415
        from settings_window import SignInDialog  # noqa: PLC0415

        if not SignInDialog(icon=QIcon(make_tray_icon_pixmap())).exec():
            print("Not connected to Claude - exiting.")
            return 0

    skyfall = SkyfallApp(cfg, app, args)
    app.aboutToQuit.connect(skyfall.shutdown)

    banner = cfg.summary()
    banner["dpi awareness"] = osc.DPI_MODE
    banner["monitors"] = " ".join(f"{m.rect.width}x{m.rect.height}@({m.rect.left},{m.rect.top})"
                                  + ("*" if m.primary else "") for m in osc.list_monitors())
    banner["vision ops"] = skyfall.perception.ops.name
    banner["logs"] = str(skyfall.session.dir)
    print_banner(banner)
    print_event(f"Push to talk: {osc.talk_binding_label(cfg.HOTKEY_VOICE)} · "
                f"{_key_label(cfg.HOTKEY_TEXT)} to type · Esc Esc to stop", style="bold")

    # Let Python handle Ctrl+C while Qt's event loop runs.
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    wake = QTimer()
    wake.timeout.connect(lambda: None)
    wake.start(200)

    if args.run:
        QTimer.singleShot(1200, lambda: skyfall.start_task(args.run, None, {"source": "cli"}))
    else:
        skyfall.ui.state("ready", {"message": "Skyfall ready · push to talk"})

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
