"""Claude-Skydive entry point.

    python main.py                      # overlay + hotkeys + voice (GPU if available)
    python main.py --cpu                # force the CPU pipeline
    python main.py --debug-frames       # save annotated screenshots under logs/
    python main.py --no-voice           # text command bar only
    python main.py --run "open notepad and type hello"   # one-shot, then exit

Hotkeys:  Ctrl+Shift+Space (hold) talk · Ctrl+Shift+Enter type · Esc Esc stop
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from concurrent.futures import Future
from typing import Any

# os_control must be imported first: it sets Per-Monitor-V2 DPI awareness
# before Qt, dxcam or anything else creates a window or queries the screen.
import os_control as osc


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Claude-Skydive desktop agent")
    ap.add_argument("--cpu", action="store_true", help="force USE_GPU=False")
    ap.add_argument("--debug-frames", action="store_true", help="save annotated frames (DEBUG_SAVE_FRAMES)")
    ap.add_argument("--no-voice", action="store_true", help="disable the microphone / Whisper")
    ap.add_argument("--run", metavar="COMMAND", help="run one command, then exit")
    ap.add_argument("--log-level", default=None, help="DEBUG, INFO, WARNING")
    return ap.parse_args()


def _setup_logging(level: str) -> None:
    from rich.logging import RichHandler  # noqa: PLC0415

    from telemetry import CONSOLE  # noqa: PLC0415

    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(message)s",
                        datefmt="%H:%M:%S",
                        handlers=[RichHandler(console=CONSOLE, show_path=False, rich_tracebacks=True,
                                              markup=False)])
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "comtypes", "faster_whisper", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class SkydiveApp:
    def __init__(self, cfg, app, args: argparse.Namespace) -> None:  # noqa: ANN001
        from agent import SkydiveAgent  # noqa: PLC0415
        from overlay import OverlayController  # noqa: PLC0415
        from perception import Perception  # noqa: PLC0415
        from telemetry import SessionLogger  # noqa: PLC0415
        from voice_input import VoiceCommandListener  # noqa: PLC0415

        self.cfg = cfg
        self.app = app
        self.args = args
        self.log = logging.getLogger("skydive.main")
        self.session = SessionLogger(cfg.LOG_DIR, cfg.KEEP_SESSIONS, cfg.DEBUG_SAVE_FRAMES)
        file_handler = logging.FileHandler(self.session.dir / "skydive.log", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(file_handler)

        self.perception = Perception(cfg)
        self.perception.start()

        self._busy = threading.Lock()
        self._task_thread: threading.Thread | None = None

        self.hotkeys = osc.GlobalHotkeys(
            voice_hotkey=cfg.HOTKEY_VOICE, text_hotkey=cfg.HOTKEY_TEXT, kill_window_ms=cfg.KILL_WINDOW_MS,
            on_voice_press=self._on_voice_press, on_voice_release=self._on_voice_release,
            on_text=self._on_text_hotkey, on_kill=self._on_kill, on_confirm=self._on_confirm_key)

        self.ui = OverlayController(
            accent=cfg.OVERLAY_ACCENT, position=cfg.OVERLAY_POSITION, autohide_s=cfg.OVERLAY_AUTOHIDE_SEC,
            on_command=self._on_text_command, on_stop=self._on_kill, on_quit=self.app.quit,
            on_open_logs=lambda: os.startfile(str(self.session.dir)),  # noqa: S606 - opens Explorer
            confirm_flag=self.hotkeys.confirm_pending)
        self.perception.ignore_hwnds.add(self.ui.window.hwnd)

        self.agent = SkydiveAgent(cfg, self.perception, self.ui, self.session)
        self.agent.warm_up()

        self.voice: VoiceCommandListener | None = None
        if not args.no_voice:
            self.voice = VoiceCommandListener(
                cfg, speculative_capture=self._speculative_capture, on_command=self._on_voice_command,
                on_state=self.ui.state, on_level=self.ui.level)
            self.voice.start()

        self.hotkeys.start()
        self._text_spec: Future | None = None

    # ------------------------------------------------------------ capture
    def _speculative_capture(self, hwnd: int | None = None) -> Any:
        try:
            return self.perception.observe(hwnd=hwnd)
        except Exception as exc:  # noqa: BLE001 - speculative: the task re-observes on failure
            self.log.debug("speculative capture failed: %s", exc)
            return None

    # ------------------------------------------------------------ hotkeys
    def _on_voice_press(self) -> None:
        if self._busy.locked() or self.voice is None:
            return
        self.voice.on_press()

    def _on_voice_release(self) -> None:
        if self.voice is not None:
            self.voice.on_release()

    def _on_text_hotkey(self) -> None:
        if self._busy.locked():
            return
        prev_fg = self.perception.target_window()
        # t = 0: capture while the user is still typing the command.
        fut: Future = Future()

        def _run() -> None:
            fut.set_result(self._speculative_capture(prev_fg))

        threading.Thread(target=_run, name="spec-capture", daemon=True).start()
        self._text_spec = fut
        self.ui.open_command_bar(prev_fg)

    def _on_kill(self) -> None:
        busy = self._busy.locked()
        self.agent.abort()
        if not busy:
            osc.ABORT_EVENT.clear()
        from telemetry import print_event  # noqa: PLC0415

        print_event("■ kill switch", style="bold red")

    def _on_confirm_key(self, allow: bool) -> None:
        self.ui.resolve_confirm(allow)

    # ------------------------------------------------------------ commands
    def _on_text_command(self, text: str) -> None:
        spec, self._text_spec = self._text_spec, None
        self.start_task(text, spec, {"source": "text"})

    def _on_voice_command(self, text: str, spec: Future, meta: dict) -> None:
        from telemetry import print_event  # noqa: PLC0415

        print_event(f"🎙  “{text}”  (STT {meta.get('stt_ms', 0):.0f} ms on {meta.get('stt_device')})",
                    style="bold")
        self.start_task(text, spec, {"source": "voice", **meta})

    def start_task(self, command: str, spec: Future | None, meta: dict) -> bool:
        if not self._busy.acquire(blocking=False):
            self.ui.state("error", {"message": "Busy - press Esc twice to stop the current task"})
            return False

        def _worker() -> None:
            try:
                obs = None
                if spec is not None:
                    try:
                        obs = spec.result(timeout=1.5)
                    except Exception:  # noqa: BLE001
                        obs = None
                if obs is not None and self.perception.is_stale(obs):
                    obs = None  # screen moved on while the user was talking/typing
                if obs is not None:
                    meta["speculative_capture"] = True
                self.agent.run_task(command, obs, meta)
            except Exception:
                self.log.exception("task failed")
            finally:
                self._busy.release()
                if self.args.run:
                    self.app.quit()

        self._task_thread = threading.Thread(target=_worker, name="agent-task", daemon=True)
        self._task_thread.start()
        return True

    # ------------------------------------------------------------ shutdown
    def shutdown(self) -> None:
        self.log.info("shutting down")
        self.agent.abort()
        self.hotkeys.stop()
        if self.voice is not None:
            self.voice.stop()
        if self._task_thread is not None:
            self._task_thread.join(timeout=3)
        self.perception.stop()
        self.agent.close()
        self.session.close()


def main() -> int:
    args = _parse_args()
    if not osc.IS_WINDOWS:
        print("Claude-Skydive drives the Windows desktop and only runs on Windows 10 2004+ / Windows 11.")
        return 2

    from config import load_config  # noqa: PLC0415

    overrides: dict[str, Any] = {}
    if args.cpu:
        overrides["USE_GPU"] = False
    if args.debug_frames:
        overrides["DEBUG_SAVE_FRAMES"] = True
    _setup_logging(args.log_level or os.environ.get("SKYDIVE_LOG_LEVEL", "INFO"))
    cfg = load_config(**overrides)

    from PySide6.QtCore import QTimer  # noqa: PLC0415
    from PySide6.QtWidgets import QApplication  # noqa: PLC0415

    from telemetry import print_banner, print_event  # noqa: PLC0415

    app = QApplication(sys.argv)
    app.setApplicationName("Claude-Skydive")
    app.setQuitOnLastWindowClosed(False)

    skydive = SkydiveApp(cfg, app, args)
    app.aboutToQuit.connect(skydive.shutdown)

    banner = cfg.summary()
    banner["dpi awareness"] = osc.DPI_MODE
    banner["monitors"] = " ".join(f"{m.rect.width}x{m.rect.height}@({m.rect.left},{m.rect.top})"
                                  + ("*" if m.primary else "") for m in osc.list_monitors())
    banner["vision ops"] = skydive.perception.ops.name
    banner["logs"] = str(skydive.session.dir)
    print_banner(banner)
    print_event("Hold Ctrl+Shift+Space and speak · Ctrl+Shift+Enter to type · Esc Esc to stop", style="bold")

    # Let Python handle Ctrl+C while Qt's event loop runs.
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    wake = QTimer()
    wake.timeout.connect(lambda: None)
    wake.start(200)

    if args.run:
        QTimer.singleShot(1200, lambda: skydive.start_task(args.run, None, {"source": "cli"}))
    else:
        skydive.ui.state("ready", {"message": "Skydive ready · hold Ctrl+Shift+Space"})

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
