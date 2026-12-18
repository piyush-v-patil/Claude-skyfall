"""Settings window (opened from the tray icon) and the "Connect to Claude" dialog.

Both follow the overlay's look: near-black surfaces, hairline borders, one accent.
Every change is saved to settings.json immediately; options that the running
agent has already loaded show a "Restart to apply" bar.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from collections.abc import Callable
from typing import Any, ClassVar

from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QIcon, QPainter
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import user_settings as us

ACCENT = "#FF8A4C"

STYLE = """
QWidget#root, QDialog { background: #0E0E11; }
QLabel { color: #F0F0F3; }
QFrame#sidebar { background: #151519; border-right: 1px solid #26262D; }
QLabel[role="brand"] { color: #FFA16B; font-weight: 700; font-size: 15pt; }
QPushButton[kind="nav"] { text-align: left; background: transparent; border: none;
    padding: 11px 13px; border-radius: 9px; color: #B8B8C4; font-size: 10pt; }
QPushButton[kind="nav"]:hover { background: #212127; color: white; }
QPushButton[kind="nav"]:checked { background: #35251E; color: #FFAA79; font-weight: 600; }
QPushButton[kind="nav"]:focus { border: 1px solid #85563F; }
QLabel[role="keys"] { color: #D7D7DF; background: #24242B; padding: 5px 9px; border-radius: 6px; }

QLabel[role="title"] { font-size: 17pt; font-weight: 600; }
QLabel[role="sub"] { color: #A3A3B1; }
QLabel[role="section"] { color: #A3A3B1; font-size: 8pt; font-weight: 600; letter-spacing: 1px; }
QLabel[role="name"] { font-size: 10pt; }
QLabel[role="desc"] { color: #A3A3B1; font-size: 8.5pt; }
QLabel[role="status-ok"] { color: #34D399; }
QLabel[role="status-bad"] { color: #FBBF24; }
QFrame#card { background: #16161A; border: 1px solid rgba(255,255,255,0.07); border-radius: 14px; }
QFrame#sep { background: rgba(255,255,255,0.06); max-height: 1px; min-height: 1px; border: none; }
QFrame#restartBar { background: rgba(255,138,76,0.10); border: 1px solid rgba(255,138,76,0.35);
                    border-radius: 12px; }
QPushButton { color: #E8E8EE; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.10);
              border-radius: 15px; padding: 6px 16px; font-size: 9.5pt; }
QPushButton:hover { background: rgba(255,255,255,0.12); }
QPushButton:disabled { color: #5A5A66; }
QPushButton[kind="primary"] { background: #F0F0F3; color: #111114; border: 1px solid #F0F0F3; font-weight: 600; }
QPushButton[kind="primary"]:hover { background: #FFFFFF; border-color: #FFFFFF; }
QPushButton[kind="link"] { background: transparent; border: none; color: #A3A3B1; padding: 6px 8px; }
QPushButton[kind="link"]:hover { color: #F0F0F3; }
QComboBox, QSpinBox, QLineEdit, QPlainTextEdit {
              color: #F0F0F3; background: #1D1D22; border: 1px solid rgba(255,255,255,0.10);
              border-radius: 8px; padding: 5px 10px; min-height: 20px; font-size: 9.5pt; }
QComboBox:hover, QSpinBox:hover, QLineEdit:focus { border-color: rgba(255,255,255,0.22); }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView { background: #1D1D22; color: #F0F0F3; border: 1px solid rgba(255,255,255,0.10);
              selection-background-color: rgba(255,138,76,0.35); outline: none; }
QSpinBox::up-button, QSpinBox::down-button { width: 0; border: none; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 0; }
QScrollBar::handle:vertical { background: rgba(255,255,255,0.14); border-radius: 3px; min-height: 30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


def _font() -> QFont:
    f = QFont()
    f.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Inter", "Arial"])
    f.setPointSizeF(9.5)
    return f


def _dark_title_bar(widget: QWidget) -> None:
    """Ask DWM for a dark title bar (Windows 10 20H1+ / 11)."""
    if sys.platform != "win32":
        return
    try:
        value = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(int(widget.winId()), 20, ctypes.byref(value),
                                                   ctypes.sizeof(value))
    except OSError:
        pass


def _label(text: str, role: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setProperty("role", role)
    lbl.setWordWrap(role in ("desc", "sub"))
    return lbl


def _button(text: str, kind: str = "") -> QPushButton:
    b = QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def describe_mic_test(result: dict) -> str:
    """Plain-language verdict for the Settings microphone test."""
    text = (result.get("text") or "").strip()
    lines = [f"Heard: \u201c{text}\u201d" if text else "Heard nothing."]
    level = float(result.get("level", 0.0))
    if level < 0.01:
        lines.append("Almost no sound reached Skyfall. Check the Microphone choice above, or that the mic "
                     "isn't muted in Windows.")
    elif level < 0.05:
        lines.append("Your voice is quiet. Move closer, or raise the microphone level in Windows Sound settings.")
    elif level > 0.95:
        lines.append("Your voice is so loud it distorts. Lower the microphone level in Windows Sound settings.")
    if result.get("dropped"):
        lines.append(f"Windows dropped {result['dropped']} piece(s) of audio while recording.")
    device = str(result.get("device", ""))
    if "parakeet" in device:
        hardware = "GPU" if device.startswith("cuda") else "CPU"
        lines.append(f"NVIDIA Parakeet TDT V2 on {hardware}")
    elif device.startswith("cpu"):
        lines.append("Using the smaller CPU speech model. Turn on GPU acceleration for better accuracy.")
    return "\n".join(lines)


class ToggleSwitch(QAbstractButton):
    """An animated on/off switch."""

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pos = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"knob", self)
        self._anim.setDuration(160)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(42, 24)

    def _get_knob(self) -> float:
        return self._pos

    def _set_knob(self, v: float) -> None:
        self._pos = v
        self.update()

    knob = Property(float, _get_knob, _set_knob)

    def _animate(self, on: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def paintEvent(self, _event) -> None:  # noqa: ANN001, N802 - Qt override
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(1, 2, 40, 22)
        off, on = QColor(255, 255, 255, 30), QColor(ACCENT)
        t = self._pos
        track = QColor(int(off.red() + (on.red() - off.red()) * t), int(off.green() + (on.green() - off.green()) * t),
                       int(off.blue() + (on.blue() - off.blue()) * t), int(off.alpha() + (255 - off.alpha()) * t))
        if not self.isEnabled():
            track.setAlpha(60)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(r, 11, 11)
        p.setBrush(QColor(255, 255, 255) if self.isEnabled() else QColor(140, 140, 150))
        p.drawEllipse(QPointF(r.left() + 11 + t * 18, r.center().y()), 8, 8)
        p.end()


# ----------------------------------------------------------------------------- sign-in dialog
class SignInDialog(QDialog):
    """Connect Skyfall to Claude: browser sign-in (default) or an API key."""

    _progress = Signal(str)
    _finished = Signal(bool, str)

    def __init__(self, parent: QWidget | None = None, icon: QIcon | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Connect Claude-Skyfall")
        if icon is not None:
            self.setWindowIcon(icon)
        self.setFont(_font())
        self.setStyleSheet(STYLE)
        self.setMinimumWidth(460)
        self._proc: Any = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 26, 28, 22)
        lay.setSpacing(10)
        lay.addWidget(_label("Connect to Claude", "title"))
        lay.addWidget(_label("Skyfall needs a Claude Console account (platform.claude.com), billed per use. "
                             "Claude.ai and Claude Code subscriptions can't be used by other apps.", "sub"))
        lay.addSpacing(8)

        self.btn_browser = _button("Sign in with browser", "primary")
        self.btn_key = _button("Use an API key")
        row = QHBoxLayout()
        row.addWidget(self.btn_browser)
        row.addWidget(self.btn_key)
        row.addStretch(1)
        lay.addLayout(row)

        self.key_row = QWidget()
        kr = QHBoxLayout(self.key_row)
        kr.setContentsMargins(0, 4, 0, 0)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("sk-ant-...")
        self.btn_save_key = _button("Save", "primary")
        kr.addWidget(self.key_edit, 1)
        kr.addWidget(self.btn_save_key)
        self.key_row.hide()
        lay.addWidget(self.key_row)

        self.status = _label("", "desc")
        lay.addWidget(self.status)
        lay.addWidget(_label("Using Claude Code too? If it says its /login is expiring, run /login there first, "
                             "or it may switch to this sign-in and bill your Claude Code use to it.", "desc"))
        lay.addSpacing(4)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.btn_close = _button("Not now", "link")
        bottom.addWidget(self.btn_close)
        lay.addLayout(bottom)

        self.btn_browser.clicked.connect(self._browser)
        self.btn_key.clicked.connect(self._show_key)
        self.btn_save_key.clicked.connect(self._save_key)
        self.key_edit.returnPressed.connect(self._save_key)
        self.btn_close.clicked.connect(self.reject)
        self._progress.connect(self.status.setText)
        self._finished.connect(self._done)
        self._poll = QTimer(self)
        self._poll.setInterval(500)
        self._poll.timeout.connect(self._check_login)

    def showEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().showEvent(event)
        _dark_title_bar(self)

    def _busy(self, busy: bool) -> None:
        self.btn_browser.setEnabled(not busy)
        self.btn_key.setEnabled(not busy)

    def _show_key(self) -> None:
        self.key_row.show()
        self.key_edit.setFocus()
        self.status.setText("Create a key at platform.claude.com/settings/keys. It is saved to your "
                            "Windows user account, never to a file.")

    def _save_key(self) -> None:
        key = self.key_edit.text().strip()
        if not key.startswith("sk-ant-"):
            self.status.setText("That doesn't look like an Anthropic API key (it starts with sk-ant-).")
            return
        us.save_api_key(key)
        self.key_edit.clear()
        self.accept()

    def _browser(self) -> None:
        self._busy(True)
        self.status.setText("Getting ready...")

        def work() -> None:
            try:
                ant = us.find_ant()
                if not ant:
                    self._progress.emit("Downloading the sign-in tool (one time)...")
                    ant = us.install_ant()
                self._proc = us.start_browser_login(ant)
                self._progress.emit("Finish signing in in your browser, then come back here.")
            except Exception as exc:  # noqa: BLE001 - shown to the user
                self._finished.emit(False, f"Couldn't start the browser sign-in: {exc}")

        threading.Thread(target=work, name="sign-in", daemon=True).start()
        self._poll.start()

    def _check_login(self) -> None:
        proc = self._proc
        if proc is None or proc.poll() is None:
            return
        self._poll.stop()
        out = (proc.stdout.read() if proc.stdout else "") or ""
        self._proc = None
        if us.credential_status():
            self._finished.emit(True, "")
        else:
            last = out.strip().splitlines()[-1] if out.strip() else "sign-in was not completed"
            self._finished.emit(False, f"Not connected yet: {last}")

    def _done(self, ok: bool, message: str) -> None:
        self._busy(False)
        if ok:
            self.accept()
        else:
            self._poll.stop()
            self.status.setText(message)

    def reject(self) -> None:
        self._poll.stop()
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
        super().reject()


# ----------------------------------------------------------------------------- settings window
class SettingsWindow(QWidget):
    """Tray -> Settings. `cfg` is the configuration the running app loaded."""

    POSITIONS = (("bottom_center", "Bottom center"), ("top_center", "Top center"), ("bottom_right", "Bottom right"))

    def __init__(self, cfg: Any, on_restart: Callable[[], None], on_open_logs: Callable[[], None],
                 icon: QIcon | None = None, on_mic_test: Callable[[], dict] | None = None,
                 speaker: Any = None, talk_button: Any = None, quick: Any = None,
                 speech_status: Callable[[], str] | None = None) -> None:
        super().__init__(None)
        self.cfg = cfg
        self._speaker = speaker
        self._quick = quick
        self._talk = talk_button           # the app: detect_talk_button / set_talk_button / talk_button
        self._on_mic_test = on_mic_test
        self._speech_status = speech_status
        self._mic_audio: Any = None
        self._on_restart = on_restart
        self._icon = icon
        self.setObjectName("root")
        self.setWindowTitle("Claude-Skyfall Settings")
        if icon is not None:
            self.setWindowIcon(icon)
        self.setFont(_font())
        self.setStyleSheet(STYLE)
        self.resize(826, 664)
        self.setMinimumSize(706, 430)
        self._pending = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        split = QHBoxLayout()
        split.setSpacing(0)
        outer.addLayout(split, 1)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(184)
        split.addWidget(sidebar)
        nav = QVBoxLayout(sidebar)
        nav.setContentsMargins(14, 26, 14, 22)
        nav.setSpacing(5)
        nav.addWidget(_label("  Skyfall", "brand"))
        nav.addSpacing(22)
        self.pages = QStackedWidget()
        split.addWidget(self.pages, 1)
        self.navigation = []
        general = self._page(nav, "General", "Account, startup and keyboard shortcuts")
        voice = self._page(nav, "Voice & audio", "Choose how Skyfall hears your commands.")
        performance = self._page(nav, "Performance", "Manage GPU use and task limits.")
        appearance = self._page(nav, "Appearance", "Choose where Skyfall appears on your desktop.")
        safety = self._page(nav, "Safety & logs", "Control confirmations and local diagnostics.")
        advanced = self._page(nav, "Advanced", "Speed, accuracy and safety options. Each one can be switched off.")
        self._build_advanced(advanced)
        if quick is not None:
            self._local_page(nav)
        self.navigation[0].setChecked(True)
        nav.addStretch()
        auto = _label("  Saved automatically", "sub")
        nav.addWidget(auto)
        if quick is not None:
            self.pages.currentChanged.connect(lambda i: auto.setVisible(i != self.pages.count() - 1))

        # Connection
        self.account_status = QLabel()
        self.account_btn = _button("Sign in...")
        self.account_btn.clicked.connect(self._sign_in)
        general.addWidget(self._section("CONNECTION", [
            self._row("Claude account", "", self._wrap(self.account_status, self.account_btn))]))
        self._refresh_account()

        # Input & safety
        voice.addWidget(self._section("INPUT", [
            self._toggle_row("ENABLE_VOICE", "Voice input", "Talk to Skyfall. Off: type commands only.", True),
            self._talk_button_row(),
            self._combo_row("AUDIO_INPUT_DEVICE", "Microphone", "Which microphone Skyfall listens to.",
                            [("", "Windows default"), *((n, n) for n in self._microphones())]),
            self._combo_row("STT_ENGINE", "Speech recognition",
                            "Parakeet uses GPU or CPU. Compact runs on CPU.",
                            [("parakeet", "Parakeet (2.4 GB)"),
                             ("parakeet-int8", "Parakeet compact (630 MB)"),
                             ("whisper", "Whisper (GPU or CPU)")]),
            self._toggle_row("WEB_ANSWERS", "Answer questions directly",
                             "Questions are answered and spoken without opening a browser. Current things like the "
                             "weather use a web search (about 1 cent each).", True),
            self._location_row(),
            self._toggle_row("QUICK_COMMANDS", "Instant commands",
                             "Open or switch apps, close windows, pause music, change the volume and search the "
                             "web straight away, without waiting for Claude. Anything else still goes to Claude.",
                             True),
            self._live_captions_row(),
            self._mic_test_row(),
            self._vocab_row(),
        ]))
        voice.addWidget(self._section("HANDS-FREE", [*self._hands_free_rows(), self._early_start_row()]))
        voice.addWidget(self._section("BACKGROUND AUDIO", [
            self._toggle_row("ECHO_CANCEL", "Echo cancellation",
                             "Remove your PC's own sound from the microphone, so you can talk over "
                             "videos and music.", True),
            self._combo_row("AUDIO_DUCK_MODE", "While you talk",
                            "Automatic mutes PC sound only if echo cancellation isn't available.",
                            [("auto", "Automatic"), ("mute", "Mute PC sound"), ("lower", "Lower PC sound"),
                             ("off", "Leave it")]),
            self._toggle_row("WHISPER_VAD", "Filter background sound",
                             "Ignore music, videos and noise around your voice.", True),
        ]))
        safety.addWidget(self._section("CONFIRMATIONS", [
            self._toggle_row("CONFIRM_DESTRUCTIVE", "Ask before risky actions",
                             "Confirm deletes, closing unsaved windows and similar actions. Paying, "
                             "signing out and cancelling always ask, whatever this says.", True),
            self._toggle_row("MOUSE_TAKEOVER", "Pause when you move the mouse",
                             "Your hand always wins: moving the mouse during a task pauses it at once. "
                             "Say \u201ccontinue\u201d to pick up where it left off.", True),
            self._value_combo_row("REVIEW_SENDS_S", "Review before sending",
                                  "Before Skyfall clicks Send, Post, Reply or Submit, a card by the button counts "
                                  "down. Press Esc or move the mouse to stop it.",
                                  [(0.0, "Off"), (2.0, "2 seconds"), (3.0, "3 seconds"), (5.0, "5 seconds")], True),
        ]))

        # Speaking
        voice.addWidget(self._section("SPEAKING", self._speaking_rows()))

        # Performance
        self.speech_label = _label("", "keys")
        self.navigation[2].clicked.connect(self._refresh_speech)
        refresh = _button("Refresh", "link")
        refresh.clicked.connect(self._refresh_speech)
        performance.addWidget(self._section("CURRENT SESSION", [
            self._row("Speech model", "", self._wrap(self.speech_label, refresh)),
            self._row("Screen processing", "", _label(cfg.GPU_NAME or "GPU" if cfg.USE_GPU else "CPU", "keys")),
        ]))
        performance.addWidget(self._section("HARDWARE", [
            self._toggle_row("USE_GPU", "GPU acceleration",
                             "Prefer your NVIDIA GPU for vision and speech when available.", True,
                             value=self._saved_gpu()),
            self._toggle_row("GAME_MODE", "Game mode",
                             "While a full-screen game or video is in front, hide Skyfall and free its GPU "
                             "memory. Hotkeys keep working.", True),
        ]))
        performance.addWidget(self._section("SPEED", [
            self._toggle_row("STREAM_ACTIONS", "Act while Claude is still writing",
                             "Run each step the moment Claude has written it, instead of waiting for the "
                             "whole plan. Faster; turn off only to troubleshoot.", True),
            self._combo_row("ACTION_SPEED", "Action speed",
                            "Deliberate: a short pause before each click, easy to follow. Fast: no pauses "
                            "between steps.",
                            [("fast", "Fast"), ("balanced", "Balanced"), ("deliberate", "Deliberate")]),
        ]))

        # Appearance
        combo = QComboBox()
        for key, text in self.POSITIONS:
            combo.addItem(text, key)
        combo.setCurrentIndex(max(0, [k for k, _ in self.POSITIONS].index(cfg.OVERLAY_POSITION)
                                  if cfg.OVERLAY_POSITION in dict(self.POSITIONS) else 0))
        combo.currentIndexChanged.connect(lambda _i: self._save("OVERLAY_POSITION", combo.currentData(), True))
        preview = QFrame()
        preview.setObjectName("card")
        preview.setFixedHeight(184)
        desktop = QVBoxLayout(preview)
        desktop.setContentsMargins(14, 14, 14, 14)
        capsule = QLabel("  ●   Skyfall   ")
        capsule.setStyleSheet("background:#30231D; color:#FFAC79; border:1px solid #7C4930;"
                              "border-radius:15px; font-weight:600;")
        capsule.setFixedSize(104, 32)
        capsule.setAlignment(Qt.AlignmentFlag.AlignCenter)
        desktop.addWidget(capsule)

        def position_preview() -> None:
            position = combo.currentData()
            align = Qt.AlignmentFlag
            horizontal = align.AlignRight if position == "bottom_right" else align.AlignHCenter
            vertical = align.AlignTop if position == "top_center" else align.AlignBottom
            desktop.setAlignment(capsule, horizontal | vertical)

        combo.currentIndexChanged.connect(position_preview)
        position_preview()
        appearance.addWidget(preview)
        appearance.addWidget(self._section("OVERLAY", [
            self._row("Position", "Where the capsule appears on screen.", combo),
            self._combo_row("OVERLAY_STYLE", "Style", "How Skyfall looks while it listens, works and answers.",
                            [("refined", "Refined"), ("glow", "Glow ring"), ("edge", "Screen-edge glow"),
                             ("island", "Top island"), ("swarm", "Swarm"), ("orb", "Orb")]),
            self._combo_row("TEXT_SURFACES", "Where text appears",
                            "Your words and Skyfall's replies in a bar at the top, and marks right where Skyfall "
                            "acts or points. Or everything in the capsule. Applies after a restart.",
                            [("split", "Top bar and marks"), ("capsule", "Everything in the capsule")]),
            self._value_combo_row("MARKS_MODE", "On-screen marks",
                                  "Skyfall highlights the spot it acts on, and adds a few words only when they say "
                                  "something the top bar doesn't. Ask \u201cshow me where\u2026\u201d and it "
                                  "points instead of clicking. Say \u201cclear the marks\u201d or press Esc twice to "
                                  "remove them.",
                                  [("smart", "Smart"), ("asked", "Only when I ask"), ("off", "Off")],
                                  getattr(self._talk, "set_marks_mode", None) is None,
                                  on_change=getattr(self._talk, "set_marks_mode", None)),
            self._text_size_row(),
            self._toggle_row("OVERLAY_IDLE_HANDLE", "Resting handle",
                             "A slim handle stays at the screen edge while idle. Hover for hotkeys, click to type.",
                             True),
        ]))

        # Limits
        performance.addWidget(self._section("TASK LIMITS", [
            self._spin_row("MAX_TURNS", "Steps per task", "Stop a task after this many screen updates.",
                           5, 100, ""),
            self._spin_row("MAX_TASK_SECONDS", "Time per task", "Stop a task that runs longer than this.",
                           30, 1800, " s"),
        ]))

        # System
        startup = ToggleSwitch(us.start_with_windows())
        startup.toggled.connect(us.set_start_with_windows)
        logs = _button("Open logs")
        logs.clicked.connect(on_open_logs)
        general.addWidget(self._section("STARTUP", [
            self._row("Start with Windows", "Launch Skyfall in the background when you sign in.", startup),
        ]))
        general.addWidget(self._section("KEYBOARD SHORTCUTS", [
            self._row("Hold to talk", "", _label(self._keys(cfg.HOTKEY_VOICE), "keys")),
            self._row("Type a command", "", _label(self._keys(cfg.HOTKEY_TEXT), "keys")),
            self._row("Stop task", "Press twice in quick succession.", _label("Esc   Esc", "keys")),
        ]))
        safety.addWidget(self._section("DIAGNOSTICS", [
            self._toggle_row("SHARE_WINDOW_CONTEXT", "Share open windows and web address",
                             "Tell Claude which other windows are open (their titles) and the address of the page "
                             "you're on, so it can switch to the right one. Off: only the screenshot.", True),
            self._toggle_row("DEBUG_SAVE_FRAMES", "Save debug screenshots",
                             "Keep an annotated screenshot of every step in the logs folder.", True),
            self._row("Logs", "Per-session timings and traces (last 5 sessions).", logs),
        ]))
        for page in (general, voice, performance, appearance, safety):
            page.addStretch(1)

        # Restart bar
        self.restart_bar = QFrame()
        self.restart_bar.setObjectName("restartBar")
        rb = QHBoxLayout(self.restart_bar)
        rb.setContentsMargins(16, 10, 10, 10)
        rb.addWidget(_label("Restart Skyfall to apply your changes.", "name"), 1)
        btn = _button("Restart now", "primary")
        btn.clicked.connect(self._on_restart)
        rb.addWidget(btn)
        self.restart_bar.hide()
        wrap = QWidget()
        wrap.setObjectName("root")
        wl = QVBoxLayout(wrap)
        wl.setContentsMargins(20, 0, 20, 16)
        wl.addWidget(self.restart_bar)
        outer.addWidget(wrap)

    # --------------------------------------------------------------- helpers
    def _page(self, nav: QVBoxLayout, title: str, description: str) -> QVBoxLayout:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("root")
        scroll.setWidget(body)
        index = self.pages.addWidget(scroll)
        button = _button(title.replace("&", "&&"), "nav")
        button.setCheckable(True)
        button.setAutoExclusive(True)
        button.clicked.connect(lambda: self.pages.setCurrentIndex(index))
        self.navigation.append(button)
        nav.addWidget(button)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(26, 24, 26, 20)
        layout.setSpacing(6)
        layout.addWidget(_label(title, "title"))
        layout.addWidget(_label(description, "sub"))
        return layout

    @staticmethod
    def _keys(hotkey: str) -> str:
        return "+".join(p.strip().capitalize() for p in hotkey.split("+"))

    def _saved_gpu(self) -> bool:
        # Show what the user chose, not the CPU fallback the hardware check may have applied.
        return bool(us.load_settings().get("USE_GPU", True))

    def showEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().showEvent(event)
        _dark_title_bar(self)
        self._refresh_account()
        self._refresh_speech()
        self.refresh_local()

    def _local_page(self, nav: QVBoxLayout) -> None:
        page = self._page(nav, "Local commands", "Requires Instant commands. Changes apply when you save.")
        self.navigation[-1].clicked.connect(self.refresh_local)
        self.groups = QPlainTextEdit()
        self.aliases = QPlainTextEdit()
        for edit, title, hint, example in (
            (self.groups, "App shortcuts", "One phrase per line. Use up to ten Start menu names.",
             "start work = chrome, spotify"),
            (self.aliases, "Voice corrections",
             "Edit a spoken app launch to teach Skyfall. Delete a line to forget it.",
             "glob = claude"),
        ):
            page.addWidget(_label(title, "name"))
            page.addWidget(_label(hint, "desc"))
            edit.setPlaceholderText(example)
            edit.setFixedHeight(86)
            page.addWidget(edit)
        self.local_status = _label("", "desc")
        self.local_status.setTextFormat(Qt.TextFormat.PlainText)
        save = _button("Save commands", "primary")
        save.clicked.connect(self._save_local)
        row = QHBoxLayout()
        row.addWidget(self.local_status, 1)
        row.addWidget(save)
        page.addLayout(row)
        page.addSpacing(10)
        page.addWidget(_label("Recent commands", "name"))
        page.addWidget(_label('Say “do that again” to repeat the latest command. This list clears on exit.', "desc"))
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        self.history.setPlaceholderText("No commands yet")
        self.history.setFixedHeight(90)
        page.addWidget(self.history)
        clear = _button("Clear recent commands")
        clear.clicked.connect(self._clear_recent)
        page.addWidget(clear)
        page.addStretch()
        self.refresh_local()

    def refresh_local(self) -> None:
        if self._quick is None:
            return
        for edit, value in ((self.groups, self._quick.shortcut_text()), (self.aliases, self._quick.correction_text())):
            if not edit.document().isModified():
                edit.setPlainText(value)
        self.history.setPlainText("\n".join(text for text, _ in self._quick.recent))

    def _clear_recent(self) -> None:
        self._quick.clear_recent()
        self.refresh_local()

    def _save_local(self) -> None:
        try:
            self._quick.configure(self.groups.toPlainText(), self.aliases.toPlainText(), save=True)
        except (ValueError, OSError) as exc:
            self.local_status.setText(str(exc))
            return
        self.local_status.setText("Saved on this PC.")
        for edit in (self.groups, self.aliases):
            edit.document().setModified(False)
        self.refresh_local()

    def _refresh_speech(self) -> None:
        self.speech_label.setText(self._speech_status() if self._speech_status else "Voice off")

    def _section(self, title: str, rows: list[QWidget]) -> QWidget:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 14, 0, 0)
        v.setSpacing(8)
        v.addWidget(_label(title, "section"))
        card = QFrame()
        card.setObjectName("card")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(18, 6, 18, 6)
        cv.setSpacing(0)
        for i, row in enumerate(rows):
            if i:
                sep = QFrame()
                sep.setObjectName("sep")
                cv.addWidget(sep)
            cv.addWidget(row)
        v.addWidget(card)
        return box

    def _row(self, name: str, desc: str, control: QWidget) -> QWidget:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 10, 0, 10)
        h.setSpacing(16)
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(_label(name, "name"))
        if desc:
            text.addWidget(_label(desc, "desc"))
        h.addLayout(text, 1)
        h.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)
        return row

    def _wrap(self, *widgets: QWidget) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(12)
        for x in widgets:
            h.addWidget(x)
        return w

    def _toggle_row(self, field: str, name: str, desc: str, restart: bool, value: bool | None = None) -> QWidget:
        sw = ToggleSwitch(bool(getattr(self.cfg, field)) if value is None else value)
        sw.toggled.connect(lambda on: self._save(field, bool(on), restart))
        return self._row(name, desc, sw)

    @staticmethod
    def _microphones() -> list[str]:
        try:
            from voice_input import list_input_devices  # noqa: PLC0415 - imports sounddevice

            return list_input_devices()
        except Exception:  # noqa: BLE001
            return []

    def _value_combo_row(self, field: str, name: str, desc: str, options: list[tuple[Any, str]], restart: bool,
                         on_change: Callable[[Any], None] | None = None) -> QWidget:
        """A choice whose saved value is a number (or other non-text value), stored as that type."""
        combo = QComboBox()
        current = getattr(self.cfg, field)
        values = [v for v, _ in options]
        if current not in values:
            options = [*options, (current, str(current))]
            values.append(current)
        for value, text in options:
            combo.addItem(text, value)
        combo.setCurrentIndex(values.index(current))
        combo.setMaximumWidth(220)

        def changed(_i: int) -> None:
            value = combo.currentData()
            if on_change is not None:
                on_change(value)
            else:
                self._save(field, value, restart)

        combo.currentIndexChanged.connect(changed)
        return self._row(name, desc, combo)

    TEXT_SIZES: ClassVar[list[tuple[float, str]]] = [(0.9, "Small"), (1.0, "Normal"), (1.15, "Large"),
                                                     (1.3, "Larger"), (1.5, "Largest")]

    def _text_size_row(self) -> QWidget:
        apply = getattr(self._talk, "set_text_scale", None)
        return self._value_combo_row(
            "TEXT_SCALE", "Text size",
            "Size of the top bar and the marks. You can also say \u201cmake the text bigger\u201d.",
            self.TEXT_SIZES, apply is None, on_change=apply)

    @staticmethod
    def _set_switch(sw: ToggleSwitch | None, on: bool) -> None:
        """Show a state without firing the switch's own handler."""
        if sw is not None and sw.isChecked() != on:
            sw.blockSignals(True)
            sw.setChecked(on)
            sw.blockSignals(False)
            sw.update()

    def _live_captions_row(self) -> QWidget:
        apply = getattr(self._talk, "set_live_captions", None)
        sw = ToggleSwitch(bool(self.cfg.LIVE_CAPTIONS))
        self._captions_switch = sw

        def toggled(on: bool) -> None:
            if apply is not None:
                apply(bool(on))
            elif on:
                self._save("LIVE_CAPTIONS", True, True)
            else:
                self._save("LIVE_CAPTIONS", False, True)
                self._save("EARLY_START", False, True)
            if not on:
                self._set_switch(getattr(self, "_early_switch", None), False)   # it needs the captions

        sw.toggled.connect(toggled)
        return self._row("Live captions",
                         "Show your words in Skyfall while you talk. Uses a little CPU while you speak.", sw)

    def _build_advanced(self, page: QVBoxLayout) -> None:
        """Every row comes from advanced_settings.SECTIONS; saving and live updating are generic."""
        import advanced_settings as adv  # noqa: PLC0415
        import config as config_mod  # noqa: PLC0415

        def changed(opt: adv.Option, value: Any) -> None:
            config_mod.set_live(opt.field, value)
            hook = getattr(self._talk, "apply_setting", None)
            if hook is not None:
                try:
                    hook(opt.field, value)
                except Exception:  # noqa: BLE001 - an app-side hook must not break the settings window
                    pass
            self._save(opt.field, value, opt.restart)
            for refresh in list(self.__dict__.get("_integr_refresh", ())):   # status lines under the rows
                refresh()

        for title, options in adv.SECTIONS:
            rows: list[QWidget] = []
            for opt in options:
                desc = opt.desc + (" Experimental." if opt.experimental else "")
                if opt.restart:
                    desc += " Applies after a restart."
                value = adv.current(self.cfg, opt)
                if opt.kind == "choice":
                    combo = QComboBox()
                    for stored, text in opt.choices:
                        combo.addItem(text, stored)
                    keys = [s for s, _ in opt.choices]
                    combo.setCurrentIndex(keys.index(value) if value in keys else 0)
                    combo.setMaximumWidth(200)
                    combo.currentIndexChanged.connect(
                        lambda _i, o=opt, c=combo: changed(o, c.currentData()))
                    control: QWidget = combo
                else:
                    control = ToggleSwitch(bool(value))
                    control.toggled.connect(lambda on, o=opt: changed(o, bool(on)))
                rows.append(self._row(opt.label, desc, control))
                extra = adv.extra_row(opt, self)
                if extra is not None:
                    rows.append(extra)
            page.addWidget(self._section(title, rows))
        self._add_lessons_section(page)
        page.addStretch(1)

    def _add_lessons_section(self, page: QVBoxLayout) -> None:
        """What Skyfall has noted per app (lessons.py): a read-only list and a Clear button."""
        import lessons  # noqa: PLC0415

        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setMinimumHeight(110)
        view.setMaximumHeight(170)
        clear = _button("Clear all notes", "link")

        def refresh() -> None:
            notes = lessons.shared().all()
            view.setPlainText("\n".join(f"{n.app}: {n.text}" + ("  (you taught this)" if n.taught else "")
                                        for n in notes) or "No notes yet. Say \u201cremember that in Excel ...\u201d "
                                                           "to teach one.")
            clear.setEnabled(bool(notes))

        def clear_all() -> None:
            lessons.shared().clear()
            refresh()

        clear.clicked.connect(clear_all)
        refresh()
        self.refresh_lessons = refresh
        page.addWidget(self._section("LESSONS", [self._row(
            "Notes kept per app", "Short hints from mistakes, and what you told it to remember. Switch the "
            "option above to stop using them. Say \u201cforget the notes for Excel\u201d to remove some.",
            self._wrap(clear)), view]))

    def _early_start_row(self) -> QWidget:
        desc = ("At a pause, Skyfall starts on what you've said so far, and anything you add adjusts it. "
                "Saves a moment only when you pause before letting go; a pause mid-sentence often starts it "
                "on the first half, which costs an extra request and can start the wrong thing. "
                "It reads your Live captions, so turning it on turns them on too.")
        apply = getattr(self._talk, "set_early_start", None)
        sw = ToggleSwitch(bool(self.cfg.EARLY_START) and bool(self.cfg.LIVE_CAPTIONS))
        self._early_switch = sw

        def toggled(on: bool) -> None:
            if apply is not None:
                apply(bool(on))
            else:
                self._save("EARLY_START", bool(on), True)
                if on:
                    self._save("LIVE_CAPTIONS", True, True)
            if on:
                self._set_switch(getattr(self, "_captions_switch", None), True)

        sw.toggled.connect(toggled)
        return self._row("Start acting while I'm still talking", desc, sw)

    def _combo_row(self, field: str, name: str, desc: str, options: list[tuple[str, str]]) -> QWidget:
        combo = QComboBox()
        current = str(getattr(self.cfg, field, ""))
        keys = [k for k, _ in options]
        if current not in keys:                       # e.g. a microphone that was unplugged
            options = [*options, (current, f"{current} (not connected)")]
        for key, text in options:
            combo.addItem(text, key)
        combo.setCurrentIndex([k for k, _ in options].index(current))
        combo.setMaximumWidth(220)
        combo.currentIndexChanged.connect(lambda _i: self._save(field, combo.currentData(), True))
        return self._row(name, desc, combo)

    # ---------------------------------------------------------- talk button
    def _talk_button_row(self) -> QWidget:
        import os_control as osc  # noqa: PLC0415

        spec = self._talk.talk_button if self._talk is not None else self.cfg.HOTKEY_VOICE
        self.talk_detect = _button("Detect")
        self.talk_reset = _button("Reset", "link")
        self.talk_detect.clicked.connect(self._start_talk_detect)
        self.talk_reset.clicked.connect(lambda: self._apply_talk_button("ctrl+shift+space"))
        row = self._row("Talk button", "", self._wrap(self.talk_reset, self.talk_detect))
        self.talk_desc = _label("", "desc")
        row.layout().itemAt(0).layout().addWidget(self.talk_desc)
        self._show_talk_button(osc.talk_binding_label(spec), spec)
        if self._talk is None:
            self.talk_detect.setEnabled(False)
            self.talk_reset.setEnabled(False)
        return row

    def _show_talk_button(self, label: str, spec: str, note: str = "") -> None:
        if spec == "micswitch":
            text = (f"Uses {label}: press it and talk, release it when done. "
                    "Skyfall listens for sound arriving from the mic.")
        else:
            text = f"Hold {label} while you speak, release to run the command."
        self.talk_desc.setText(f"{note}\n{text}" if note else
                               f"{text} Detect: press your mic's push-to-talk, a pedal or a mouse button.")

    def _start_talk_detect(self) -> None:
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

        self.talk_detect.setEnabled(False)
        self.talk_desc.setText("Press and hold your push-to-talk button now (Esc to cancel)...")
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(self._talk.detect_talk_button, 10.0)
        pool.shutdown(wait=False)

        def poll() -> None:
            if not future.done():
                QTimer.singleShot(100, poll)
                return
            self.talk_detect.setEnabled(True)
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                result = {"spec": None, "error": str(exc)}
            if result.get("spec"):
                self._apply_talk_button(result["spec"], note="Found it.")
            else:
                spec = self._talk.talk_button
                import os_control as osc  # noqa: PLC0415

                self._show_talk_button(osc.talk_binding_label(spec), spec,
                                       note=f"{result.get('error', 'Nothing detected.')} Nothing changed.")

        QTimer.singleShot(150, poll)

    def _apply_talk_button(self, spec: str, note: str = "") -> None:
        if self._talk is None:
            return
        try:
            label = self._talk.set_talk_button(spec)
        except ValueError as exc:
            self.talk_desc.setText(str(exc))
            return
        self._show_talk_button(label, spec, note=note)

    # ------------------------------------------------------ microphone test
    def _mic_test_row(self) -> QWidget:
        self.mic_btn = _button("Test")
        self.mic_play = _button("Play", "link")
        self.mic_play.hide()
        self.mic_btn.clicked.connect(self._start_mic_test)
        self.mic_play.clicked.connect(self._play_mic_test)
        row = self._row("Test microphone", "Press Test and say a command. Skyfall shows exactly what it heard.",
                        self._wrap(self.mic_play, self.mic_btn))
        self.mic_result = row.findChildren(QLabel)[-1]
        if self._on_mic_test is None:
            self.mic_btn.setEnabled(False)
            self.mic_result.setText("Turn on Voice input (and restart) to test the microphone.")
        return row

    def _start_mic_test(self) -> None:
        if self._on_mic_test is None:
            return
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

        self.mic_btn.setEnabled(False)
        self.mic_play.hide()
        self.mic_result.setText("Listening for 4 seconds - say a command now...")
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(self._on_mic_test)
        pool.shutdown(wait=False)

        def poll() -> None:
            if not future.done():
                QTimer.singleShot(100, poll)
                return
            self.mic_btn.setEnabled(True)
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                self.mic_result.setText(f"Test failed: {exc}")
                return
            self._mic_audio = result.get("audio")
            self.mic_play.setVisible(self._mic_audio is not None and len(self._mic_audio) > 0)
            self.mic_result.setText(describe_mic_test(result))

        QTimer.singleShot(4100, poll)

    def _play_mic_test(self) -> None:
        try:
            import sounddevice as sd  # noqa: PLC0415

            sd.play(self._mic_audio, int(self.cfg.AUDIO_SAMPLE_RATE))
        except Exception as exc:  # noqa: BLE001
            self.mic_result.setText(f"Couldn't play the recording: {exc}")

    # ------------------------------------------------------------- speaking
    SPEEDS: tuple[tuple[float, str], ...] = ((0.9, "Slower"), (1.05, "Normal"), (1.2, "Faster"), (1.35, "Fastest"))

    def _speaking_rows(self) -> list[QWidget]:
        from speech_output import VOICES  # noqa: PLC0415

        on = bool(getattr(self.cfg, "SPEAK_RESULTS", True))
        voice = QComboBox()
        for key, label in VOICES:
            voice.addItem(label, key)
        keys = [k for k, _ in VOICES]
        current_voice = self._speaker.voice if self._speaker else getattr(self.cfg, "TTS_VOICE", "af_heart")
        voice.setCurrentIndex(keys.index(current_voice) if current_voice in keys else 0)
        voice.setMaximumWidth(220)

        speed = QComboBox()
        for value, label in self.SPEEDS:
            speed.addItem(label, value)
        current_speed = self._speaker.speed if self._speaker else float(getattr(self.cfg, "TTS_SPEED", 1.05))
        speed.setCurrentIndex(min(range(len(self.SPEEDS)), key=lambda i: abs(self.SPEEDS[i][0] - current_speed)))
        speed.setMaximumWidth(220)

        preview = _button("Preview", "link")

        def apply() -> None:
            us.save_settings({"TTS_VOICE": voice.currentData(), "TTS_SPEED": float(speed.currentData())})
            if self._speaker is not None:
                self._speaker.voice, self._speaker.speed = voice.currentData(), float(speed.currentData())

        def toggled(value: bool) -> None:
            us.save_settings({"SPEAK_RESULTS": bool(value)})
            if self._speaker is not None:
                self._speaker.enabled = bool(value)
                if value:
                    self._speaker.preload()
                else:
                    self._speaker.stop()

        def sound_toggled(value: bool) -> None:
            us.save_settings({"DONE_SOUND": bool(value)})
            if self._speaker is not None:
                self._speaker.sounds = bool(value)
                if value:
                    self._speaker.say("", sound="done")          # let them hear it

        def play_preview() -> None:
            apply()
            if self._speaker is not None:
                self._speaker.say("Done. I opened Notepad and saved your note.", force=True)

        voice.currentIndexChanged.connect(lambda _i: (apply(), play_preview()))
        speed.currentIndexChanged.connect(lambda _i: apply())
        preview.clicked.connect(play_preview)
        switch = ToggleSwitch(on)
        switch.toggled.connect(toggled)
        if self._speaker is None:
            preview.setEnabled(False)
        sound_switch = ToggleSwitch(bool(getattr(self.cfg, "DONE_SOUND", True)))
        sound_switch.toggled.connect(sound_toggled)
        return [
            self._row("Sound when finished", "A soft chime when a task is done, a different one when Skyfall "
                      "needs you, and a low one if something went wrong.", sound_switch),
            self._combo_row("REPLY_STYLE", "Replies",
                            "What Skyfall says when it finishes: what it did, or just \u201cDone\u201d. "
                            "Questions are always answered.",
                            [("recap", "Short recap"), ("brief", "Just \u201cDone\u201d")]),
            self._toggle_row("NOTIFY_TOASTS", "Notifications",
                             "A Windows notification when Skyfall needs your OK, and when a result can't show on "
                             "screen (game mode) or a long task ends while you're away. Other results appear on "
                             "screen and aren't repeated.",
                             True),
            self._row("Read results aloud", "Skyfall says what it did, or asks its question, in a natural voice. "
                      "Pressing the talk key stops it.", switch),
            self._row("Voice", "Runs on your PC. The first use downloads it (120 MB).", self._wrap(preview, voice)),
            self._row("Speed", "How fast Skyfall talks.", speed),
        ]

    def _hands_free_rows(self) -> list[QWidget]:
        app = self._talk
        live = app is not None and hasattr(app, "set_hands_free")
        sw = ToggleSwitch(bool(getattr(self.cfg, "HANDS_FREE", False)))
        if live:
            sw.toggled.connect(lambda on: app.set_hands_free(bool(on)))      # applies now, and is saved
        else:
            sw.toggled.connect(lambda on: self._save("HANDS_FREE", bool(on), True))
        self.hands_free_switch = sw
        wake = QLineEdit(str(getattr(self.cfg, "HANDS_FREE_WAKE_WORD", "Skyfall")))
        wake.setFixedWidth(160)

        def save_wake() -> None:
            word = wake.text().strip()
            if any(ch.isalpha() for ch in word):
                self._save("HANDS_FREE_WAKE_WORD", word, True)
            else:
                wake.setText(str(getattr(self.cfg, "HANDS_FREE_WAKE_WORD", "Skyfall")))   # needs letters

        wake.editingFinished.connect(save_wake)
        follow = QSpinBox()
        follow.setRange(0, 120)
        follow.setValue(int(getattr(self.cfg, "HANDS_FREE_FOLLOWUP_S", 10)))
        follow.setSuffix(" s")
        follow.setFixedWidth(96)
        follow.setAlignment(Qt.AlignmentFlag.AlignRight)
        follow.valueChanged.connect(lambda v: self._save("HANDS_FREE_FOLLOWUP_S", int(v), True))
        return [
            self._row("Hands-free", "No key to hold: Skyfall notices when you start and stop talking. Start with "
                      "the wake word, or just talk right after a reply. Talk over Skyfall to stop or redirect "
                      "it. For a conversation, use Start conversation in the tray menu.", sw),
            self._row("Wake word", "Say it first when Skyfall hasn't just spoken to you, e.g. "
                      "\u201cSkyfall, open Spotify\u201d. Applies after a restart.", wake),
            self._row("Follow-up time", "How long after Skyfall answers or asks you something you can reply "
                      "without the wake word. The top bar says when it is listening. Applies after a restart.",
                      follow),
        ]

    def _location_row(self) -> QWidget:
        edit = QLineEdit(str(getattr(self.cfg, "USER_LOCATION", "")))
        edit.setPlaceholderText("e.g. Pune, IN")
        edit.setFixedWidth(220)
        edit.editingFinished.connect(lambda: self._save("USER_LOCATION", edit.text().strip(), True))
        return self._row("Your location", "Optional. For the weather and \u201cnear me\u201d questions: city and a "
                         "two-letter country code.", edit)

    def _vocab_row(self) -> QWidget:
        edit = QLineEdit(str(getattr(self.cfg, "SPEECH_VOCAB", "")))
        edit.setPlaceholderText("e.g. Figma, Jira, Grafana")
        edit.setFixedWidth(220)
        edit.editingFinished.connect(lambda: self._save("SPEECH_VOCAB", edit.text().strip(), True))
        return self._row("Custom words", "Names and words you say, separated by commas. Helps Skyfall "
                         "fix misheard words.", edit)

    def _spin_row(self, field: str, name: str, desc: str, lo: int, hi: int, suffix: str) -> QWidget:
        sp = QSpinBox()
        sp.setRange(lo, hi)
        sp.setValue(int(getattr(self.cfg, field)))
        sp.setSuffix(suffix)
        sp.setFixedWidth(96)
        sp.setAlignment(Qt.AlignmentFlag.AlignRight)
        sp.valueChanged.connect(lambda v: self._save(field, int(v), True))
        return self._row(name, desc, sp)

    def _save(self, field: str, value: Any, restart: bool) -> None:
        us.save_settings({field: value})
        if restart and not self._pending:
            self._pending = True
            self.restart_bar.show()

    def _refresh_account(self) -> None:
        status = us.credential_status()
        self.account_status.setText(us.describe_credential(status))
        self.account_status.setProperty("role", "status-ok" if status else "status-bad")
        self.account_status.style().unpolish(self.account_status)
        self.account_status.style().polish(self.account_status)
        self.account_btn.setText("Change..." if status else "Sign in...")

    def _sign_in(self) -> None:
        SignInDialog(self, self._icon).exec()
        self._refresh_account()
