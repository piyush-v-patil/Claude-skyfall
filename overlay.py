"""The floating overlay (PySide6): a small, quiet capsule in the style of a dictation pill.

A frameless, always-on-top, per-pixel-alpha window that never takes focus
(WS_EX_NOACTIVATE) and is excluded from screen capture
(WDA_EXCLUDEFROMCAPTURE), so Claude never sees it in screenshots and clicking
it never steals focus from the app being driven.

States::

    idle         a slim resting handle at the screen edge (hover: hotkey hint,
                 click: command bar); fully hidden with OVERLAY_IDLE_HANDLE=False
    ready        startup hint, then back to idle
    listening    compact capsule with a live, voice-reactive waveform
    transcribing the waveform settles into a travelling ripple
    thinking     pulsing dot + Claude's one-line intent, model tag on the right
    acting       the capsule opens into a card with the action checklist
    observing    same card, header "Looking..."
    confirm      card with Deny (Esc) / Allow (Enter)
    command      wide capsule with a text field (Ctrl+Shift+Enter)
    done / question / error / stopped / refusal / impossible   result toasts

All public methods of :class:`OverlayController` are thread-safe: they emit
Qt signals that are delivered on the GUI thread.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPointF,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QConicalGradient,
    QCursor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
    QRegion,
    QTextCharFormat,
    QTextLayout,
    QTextOption,
)
from PySide6.QtWidgets import QLineEdit, QMenu, QPushButton, QSystemTrayIcon, QWidget

import fx
import os_control as osc
from cursor_label import ClickRing
from marks import MarksLayer, ShownMarks
from marks_api import Anchor, MarkInfo
from subtitles import MARGIN as BAR_MARGIN
from subtitles import SubtitleBar

CANVAS_W = 620
CANVAS_H = 440
MARGIN = 26          # room for the soft shadow below the capsule
PILL_H = 40
CARD_RADIUS = 18.0
STEP_ROW = 24
MAX_STEPS_SHOWN = 6
HANDLE_W, HANDLE_H = 44.0, 7.0
ORB_REST_SIZE = 26.0          # the orb style's resting handle (a small breathing orb)
ORB_REST_RADIUS = 8.0
# The orb's inner light: ember orange, rose and violet, around a warm core.
ORB_COLORS = ("#FF8A4C", "#FF5C8A", "#8C6BFF")
ORB_CORE = "#FFE0C2"
N_BARS = 15
TOAST_MAX_W = 520.0  # long results wrap onto more lines at this width
TOOLS_H = 44
READY_MS = 4000                # the "Skyfall ready" pill and short notices in the capsule
COMPACT_W = 64.0          # split mode: a result is just a status icon; the words are in the top bar
BREATH_INTERVAL_MS = 100     # the resting orb breathes at 10 fps: slow motion needs no more
BREATH_S = 25.0              # then it holds still until something happens

BODY = QColor(7, 7, 10, 246)          # OLED: as close to black as reads as a surface
HAIRLINE = QColor(255, 255, 255, 24)
TEXT = QColor(240, 240, 243)
TEXT_DIM = QColor(138, 138, 150)
GREEN = QColor("#34D399")
RED = QColor("#F87171")
AMBER = QColor("#FBBF24")
BLUE = QColor("#60A5FA")
ACCENTS = {
    "default": ("#FF8A4C", "#FF5C8A", "#7A5CFF"),   # tray icon gradient; [0] is the UI accent
}
STATUS_COLOR = {"done": GREEN, "error": RED, "refusal": RED, "impossible": RED,
                "question": BLUE, "confirm": AMBER, "stopped": QColor(160, 160, 170)}
TERMINAL_STATES = {"done", "question", "error", "stopped", "refusal", "impossible", "ready"}
BUSY_STATES = {"thinking", "acting", "observing"}


def _font(size: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont()
    f.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Inter", "Arial"])
    f.setPointSizeF(size)
    f.setWeight(weight)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


def _clamp01(v: float) -> float:
    return min(1.0, max(0.0, v))


def _text_layout(text: str, font: QFont, width: float,
                 formats: list[QTextLayout.FormatRange] | None = None) -> tuple[QTextLayout, float, float]:
    """Word-wrapped layout (long words/URLs break anywhere). Returns (layout, height, line height).

    ``formats`` (colour ranges) must be given here: Qt discards a layout's lines if they are set later.
    """
    layout = QTextLayout(text.replace("\n", "\u2028"), font)
    if formats:
        layout.setFormats(formats)
    opt = QTextOption()
    opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(opt)
    layout.beginLayout()
    y = 0.0
    line_h = QFontMetricsF(font).height()
    while True:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(max(10.0, width))
        line.setPosition(QPointF(0, y))
        y += line.height()
    layout.endLayout()
    return layout, max(y, line_h), line_h


COMPACT_CHARS = 44


def compact_line(text: str, limit: int = COMPACT_CHARS) -> str:
    """A short status for the capsule when the full text is shown in the subtitles."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    if len(first) <= limit:
        return first
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"


@dataclass
class StepView:
    label: str
    status: str = "pending"   # pending | running | done | error | denied


class OverlayWindow(QWidget):
    command_submitted = Signal(str)
    correction_submitted = Signal(str, str)
    stop_requested = Signal()
    confirm_resolved = Signal(bool)
    suppressed_changed = Signal(bool)          # game mode: on-screen marks hide too
    layout_changed = Signal()                  # the capsule's size changed (the top bar makes room)
    # The capsule changed state by itself (Close, right-click, auto-hide, leaving the command bar):
    # the controller tells the top bar, so the two never disagree.
    state_changed = Signal(str, dict)

    def __init__(self, accent: str, position: str, autohide_s: float,
                 idle_handle: bool = True, hint: str = "", style: str = "refined") -> None:
        super().__init__(None)
        self.style = style if style in STYLES else "refined"
        # The island lives at the top of the screen, whatever the position setting says.
        position = "top_center" if self.style == "island" else position
        self.position = position
        self.autohide_ms = int(autohide_s * 1000)
        self.accent = QColor(accent)
        ACCENTS["default"] = (accent, ACCENTS["default"][1], ACCENTS["default"][2])
        self.idle_handle = idle_handle
        self.hint = hint or "Push to talk  ·  click to type"
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.Tool | Qt.WindowType.NoDropShadowWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setMouseTracking(True)
        self.setFixedSize(CANVAS_W, CANVAS_H)
        self.setWindowTitle("Claude-Skyfall")

        self.state = "idle"
        self.headline = ""
        self.subline = ""
        self.model_chip = ""
        self.steps: list[StepView] = []
        self.levels = [0.0] * 32          # recent mic levels (kept for callers / tests)
        self.bars = [0.0] * N_BARS        # smoothed bar heights, 0..1
        self.level = 0.0
        self.phase = 0.0
        self.suppressed = False   # game mode: no resting handle over a full-screen game
        self.caption = ""         # live caption while you talk
        self._caption_stable = 0  # characters that have settled (drawn white; the rest is grey)
        self._caption_lines = 1   # the box only grows while you talk, never jumps back
        self._particles = _make_particles(40)
        self.edges: EdgeGlow | None = EdgeGlow() if self.style == "edge" else None
        self.hover = False
        self._t0 = time.perf_counter()
        self._prev_fg = 0
        self._hwnd = 0
        self._saved_text = ("", "")
        self._scroll = 0.0
        self.pinned = False
        self.expanded = False
        self._result_command = ""
        self._voice_result = False
        self._editing_voice = ""
        self.last_result: tuple[str, str] | None = None
        # "split" text surfaces. One rule, so nothing is ever said twice: the top bar owns all prose (your
        # words, Claude's intent, the reply, a question, an error); the capsule owns status only: the
        # orb/dot/waveform, the model chip, the step list with progress and Stop, Allow/Deny, the
        # command bar, and for a finished task just its icon plus the Copy / Pin / Reply / Retry buttons.
        self.compact_text = False
        self.full_text = ""

        self._pill_w, self._pill_h = HANDLE_W, HANDLE_H
        self._target = (HANDLE_W, HANDLE_H)
        self._anim_from = self._target
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(320)
        self._anim.setEasingCurve(QEasingCurve.Type.OutQuint)
        self._anim.valueChanged.connect(self._on_anim)

        # Entrance: the capsule rises a few pixels off the screen edge while fading in.
        self._rise = 1.0
        self._rise_anim = QVariantAnimation(self)
        self._rise_anim.setDuration(280)
        self._rise_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._rise_anim.valueChanged.connect(self._on_rise)

        self._fade = QVariantAnimation(self)
        self._fade.setDuration(200)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade.valueChanged.connect(lambda v: self.setWindowOpacity(float(v)))
        # Hide (not just fade) when idle without a handle, so no invisible window ever eats clicks.
        self._fade.finished.connect(self._after_fade)

        self._ticker = QTimer(self)
        # 60 fps while something moves (listening, working). It stops by itself when nothing does, so
        # this costs nothing at rest; at 30 fps the waveform, spinner and glow looked choppy.
        self._ticker.setInterval(16)
        self._ticker.timeout.connect(self._tick)
        # The orb breathes while it rests: a slow, cheap timer that repaints only the orb itself.
        # It settles after a while: on Windows every repaint of this layered window costs the
        # compositor work, so it should not run for hours at rest (display off, locked, gaming).
        self._breath = QTimer(self)
        self._breath.setInterval(BREATH_INTERVAL_MS)
        self._breath.timeout.connect(self._breathe)
        self._breath_until = 0.0
        self._orb_layer: QImage | None = None
        self._notice_saved: tuple[str, str] | None = None
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self._end_notice)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(lambda: self.set_state("idle", {"auto": True}))

        self.input = QLineEdit(self)
        self.input.setPlaceholderText("Ask Skyfall to do anything…")
        self.input.setFont(_font(10.5))
        self.input.setFrame(False)
        sel = f"rgba({self.accent.red()},{self.accent.green()},{self.accent.blue()},0.40)"
        self.input.setStyleSheet(
            "QLineEdit { background: transparent; color: #F0F0F3; border: none; "
            f"selection-background-color: {sel}; }}")
        self.input.returnPressed.connect(self._submit)
        self.input.hide()

        self.btn_deny = self._make_button("Deny", "Esc", primary=False)
        self.btn_allow = self._make_button("Allow", "Enter", primary=True)
        self.btn_deny.clicked.connect(lambda: self.confirm_resolved.emit(False))
        self.btn_allow.clicked.connect(lambda: self.confirm_resolved.emit(True))

        self.copy_btn = self._action("Copy", self._copy)
        self.pin_btn = self._action("Pin", self._pin)
        self.expand_btn = self._action("Expand", self._expand)
        self.retry_btn = self._action("Edit & retry", self._retry)
        self.reply_btn = self._action("Reply", self._reply)
        self.close_btn = self._action("Close", lambda: self.set_state("idle", {}))
        self.tools = [self.copy_btn, self.pin_btn, self.expand_btn, self.retry_btn, self.reply_btn, self.close_btn]
        self.stop_btn = self._action("Stop", self.stop_requested.emit)
        self.stop_btn.setToolTip("Stop this task (Esc twice)")
        self._copy_timer = QTimer(self)
        self._copy_timer.setSingleShot(True)
        self._copy_timer.timeout.connect(lambda: self.copy_btn.setText("Copy"))

        self.setWindowOpacity(0.0)

    # ------------------------------------------------------------- widgets
    def _action(self, name: str, handler: Callable[[], None]) -> QPushButton:
        button = QPushButton(name.replace("&", "&&"), self)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setFont(_font(9, QFont.Weight.DemiBold))
        button.setStyleSheet(
            "QPushButton {color:#E1E1EB;background:#26262E;border:0;border-radius:9px;}"
            "QPushButton:hover {background:#393942;color:white;}"
            "QPushButton:pressed {background:#53382C;color:#FFAF80;}")
        button.clicked.connect(handler)
        button.hide()
        return button

    def _copy(self) -> None:
        QGuiApplication.clipboard().setText(self.full_text or self.headline)
        self.copy_btn.setText("Copied")
        self._copy_timer.start(1500)

    def _pin(self) -> None:
        self.pinned = not self.pinned
        self.pin_btn.setText("Unpin" if self.pinned else "Pin")
        self._set_toast_hover(self.hover)

    def _expand(self) -> None:
        self.expanded = not self.expanded
        self.expand_btn.setText("Compact" if self.expanded else "Expand")
        self._scroll = 0.0
        self._set_toast_hover(self.hover)

    def _reply(self) -> None:
        self.open_command_bar(osc.foreground_window())

    def _retry(self) -> None:
        self.review_command(self._result_command, self._result_command if self._voice_result else "")

    def review_command(self, command: str, original: str = "") -> None:
        if self.state in BUSY_STATES or self.state == "confirm":
            return
        self._reply()
        self._editing_voice = original
        self.input.setText(command)
        self.input.selectAll()

    def _tools_visible(self) -> bool:
        return self._is_toast() and (self.hover or self.pinned or self.expanded)

    def _make_button(self, text: str, key: str, primary: bool) -> QPushButton:
        b = QPushButton(f"{text}   {key}", self)
        b.setFont(_font(9, QFont.Weight.DemiBold))
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if primary:
            b.setStyleSheet(
                "QPushButton { background: #F0F0F3; color: #111114; border: 1px solid #F0F0F3; border-radius: 13px;"
                " padding: 5px 14px; } QPushButton:hover { background: #FFFFFF; }")
        else:
            b.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,0.06); color: #D8D8DE; border: 1px solid "
                "rgba(255,255,255,0.10); border-radius: 13px; padding: 5px 14px; }"
                "QPushButton:hover { background: rgba(255,255,255,0.12); }")
        b.hide()
        return b

    def showEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().showEvent(event)
        hwnd = int(self.winId())
        if hwnd != self._hwnd:
            self._hwnd = hwnd
            osc.set_no_activate(hwnd, True)
            osc.set_exclude_from_capture(hwnd, True)

    @property
    def hwnd(self) -> int:
        return int(self.winId())

    # --------------------------------------------------------------- layout
    def _place_on_active_screen(self) -> None:
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        geo = screen.availableGeometry()
        x = geo.center().x() - CANVAS_W // 2
        if self.position == "bottom_right":
            x = geo.right() - CANVAS_W - 8
        y = geo.top() if self.position == "top_center" else geo.bottom() - CANVAS_H + 1
        self.move(x, y)

    def _pill_rect(self) -> QRectF:
        x = (CANVAS_W - self._pill_w) / 2
        if self.position == "bottom_right":
            x = CANVAS_W - MARGIN - self._pill_w
        lift = 8.0 * self._rise
        y = MARGIN - lift if self.position == "top_center" else CANVAS_H - MARGIN - self._pill_h + lift
        return QRectF(x, y, self._pill_w, self._pill_h)

    def _text_w(self, text: str, size: float = 10.0, weight: QFont.Weight = QFont.Weight.Medium) -> float:
        return QFontMetricsF(_font(size, weight)).horizontalAdvance(text)

    def _desired_size(self) -> tuple[float, float]:
        st = self.state
        if st == "idle":
            if self.hover:
                return self._text_w(self.hint, 9) + 40, 30.0
            if self.style == "orb":
                return ORB_REST_SIZE, ORB_REST_SIZE
            return HANDLE_W, HANDLE_H
        if st == "command":
            return 540.0, 44.0
        if st in ("listening", "transcribing"):
            if self.caption:
                return self._caption_size()
            if self.style == "island":
                return 300.0, float(PILL_H)
            if self.style == "swarm":
                return 260.0, float(PILL_H)
            if self.style == "orb":
                return 120.0, float(PILL_H)
            return 128.0, float(PILL_H)
        if st == "confirm":
            return 440.0, 124.0
        if st in ("acting", "observing") and self.steps:
            n = min(len(self.steps), MAX_STEPS_SHOWN)
            return 464.0, PILL_H + n * STEP_ROW + 16.0
        w, _text_w, text_h, line_h = self._text_box()
        pad = (PILL_H - line_h) / 2
        h = PILL_H if text_h <= line_h + 1 else min(text_h + 2 * pad, CANVAS_H - 2 * MARGIN - 12)
        if self.compact_text and not (self.headline or self.subline):
            w = COMPACT_W + self._chip_w()       # status only: an icon (and the model chip), no text
        if self._tools_visible():
            return max(456.0, w), min(h + TOOLS_H, CANVAS_H - 2 * MARGIN - 12)
        return w, float(h)

    def _is_toast(self) -> bool:
        return self.state in TERMINAL_STATES and self.state != "ready"

    def _text_font(self) -> QFont:
        return _font(12 if self.expanded else 10, QFont.Weight.Medium if self.headline else QFont.Weight.Normal)

    def _chip_w(self) -> float:
        if self.state == "thinking" and self.model_chip:
            return self._text_w(self.model_chip, 7.5, QFont.Weight.DemiBold) + 26
        return 0.0

    def _text_box(self) -> tuple[float, float, float, float]:
        """(capsule width, text width, full text height, line height) for the status text."""
        text = self.headline or self.subline
        font = self._text_font()
        fm = QFontMetricsF(font)
        chip = self._chip_w()
        one_line = fm.horizontalAdvance(text)
        w = 44 + one_line + 22 + chip
        if self.expanded or "\n" in text:
            width = 576.0 if self.expanded else TOAST_MAX_W
            _, height, line = _text_layout(text, font, width - 60 - chip)
            return width, width - 60 - chip, height, line
        if w <= TOAST_MAX_W or (self.state in ("acting", "observing") and self.steps):
            return float(max(150.0, min(TOAST_MAX_W, w))), one_line + 2, fm.height(), fm.height()
        text_w = TOAST_MAX_W - 40 - 18 - chip
        _, text_h, line_h = _text_layout(text, font, text_w)
        if self.state in BUSY_STATES:
            text_h = min(text_h, 2 * line_h)       # live intent: at most two lines
        return TOAST_MAX_W, text_w, text_h, line_h

    def _relayout(self) -> None:
        target = self._desired_size()
        if target != self._target:
            self._anim.stop()
            self._anim_from = (self._pill_w, self._pill_h)
            self._target = target
            self._anim.setStartValue(0.0)
            self._anim.setEndValue(1.0)
            self._anim.start()
        self._place_children()
        self._update_mask()

    def _on_anim(self, v: Any) -> None:
        t = float(v)
        self._pill_w = self._anim_from[0] + (self._target[0] - self._anim_from[0]) * t
        self._pill_h = self._anim_from[1] + (self._target[1] - self._anim_from[1]) * t
        self._place_children()
        self._update_mask()
        self.update()
        self.layout_changed.emit()        # the top bar glides with the capsule's height

    def _on_rise(self, v: Any) -> None:
        self._rise = 1.0 - float(v)
        self._place_children()
        self._update_mask()
        self.update()

    def _place_children(self) -> None:
        r = self._pill_rect()
        progress = self.state in ("acting", "observing") and bool(self.steps)
        self.stop_btn.setVisible(progress and r.width() > 320 and r.height() >= PILL_H)
        if progress:
            self.stop_btn.setGeometry(int(r.right() - 69), int(r.top() + 7), 58, 26)
        visible = self._tools_visible() and r.width() >= 445 and r.height() >= PILL_H + TOOLS_H - 2
        x = int(r.left() + 14)
        for button, width in zip(self.tools, (68, 60, 82, 103, 66, 64), strict=True):
            show = visible
            if button is self.expand_btn and self.compact_text:
                show = False               # the reply is whole in the top bar; Copy copies all of it
            if button is self.retry_btn:
                show = show and bool(self._result_command) and self.state != "question"
            if button is self.reply_btn:
                show = show and self.state == "question"
            button.setVisible(show)
            if show:
                if button is self.close_btn:
                    x = int(r.right() - width - 14)
                button.setGeometry(x, int(r.bottom() - 36), width, 27)
                x += width + 7
        if self.state == "command":
            self.input.setGeometry(int(r.left() + 40), int(r.top() + (r.height() - 26) / 2),
                                   int(r.width() - 112), 26)
        if self.state == "confirm":
            by = int(r.bottom() - 40)
            self.btn_allow.adjustSize()
            self.btn_deny.adjustSize()
            self.btn_allow.move(int(r.right() - 14 - self.btn_allow.width()), by)
            self.btn_deny.move(int(self.btn_allow.x() - 8 - self.btn_deny.width()), by)

    def _paint_margins(self) -> tuple[float, float, float, float]:
        """How far past the capsule a style paints (shadow, glow ring, particles)."""
        if self.style == "glow":
            return -30.0, -26.0, 30.0, 30.0
        if self.style == "swarm":
            return -56.0, -60.0, 56.0, 24.0
        if self.style == "orb":
            return -40.0, -48.0, 40.0, 30.0
        return -24.0, -16.0, 24.0, 26.0

    def _update_mask(self) -> None:
        r = self._pill_rect()
        # Idle: a generous hover target around the slim handle; otherwise the capsule plus its shadow.
        r = r.adjusted(-14, -12, 14, 12) if self.state == "idle" else r.adjusted(*self._paint_margins())
        path = QPainterPath()
        path.addRoundedRect(r, 24, 24)
        self.setMask(QRegion(path.toFillPolygon().toPolygon()))

    # ---------------------------------------------------------------- state
    def _set_click_through(self, on: bool) -> None:
        if on != getattr(self, "_click_through", False):
            self._click_through = on
            osc.set_click_through(self.hwnd, on)

    def set_input_active(self, on: bool) -> None:
        """While Skyfall clicks and types, the capsule must not catch its clicks: Claude can't see it
        (it is kept out of screenshots), so whatever is underneath has to get them. The rest of the
        time (thinking, looking, results) it stays clickable, so Stop and the result buttons work.
        A plain Win32 style change, safe to call from the agent thread."""
        self._set_click_through(on)

    def set_state(self, state: str, info: dict[str, Any], notify: bool = True) -> None:
        """Change the capsule's state. ``notify``: tell the controller (so the top bar follows); the
        controller passes False for the states it is routing itself."""
        self._apply_state(state, info)
        if notify:
            self.state_changed.emit(state, dict(info))

    def _apply_state(self, state: str, info: dict[str, Any]) -> None:
        self._hide_timer.stop()
        self._notice_saved = None                  # a new state replaces any short notice
        self._notice_timer.stop()
        prev = self.state
        if state not in ("listening", "transcribing") or (state == "listening" and prev != "listening"):
            self.caption = ""
            self._caption_stable = 0
            self._caption_lines = 1
        self.state = state
        if self.edges is not None:
            if state in ("listening", "transcribing") or state in BUSY_STATES:
                if not self.edges.visible:
                    self.edges.show()
            elif self.edges.visible:
                self.edges.hide()


        self.pinned = self.expanded = self.hover = False
        self._copy_timer.stop()
        self.copy_btn.setText("Copy")
        self.pin_btn.setText("Pin")
        self.expand_btn.setText("Expand")
        for button in self.tools:
            button.hide()
        self.stop_btn.hide()
        if state == "idle":
            self._ticker.stop()
            self._start_breathing()
            self.input.hide()
            self._hide_confirm()
            self.headline = self.subline = ""
            self.steps = []
            if self.suppressed:
                self._ticker.stop()
                self.hide()
            elif self.idle_handle:
                if not self.isVisible():
                    self._place_on_active_screen()
                    self.show()
                self._fade_to(1.0)
                self._relayout()
            else:
                self._fade_to(0.0)
                self._ticker.stop()
            self.update()
            return
        self._breath.stop()
        self.hover = False
        if prev == "idle" or not self.isVisible():
            self._place_on_active_screen()
            self.show()
            self.raise_()
            self._rise_anim.stop()
            self._rise_anim.setStartValue(0.0)
            self._rise_anim.setEndValue(1.0)
            self._rise_anim.start()
        self._fade_to(1.0)
        if not self._ticker.isActive():
            self._ticker.start()

        msg = info.get("message", "")
        self._scroll = 0.0
        if state == "ready":
            self.headline, self.subline = msg or "Ready", ""
            self.full_text = self.headline
            self._hide_timer.start(int(info.get("ms") or READY_MS))       # a pill, not a fixture
        elif state == "listening":
            self.headline = "" if self.compact_text else "Listening"     # the bar's status word says it
            self.levels = [0.0] * len(self.levels)
        elif state == "transcribing":
            self.headline = "" if self.compact_text else "Transcribing"
        elif state == "thinking":
            self.headline = ""
            cmd = str(info.get("command", "")).strip()
            self.subline = "" if self.compact_text else (f"“{cmd}”" if cmd else "Thinking…")
            model = str(info.get("model", ""))
            chip = model.replace("claude-", "").replace("-", " ").upper()
            self.model_chip = chip.replace(" 5 5", " 5.5")
            self.steps = []
        elif state == "acting":
            if prev == "confirm":
                self.headline, self.subline = self._saved_text
        elif state == "observing":
            self.headline, self.subline = "", ("" if self.compact_text else "Checking the screen…")
        elif state in TERMINAL_STATES:
            self.headline = msg or {"done": "Done", "stopped": "Stopped"}.get(state, state.capitalize())
            self.full_text = self.headline
            if self.compact_text and state != "ready":
                self.headline = ""             # the whole text is in the top bar; the capsule keeps the icon
            self.subline = ""
            self.steps = []
            self._hide_confirm()
            if state != "ready":
                self._result_command = info.get("command", "")
                self._voice_result = bool(info.get("voice"))
                self.last_result = (state, self.full_text)
            self._hide_timer.start(self._reading_ms())

        if state != "command":
            self.input.hide()
        if state != "confirm":
            self._hide_confirm()
        self._relayout()
        self.update()

    def _reading_ms(self) -> int:
        """Long answers stay up long enough to read (about 4 words a second)."""
        if self.state == "ready":
            return READY_MS
        words = len((self.headline or self.full_text).split())
        ms = max(float(self.autohide_ms), 1800.0 + 260.0 * words)
        if self.state == "question":
            ms *= 1.6
        return int(min(ms, 60_000.0))

    def show_last_result(self) -> None:
        if self.last_result is not None and (self._is_toast() or self.state in ("idle", "ready")):
            state, text = self.last_result
            self.set_state(state, {"message": text, "command": self._result_command,
                                   "voice": self._voice_result})

    def set_suppressed(self, on: bool) -> None:
        """Game mode: hide the resting handle while a full-screen app is in front."""
        if on == self.suppressed:
            return
        self.suppressed = on
        self.suppressed_changed.emit(on)
        if on:
            self._breath.stop()
        if self.state == "idle":
            self.set_state("idle", {"auto": True})

    def _after_fade(self) -> None:
        if self.state == "idle" and not self.idle_handle and self.windowOpacity() <= 0.02:
            self.hide()

    def _fade_to(self, target: float) -> None:
        self._fade.stop()
        self._fade.setStartValue(self.windowOpacity())
        self._fade.setEndValue(target)
        self._fade.start()

    # ---------------------------------------------------------- idle handle
    def enterEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().enterEvent(event)
        if self._is_toast():
            self._set_toast_hover(True)
        if self.state == "idle" and self.idle_handle:
            self.hover = True
            self._relayout()
            self.update()

    def leaveEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().leaveEvent(event)
        if self._is_toast():
            self._set_toast_hover(False)
        if self.hover and self.state == "idle":
            self.hover = False
            self._relayout()
            self.update()
            self._start_breathing()

    def _set_toast_hover(self, on: bool) -> None:
        """Hovering a result keeps it on screen (and offers Copy); leaving lets it go."""
        self.hover = on
        if on or self.pinned or self.expanded:
            self._hide_timer.stop()
        else:
            self._hide_timer.start(1500)
        self._relayout()
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        if self.state == "idle" and event.button() == Qt.MouseButton.LeftButton:
            self.open_command_bar(osc.foreground_window())
            return
        if self._is_toast():
            if event.button() == Qt.MouseButton.LeftButton:
                self._copy()
            elif event.button() == Qt.MouseButton.RightButton:
                self.set_state("idle", {})
            return
        super().mousePressEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        if self._is_toast():
            self._scroll = max(0.0, min(self._max_scroll(), self._scroll - event.angleDelta().y() / 120 * 40))
            self.update()
            event.accept()
            return
        super().wheelEvent(event)

    def _max_scroll(self) -> float:
        _w, _tw, text_h, line_h = self._text_box()
        visible = self._pill_h - (PILL_H - line_h) - (TOOLS_H if self._tools_visible() else 0)
        return max(0.0, text_h - visible)

    # -------------------------------------------------------- command bar
    def open_command_bar(self, prev_fg: int) -> None:
        self._editing_voice = ""
        self._prev_fg = prev_fg
        self.set_state("command", {})
        self.input.clear()
        self.input.show()
        osc.set_no_activate(self.hwnd, False)
        self.activateWindow()
        self.raise_()
        osc.focus_window(self.hwnd)
        self.input.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def close_command_bar(self) -> None:
        self.input.hide()
        osc.set_no_activate(self.hwnd, True)
        if self._prev_fg:
            osc.focus_window(self._prev_fg)

    def _submit(self) -> None:
        text = self.input.text().strip()
        self.close_command_bar()
        if text:
            self.bar_cancel_state = ("idle", {})
            if self._editing_voice:
                self.correction_submitted.emit(self._editing_voice, text)
                self._editing_voice = ""
            self.command_submitted.emit(text)
        else:
            self._leave_bar()

    def _leave_bar(self) -> None:
        """Nothing typed: show what the bar is closing on (e.g. a task it stopped), then forget it."""
        state, info = getattr(self, "bar_cancel_state", ("idle", {}))
        self.bar_cancel_state = ("idle", {})
        self.set_state(state, dict(info))

    def keyPressEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        if self.state == "command" and event.key() == Qt.Key.Key_Escape:
            self.close_command_bar()
            self._leave_bar()
            return
        super().keyPressEvent(event)

    def show_confirm(self, title: str, detail: str) -> None:
        if self.state != "confirm":
            self._saved_text = (self.headline, self.subline)
        self.headline, self.subline = title, detail
        self.set_state("confirm", {})
        self.btn_allow.show()
        self.btn_deny.show()
        self._place_children()

    def _hide_confirm(self) -> None:
        self.btn_allow.hide()
        self.btn_deny.hide()

    def flash_notice(self, text: str, ms: int = 3000) -> None:
        """Capsule mode, a task running: a short message in the card's title line for a moment, then the
        task's own line comes back (the progress card itself is never replaced)."""
        if self._notice_saved is None:
            self._notice_saved = (self.headline, self.subline)
        self.headline, self.subline = text, ""
        self._notice_timer.start(ms)
        self._relayout()
        self.update()

    def _end_notice(self) -> None:
        saved, self._notice_saved = self._notice_saved, None
        self._notice_timer.stop()
        if saved is not None and self.state in BUSY_STATES | {"confirm"}:
            self.headline, self.subline = saved
            self._relayout()
            self.update()

    def append_text(self, delta: str) -> None:
        if self.compact_text:
            return                       # Claude's words are the top bar's, not the capsule's
        if self._notice_saved is not None:
            self._end_notice()           # the task's words are back: they win over a notice
        line = (self.headline + delta).replace("\n", " ").strip()
        self.headline = line[-160:]
        if self.state == "thinking":
            self.subline = ""
            self._relayout()
        self.update()

    def set_plan(self, labels: list[str]) -> None:
        self.steps = [StepView(lbl) for lbl in labels]
        if self.state not in ("acting", "observing"):
            self.state = "acting"
        self._relayout()
        self.update()

    def add_step(self, label: str) -> None:
        """One more step, written by Claude while earlier ones are already running."""
        self.steps.append(StepView(label))
        if self.state not in ("acting", "observing"):
            self.state = "acting"
        self._relayout()
        self.update()

    def set_step(self, index: int, status: str) -> None:
        if 0 <= index < len(self.steps):
            self.steps[index].status = status
            self.update()

    def push_level(self, level: float) -> None:
        self.level = level
        self.levels = [*self.levels[1:], level]

    # ------------------------------------------------------------ animation
    def _tick(self) -> None:
        self.phase = time.perf_counter() - self._t0
        if self.state in ("listening", "transcribing"):
            self._step_bars()
            if self.state == "transcribing":
                self.level *= 0.85
        elif self.state not in BUSY_STATES:
            # Hover, scrolling and copy feedback are event-driven.
            self._ticker.stop()
            return
        if self.edges is not None:
            self.edges.animate(self.phase, self.level, self.state == "listening")
        self.update()

    def _step_bars(self) -> None:
        """Ease each waveform bar toward its target so the motion stays smooth at 60 fps."""
        t = self.phase
        loud = _clamp01(self.level * 1.7)
        for i in range(N_BARS):
            if self.state == "listening":
                envelope = math.sin(math.pi * (i + 0.5) / N_BARS) ** 0.9
                jitter = 0.55 + 0.45 * math.sin(t * (5.1 + i * 0.73) + i * 1.9)
                target = 0.14 + 0.86 * loud * envelope * jitter
                k = 0.35
            elif self.state == "transcribing":
                target = 0.14 + 0.32 * max(0.0, math.sin(t * 5.2 - i * 0.55)) ** 2
                k = 0.18
            else:
                target, k = 0.14, 0.2
            self.bars[i] += (target - self.bars[i]) * k

    # -------------------------------------------------------------- painting
    def paintEvent(self, _event) -> None:  # noqa: ANN001, N802 - Qt override
        if self.windowOpacity() <= 0.01 and self.state == "idle" and not self.idle_handle:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        r = self._pill_rect()
        capsule = r.height() <= PILL_H + 4.5
        radius = r.height() / 2 if capsule else CARD_RADIUS

        if self.state == "idle" and not self.hover:
            if self.style == "orb":
                self._paint_orb_rest(p, r)
            else:
                self._paint_handle(p, r)
            p.end()
            return

        st = self.state
        if self.style == "swarm" and st in ("listening", "transcribing") and not self.caption:
            self._paint_swarm(p, r, "cloud")         # no capsule: the swarm is the listener
            if self.caption:
                # A soft dark backing keeps the words readable over the particles and any wallpaper.
                fm = QFontMetricsF(_font(10))
                tw = min(fm.horizontalAdvance(self.caption), r.width() - 24) + 28
                back = QRectF(r.center().x() - tw / 2, r.center().y() + 8 - 14, tw, 28)
                self._paint_shadow(p, back, 14, blur=10, dy=0, opacity=0.55, spread=4)
                self._paint_surface(p, back, 14, QColor(6, 6, 9, 200))
                self._paint_caption(p, back.adjusted(14, 0, -14, 0), self.caption, center=True)
            p.end()
            return
        if self.style == "orb" and st in ("listening", "transcribing") and not self.caption:
            self._paint_orb_listener(p, r)            # no capsule: the orb is the listener
            p.end()
            return
        self._paint_body(p, r, radius)
        if self.style == "swarm" and self._is_toast():
            self._paint_swarm(p, r, "rest")
        if self.state == "idle":                       # hover hint
            p.setFont(_font(9))
            p.setPen(TEXT_DIM)
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, self.hint)
        elif st in ("listening", "transcribing") and self.caption:
            self._paint_caption_card(p, r)
        elif st in ("listening", "transcribing"):
            if self.style == "island":
                self._paint_dot(p, QPointF(r.left() + 20, r.center().y()), self.accent, pulse=False)
                label = self.caption or ("" if self.compact_text else
                                         ("Listening" if st == "listening" else "Got it"))
                text_w = r.width() - 34 - 18 - BARS_COMPACT_W - 12
                self._paint_caption(p, QRectF(r.left() + 34, r.top(), text_w, PILL_H), label, bold=not self.caption)
                self._paint_bars(p, r, right=r.right() - 18, color=self.accent, max_h=16.0)
            elif self.caption:
                self._paint_bars(p, r, right=r.left() + 18 + BARS_COMPACT_W, max_h=18.0)
                self._paint_caption(p, QRectF(r.left() + 18 + BARS_COMPACT_W + 12, r.top(),
                                              r.width() - (18 + BARS_COMPACT_W + 12) - 20, PILL_H), self.caption)
            else:
                self._paint_bars(p, r)
        elif st == "command":
            if self.style == "orb":
                self._paint_orb(p, QPointF(r.left() + 22, r.center().y()), 8.0, energy=0.35, speed=0.6,
                                halo=0.35)
            else:
                self._paint_dot(p, QPointF(r.left() + 22, r.center().y()), self.accent, pulse=False)
            self._paint_keycap(p, r, "Enter")
        elif st == "confirm":
            self._paint_confirm(p, r)
        else:
            self._paint_status(p, r)
        p.end()

    def _paint_handle(self, p: QPainter, r: QRectF) -> None:
        self._paint_shadow(p, r, r.height() / 2, blur=8, dy=3, opacity=0.5)
        p.setPen(QPen(QColor(255, 255, 255, 40), 1.0))
        p.setBrush(QColor(8, 8, 11, 225))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), r.height() / 2, r.height() / 2)

    def _paint_shadow(self, p: QPainter, r: QRectF, radius: float, blur: int = 18, dy: float = 8.0,
                      opacity: float = 0.62, spread: float = 0.0) -> None:
        """A real soft shadow (cached blurred image), not stacked outlines."""
        img, m = fx.soft_rrect(int(round(r.width())), int(round(r.height())), round(radius, 1), blur,
                               (0, 0, 0), opacity, spread)
        p.drawImage(QPointF(r.left() - m, r.top() - m + dy), img)

    def _paint_surface(self, p: QPainter, r: QRectF, radius: float, fill: QColor) -> None:
        """OLED surface: near-black fill, a faint sheen on top and a hairline that catches light above."""
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fill)
        p.drawRoundedRect(r, radius, radius)
        sheen = QLinearGradient(r.topLeft(), QPointF(r.left(), r.top() + min(r.height(), 30)))
        sheen.setColorAt(0.0, QColor(255, 255, 255, 13))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setBrush(QBrush(sheen))
        p.drawRoundedRect(r, radius, radius)
        rim = QLinearGradient(r.topLeft(), r.bottomLeft())
        rim.setColorAt(0.0, QColor(255, 255, 255, 52))
        rim.setColorAt(0.5, QColor(255, 255, 255, 18))
        rim.setColorAt(1.0, QColor(255, 255, 255, 10))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QBrush(rim), 1.0))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), radius - 0.5, radius - 0.5)

    def _paint_body(self, p: QPainter, r: QRectF, radius: float) -> None:
        if self.style == "glow":
            self._paint_glow_ring(p, r, radius)
            return
        if self.style == "island":
            self._paint_shadow(p, r, radius, blur=14, dy=6, opacity=0.7)
            self._paint_surface(p, r, radius, QColor(0, 0, 0))
            return
        self._paint_shadow(p, r, radius)
        self._paint_surface(p, r, radius, BODY)

    def _paint_bars(self, p: QPainter, r: QRectF, right: float | None = None,
                    color: QColor | None = None, max_h: float = 22.0, mid: float | None = None) -> None:
        bar_w, gap = (3.0, 3.6) if right is None else (2.5, 2.6)
        total = N_BARS * bar_w + (N_BARS - 1) * gap
        x0 = r.center().x() - total / 2 if right is None else right - total
        mid = r.top() + PILL_H / 2 if mid is None else mid
        alpha = 245 if self.state == "listening" else 150
        top = QColor(color or QColor(255, 255, 255))
        bottom = QColor(top) if color is None else QColor("#FF5C8A")    # accent bars run orange -> pink
        top.setAlpha(alpha)
        bottom.setAlpha(int(alpha * (0.72 if color is None else 1.0)))
        p.setPen(Qt.PenStyle.NoPen)
        for i, v in enumerate(self.bars):
            h = max(bar_w, v * max_h)
            rect = QRectF(x0 + i * (bar_w + gap), mid - h / 2, bar_w, h)
            g = QLinearGradient(rect.topLeft(), rect.bottomLeft())
            g.setColorAt(0.0, top)
            g.setColorAt(1.0, bottom)
            p.setBrush(QBrush(g))
            p.drawRoundedRect(rect, bar_w / 2, bar_w / 2)

    def _paint_caption(self, p: QPainter, box: QRectF, text: str, bold: bool = False, center: bool = False,
                       color: QColor | None = None) -> None:
        """One line of live caption; when it's too long, the newest words stay in view."""
        font = _font(9.5 if bold else 10, QFont.Weight.Medium if bold else QFont.Weight.Normal)
        p.setFont(font)
        p.setPen(color or TEXT)
        shown = QFontMetricsF(font).elidedText(text, Qt.TextElideMode.ElideLeft, max(10.0, box.width()))
        align = Qt.AlignmentFlag.AlignCenter if center else Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        p.drawText(box, align, shown)

    def set_caption(self, text: str) -> None:
        if self.state not in ("listening", "transcribing") or self.compact_text:
            return                     # split text: your words are in the top subtitles instead
        old, new = self.caption.split(), text.split()
        same = 0
        while same < min(len(old), len(new)) and old[same] == new[same]:
            same += 1
        # Words that survived a re-read are settled; the last word is always still being heard.
        settled = min(same, max(0, len(new) - 1))
        self.caption = " ".join(new)
        self._caption_stable = len(" ".join(new[:settled]))
        _layout, full_h, line_h = _text_layout(self.caption, self._caption_font(), self._caption_text_w())
        self._caption_lines = max(self._caption_lines, min(CAPTION_LINES, round(full_h / line_h)))
        self._relayout()
        self.update()

    def _caption_font(self) -> QFont:
        return _font(10.5)

    def _caption_text_w(self) -> float:
        return min(CAPTION_CARD_W, TOAST_MAX_W) - 2 * CAPTION_PAD

    def _caption_size(self) -> tuple[float, float]:
        line_h = QFontMetricsF(self._caption_font()).height()
        return (min(CAPTION_CARD_W, TOAST_MAX_W),
                CAPTION_PAD + CAPTION_ROW + 8 + self._caption_lines * line_h + CAPTION_PAD - 2)

    def _paint_caption_card(self, p: QPainter, r: QRectF) -> None:
        """Dictation box: waveform + 'Listening' on top, your words below (settled white, newest grey)."""
        row_mid = r.top() + CAPTION_PAD + CAPTION_ROW / 2
        left = r.left() + CAPTION_PAD
        if self.style == "swarm":
            self._paint_swarm(p, QRectF(left, row_mid - 13, 26, 26), "tight")
            label_x = left + 36
        elif self.style == "orb":
            loud = _clamp01(self.level * 1.6) if self.state == "listening" else 0.25
            self._paint_orb(p, QPointF(left + 10, row_mid), 8.5 + 2.0 * loud, energy=0.3 + 0.7 * loud,
                            speed=1.0 + 2.5 * loud, halo=0.4 + 0.3 * loud)
            label_x = left + 30
        else:
            self._paint_bars(p, r, right=left + BARS_COMPACT_W, max_h=14.0, mid=row_mid,
                             color=self.accent if self.style == "island" else None)
            label_x = left + BARS_COMPACT_W + 10
        p.setFont(_font(8.5, QFont.Weight.Medium))
        p.setPen(TEXT_DIM)
        p.drawText(QRectF(label_x, row_mid - 10, 160, 20), Qt.AlignmentFlag.AlignVCenter,
                   "Listening" if self.state == "listening" else "Got it")
        area = QRectF(left, r.top() + CAPTION_PAD + CAPTION_ROW + 8, r.width() - 2 * CAPTION_PAD,
                      r.bottom() - CAPTION_PAD + 2 - (r.top() + CAPTION_PAD + CAPTION_ROW + 8))
        if area.height() < 4:
            return
        settled = QTextCharFormat()
        settled.setForeground(TEXT)
        fresh = QTextCharFormat()
        fresh.setForeground(QColor(158, 158, 172))
        ranges = []
        for start, length, fmt in ((0, self._caption_stable, settled),
                                   (self._caption_stable, len(self.caption) - self._caption_stable, fresh)):
            if length > 0:
                fr = QTextLayout.FormatRange()
                fr.start, fr.length, fr.format = start, length, fmt
                ranges.append(fr)
        layout, full_h, _line_h = _text_layout(self.caption, self._caption_font(), area.width(), ranges)
        scroll = max(0.0, full_h - area.height())          # newest line stays in view
        dpr = self.devicePixelRatioF()
        img = QImage(int(area.width() * dpr) + 2, int(area.height() * dpr) + 2,
                     QImage.Format.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(dpr)
        img.fill(Qt.GlobalColor.transparent)
        q = QPainter(img)
        q.setRenderHints(p.renderHints())
        layout.draw(q, QPointF(0, -scroll))
        if scroll > 0.5:                                    # older lines fade out at the top
            q.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
            fade = QLinearGradient(QPointF(0, 0), QPointF(0, min(18.0, area.height())))
            fade.setColorAt(0.0, QColor(0, 0, 0, 0))
            fade.setColorAt(1.0, QColor(0, 0, 0, 255))
            q.fillRect(QRectF(0, 0, area.width() + 2, area.height() + 2), QBrush(fade))
        q.end()
        p.drawImage(area.topLeft(), img)

    def _paint_spinner(self, p: QPainter, c: QPointF) -> None:
        """A comet-tail spinner: the arc fades from white to nothing."""
        rect = QRectF(c.x() - 6.5, c.y() - 6.5, 13, 13)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 30), 2.0))
        p.drawEllipse(rect)
        head = (-self.phase * 380) % 360
        g = QConicalGradient(c, head)
        g.setColorAt(0.0, QColor(255, 255, 255, 255))
        g.setColorAt(0.75, QColor(255, 255, 255, 0))
        g.setColorAt(1.0, QColor(255, 255, 255, 255))
        p.setPen(QPen(QBrush(g), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(rect, int(head * 16), int(-270 * 16))

    def _glow_angle(self) -> float:
        # Fast while you talk (faster when you're loud), slower while it works, slow on a result.
        if self.state == "listening":
            speed = 120 + 220 * _clamp01(self.level * 1.5)
        elif self.state in BUSY_STATES or self.state == "transcribing":
            speed = 55
        else:
            speed = 25
        now = self.phase
        dt = max(0.0, min(0.1, now - getattr(self, "_glow_t", now)))
        self._glow_t = now
        self._glow_deg = (getattr(self, "_glow_deg", 0.0) + speed * dt) % 360
        return self._glow_deg

    def _paint_glow_ring(self, p: QPainter, r: QRectF, radius: float) -> None:
        """Glow ring: an OLED capsule in a crisp, turning rainbow ring with a smooth blurred halo."""
        angle = self._glow_angle()
        listening = self.state == "listening"
        loud = _clamp01(self.level * 1.6) if listening else 0.0
        halo = (0.78 + 0.22 * loud) if listening else 0.6

        def conic(alpha: float) -> QConicalGradient:
            g = QConicalGradient(r.center(), angle)
            for pos, col in GLOW_STOPS:
                c = QColor(col)
                c.setAlphaF(_clamp01(alpha))
                g.setColorAt(pos, c)
            return g

        self._paint_shadow(p, r, radius, blur=16, dy=8, opacity=0.55)
        # Halo: a blurred capsule mask (cached), tinted by the turning gradient.
        mask, m = fx.soft_rrect(int(round(r.width())), int(round(r.height())), round(radius, 1), 15,
                                (255, 255, 255), 1.0, 4.0)
        glow = mask.copy()
        gp = QPainter(glow)
        gp.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        gp.translate(m - r.left(), m - r.top())
        gp.fillRect(QRectF(r.left() - m, r.top() - m, glow.width(), glow.height()), QBrush(conic(1.0)))
        gp.end()
        p.save()
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)     # light adds up: a real bloom
        p.setOpacity(halo)
        p.drawImage(QPointF(r.left() - m, r.top() - m), glow)
        p.restore()
        # The ring itself: crisp, 1.5 px, then the black capsule inside it.
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(conic(1.0)))
        p.drawRoundedRect(r, radius, radius)
        inset = 1.6 if listening or self.state in BUSY_STATES or self.state == "transcribing" else 1.2
        inner = r.adjusted(inset, inset, -inset, -inset)
        self._paint_surface(p, inner, radius - inset, QColor(6, 6, 9))

    def _paint_swarm(self, p: QPainter, area: QRectF, mode: str) -> None:
        """Swarm: points of light with trails.

        cloud: listening, a murmuration that breathes with your voice.
        tight: working, an orbiting loader around the status dot.
        rest:  answering, a few lights travelling round the card's edge.
        """
        t = self.phase
        p.save()
        if mode == "cloud":
            c = QPointF(area.center().x(), area.center().y() - 16)
            # A dark plate keeps the light readable over bright wallpapers.
            plate, m = fx.soft_rrect(250, 56, 28.0, 30, (0, 0, 0), 0.34)
            p.drawImage(QPointF(c.x() - 125 - m, c.y() - 28 - m), plate)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        loud = _clamp01(self.level * 1.6)
        if mode == "cloud":
            rx, ry = 118 * (0.82 + 0.3 * loud), 30 * (0.82 + 0.35 * loud)
            speed = 0.55 + 0.9 * loud
        trail = {"cloud": 7, "tight": 6, "rest": 7}[mode]
        path = self._card_path(area) if mode == "rest" else None
        parts = self._particles if mode == "cloud" else self._particles[: (6 if mode == "tight" else 7)]
        for k, pt in enumerate(parts):
            for j in range(trail, -1, -1):              # trail first, head last (brightest)
                tt = t - j * {"cloud": 0.022, "tight": 0.02, "rest": 0.05}[mode]
                if mode == "cloud":
                    th = pt.offset + tt * speed * (0.6 + pt.period * 0.25)
                    x = c.x() + rx * (0.68 * math.sin(th) + 0.32 * math.sin(2.3 * th + pt.x1 * 3))
                    y = c.y() + ry * (0.62 * math.cos(1.3 * th + pt.y1 * 3) + 0.38 * math.sin(0.7 * th + pt.x2))
                    size = (5.0 + 7.0 * pt.depth)
                elif mode == "tight":                        # six lights on one clean orbit
                    th = k * (2 * math.pi / 6) + tt * 3.4
                    x = area.center().x() + 8.5 * math.cos(th)
                    y = area.center().y() + 8.5 * math.sin(th)
                    size = 4.2
                else:
                    f = (pt.offset / (2 * math.pi) + tt * 0.07 * (0.7 + 0.3 * pt.depth)) % 1.0
                    pos = path.pointAtPercent(f)
                    x, y = pos.x(), pos.y()
                    size = 4.0 + 4.0 * pt.depth
                fade = (1.0 - j / (trail + 1)) ** 1.6
                depth = 1.0 if mode == "tight" else (0.35 + 0.65 * pt.depth)
                alpha = fade * depth * (0.75 if mode == "rest" else 1.0)
                s = size * (1.0 - 0.45 * j / (trail + 1)) * 2.4
                p.setOpacity(_clamp01(alpha))
                p.drawImage(QRectF(x - s / 2, y - s / 2, s, s), fx.bloom_sprite(pt.color))
        p.restore()

    def _card_path(self, r: QRectF) -> QPainterPath:
        radius = r.height() / 2 if r.height() <= PILL_H + 4.5 else CARD_RADIUS
        path = QPainterPath()
        path.addRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)
        return path

    def _paint_dot(self, p: QPainter, c: QPointF, color: QColor, pulse: bool) -> None:
        p.setPen(Qt.PenStyle.NoPen)
        if pulse:
            for k in (0.0, 0.5):
                frac = (self.phase * 0.85 + k) % 1.0
                ring = QColor(color)
                ring.setAlpha(int(110 * (1 - frac)))
                p.setBrush(ring)
                p.drawEllipse(c, 4 + 9 * frac, 4 + 9 * frac)
        glow = QRadialGradient(c, 9)
        g = QColor(color)
        g.setAlpha(90)
        glow.setColorAt(0.0, g)
        glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setBrush(QBrush(glow))
        p.drawEllipse(c, 9, 9)
        p.setBrush(color)
        p.drawEllipse(c, 4, 4)

    def _paint_icon(self, p: QPainter, c: QPointF, state: str) -> None:
        if self.style == "orb":
            self._paint_orb_icon(p, c, state)
            return
        if state in BUSY_STATES and self.style == "island":
            self._paint_spinner(p, c)
            return
        if state in BUSY_STATES and self.style == "swarm":
            self._paint_swarm(p, QRectF(c.x() - 15, c.y() - 15, 30, 30), "tight")
            return
        if state in BUSY_STATES or state == "ready":
            self._paint_dot(p, c, self.accent, pulse=state in BUSY_STATES)
            return
        color = STATUS_COLOR.get(state, TEXT_DIM)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        if state == "stopped":
            p.drawRoundedRect(QRectF(c.x() - 5, c.y() - 5, 10, 10), 2.5, 2.5)
            return
        p.drawEllipse(c, 8, 8)
        ink = QColor(14, 14, 17)
        p.setPen(QPen(ink, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        if state == "done":
            path = QPainterPath(QPointF(c.x() - 3.4, c.y() + 0.2))
            path.lineTo(c.x() - 0.9, c.y() + 2.7)
            path.lineTo(c.x() + 3.6, c.y() - 2.6)
            p.drawPath(path)
        elif state in ("question", "confirm"):
            p.setFont(_font(8.5, QFont.Weight.Bold))
            p.drawText(QRectF(c.x() - 8, c.y() - 8, 16, 16), Qt.AlignmentFlag.AlignCenter,
                       "?" if state == "question" else "!")
        else:
            p.drawLine(QPointF(c.x() - 2.7, c.y() - 2.7), QPointF(c.x() + 2.7, c.y() + 2.7))
            p.drawLine(QPointF(c.x() + 2.7, c.y() - 2.7), QPointF(c.x() - 2.7, c.y() + 2.7))

    # ------------------------------------------------------------------ orb
    def _orb_canvas(self, px: int) -> QImage:
        """A reusable scratch image for compositing the orb (no allocation per frame)."""
        img = self._orb_layer
        if img is None or img.width() != px:
            img = self._orb_layer = QImage(px, px, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        return img

    def _paint_orb(self, p: QPainter, c: QPointF, radius: float, *, energy: float, speed: float,
                   halo: float = 0.5, colors: tuple[str, ...] = ORB_COLORS, toward: QPointF | None = None,
                   glyph: str = "") -> None:
        """The orb: dark glass with coloured light swirling inside it.

        energy (0..1): how bright and full the inner light is. speed: how fast it swirls.
        halo: the light it casts around itself. toward: a point it leans its light at (the pointer).
        """
        t = self.phase
        dpr = max(1.0, self.devicePixelRatioF())
        px = max(12, int(math.ceil(radius * 2 * dpr)))
        size = float(px)
        bucket = 64 if px <= 48 else 128 if px <= 112 else 256
        smooth = QPainter.RenderHint.SmoothPixmapTransform
        if halo > 0.01:
            hs = radius * (3.4 + 1.4 * energy)
            p.save()
            p.setRenderHint(smooth)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
            p.setOpacity(_clamp01(halo * (0.55 + 0.45 * energy)))
            p.drawImage(QRectF(c.x() - hs / 2, c.y() - hs / 2, hs, hs), fx.orb_halo(colors[0]))
            if len(colors) > 1:                      # a second, offset tint so the halo isn't one flat colour
                p.setOpacity(_clamp01(halo * 0.45 * energy))
                drift = radius * 0.35
                p.drawImage(QRectF(c.x() - hs * 0.42 + drift * math.cos(t * 0.5), c.y() - hs * 0.42
                                   + drift * math.sin(t * 0.4), hs * 0.84, hs * 0.84), fx.orb_halo(colors[1]))
            p.restore()
        img = self._orb_canvas(px)
        q = QPainter(img)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        q.setRenderHint(smooth)
        full = QRectF(0, 0, size, size)
        q.drawImage(full, fx.orb_shell(bucket, colors[0]))
        q.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        for k, col in enumerate(colors[:3]):
            ang = t * speed * (0.8 + 0.31 * k) + k * 2.09
            orbit = size * (0.25 + 0.06 * math.sin(t * 0.73 + k * 1.3))
            bx = size / 2 + orbit * math.cos(ang)
            by = size * 0.56 + orbit * 0.8 * math.sin(ang)
            bs = size * (0.78 + 0.14 * math.sin(t * 1.27 + k * 1.7)) * (0.85 + 0.3 * energy)
            q.setOpacity(_clamp01(0.34 + 0.46 * energy))
            q.drawImage(QRectF(bx - bs / 2, by - bs / 2, bs, bs), fx.orb_blob(col))
        cs = size * (0.42 + 0.3 * energy)
        q.setOpacity(_clamp01(0.08 + 0.34 * energy))
        q.drawImage(QRectF(size / 2 - cs / 2, size * 0.6 - cs / 2, cs, cs), fx.orb_blob(ORB_CORE))
        q.setOpacity(1.0)
        q.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        q.drawImage(full, fx.orb_disk(bucket))
        q.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        q.drawImage(full, fx.orb_specular(bucket))
        if glyph:
            self._paint_orb_glyph(q, QPointF(size / 2, size / 2), size / 2, glyph)
        q.end()
        p.save()
        p.setRenderHint(smooth)
        p.drawImage(QRectF(c.x() - radius, c.y() - radius, 2 * radius, 2 * radius), img)
        if toward is not None:
            dx, dy = toward.x() - c.x(), toward.y() - c.y()
            dist = math.hypot(dx, dy)
            if dist > radius:
                ux, uy = dx / dist, dy / dist
                pulse = 0.5 + 0.5 * math.sin(t * 6.0)
                p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
                for j, (reach, size_k, alpha) in enumerate(((1.0, 1.15, 0.95), (1.55, 0.8, 0.55),
                                                            (2.1, 0.55, 0.3))):
                    out = radius * (reach + 0.35 * pulse * (j + 1) / 3)
                    s = radius * size_k * (0.85 + 0.3 * pulse)
                    p.setOpacity(_clamp01(alpha * (0.55 + 0.45 * pulse)))
                    p.drawImage(QRectF(c.x() + ux * out - s / 2, c.y() + uy * out - s / 2, s, s),
                                fx.bloom_sprite(colors[0]))
        p.restore()

    def _paint_orb_glyph(self, q: QPainter, c: QPointF, r: float, glyph: str) -> None:
        """A status mark engraved on the glass (done, question, problem, stopped)."""
        ink = QColor(255, 255, 255, 235)
        w = max(1.4, r * 0.2)
        q.setPen(QPen(ink, w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        q.setBrush(Qt.BrushStyle.NoBrush)
        k = r * 0.42
        if glyph == "done":
            path = QPainterPath(QPointF(c.x() - k, c.y() + 0.05 * k))
            path.lineTo(c.x() - 0.3 * k, c.y() + 0.72 * k)
            path.lineTo(c.x() + k, c.y() - 0.62 * k)
            q.drawPath(path)
        elif glyph == "stop":
            q.setPen(Qt.PenStyle.NoPen)
            q.setBrush(ink)
            q.drawRoundedRect(QRectF(c.x() - 0.7 * k, c.y() - 0.7 * k, 1.4 * k, 1.4 * k), 0.3 * k, 0.3 * k)
        elif glyph in ("?", "!"):
            f = _font(max(6.0, r * 0.62), QFont.Weight.Bold)
            f.setPixelSize(max(6, int(r * 1.05)))
            q.setFont(f)
            q.setPen(ink)
            q.drawText(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, glyph)
        else:
            q.drawLine(QPointF(c.x() - 0.75 * k, c.y() - 0.75 * k), QPointF(c.x() + 0.75 * k, c.y() + 0.75 * k))
            q.drawLine(QPointF(c.x() + 0.75 * k, c.y() - 0.75 * k), QPointF(c.x() - 0.75 * k, c.y() + 0.75 * k))

    def _orb_tint(self, state: str) -> tuple[str, ...]:
        base = STATUS_COLOR.get(state, TEXT_DIM) if state != "confirm" else QColor("#FFB84C")
        return (base.name(), base.lighter(125).name(), base.darker(130).name())

    def _paint_orb_icon(self, p: QPainter, c: QPointF, state: str) -> None:
        t = self.phase
        if state == "thinking":
            self._paint_orb(p, c, 11.0, energy=0.55 + 0.2 * math.sin(t * 2.2), speed=2.8, halo=0.55)
        elif state == "acting":
            pointer = QPointF(self.mapFromGlobal(QCursor.pos()))
            self._paint_orb(p, c, 11.0, energy=0.7, speed=1.8, halo=0.6, toward=pointer)
        elif state == "observing":
            self._paint_orb(p, c, 11.0, energy=0.45 + 0.15 * math.sin(t * 3.0), speed=1.1, halo=0.45)
        elif state == "ready":
            self._paint_orb(p, c, 10.0, energy=0.35, speed=0.6, halo=0.35)
        else:
            glyph = {"done": "done", "question": "?", "confirm": "!", "stopped": "stop"}.get(state, "x")
            self._paint_orb(p, c, 10.5, energy=0.5, speed=0.5, halo=0.4, colors=self._orb_tint(state),
                            glyph=glyph)

    def _orb_rest_center(self, r: QRectF) -> QPointF:
        return QPointF(r.center().x(), r.center().y())

    def _paint_orb_rest(self, p: QPainter, r: QRectF) -> None:
        """At rest: a small orb that breathes slowly."""
        breath = 0.5 + 0.5 * math.sin(self.phase * 1.5)
        c = self._orb_rest_center(r)
        self._paint_orb(p, c, ORB_REST_RADIUS * (0.96 + 0.06 * breath), energy=0.18 + 0.17 * breath,
                        speed=0.35, halo=0.28 + 0.2 * breath)

    def _start_breathing(self) -> None:
        """Breathe for a while after the orb comes to rest (or the pointer leaves it), then hold still."""
        if self.style == "orb" and self.idle_handle and not self.suppressed and self.state == "idle":
            self._breath_until = time.monotonic() + BREATH_S
            if not self._breath.isActive():
                self._breath.start()

    def _breathe(self) -> None:
        if (self.state != "idle" or self.hover or self.style != "orb" or not self.isVisible()
                or self.suppressed or time.monotonic() > self._breath_until):
            self._breath.stop()
            return
        self.phase = time.perf_counter() - self._t0
        c = self._orb_rest_center(self._pill_rect())
        reach = ORB_REST_RADIUS * 3.0
        self.update(QRectF(c.x() - reach, c.y() - reach, 2 * reach, 2 * reach).toAlignedRect())

    def _paint_orb_listener(self, p: QPainter, r: QRectF) -> None:
        """Listening: a bigger orb that swells and brightens with your voice, with ripples on loud words."""
        t = self.phase
        listening = self.state == "listening"
        loud = _clamp01(self.level * 1.6) if listening else 0.0
        c = QPointF(r.center().x(), r.center().y() - 4)
        plate, m = fx.soft_rrect(72, 72, 36.0, 22, (0, 0, 0), 0.42)
        p.drawImage(QPointF(c.x() - 36 - m, c.y() - 36 - m), plate)
        if listening:
            p.save()
            p.setBrush(Qt.BrushStyle.NoBrush)
            for k in range(2):                        # ripples travel out faster and brighter as you speak
                f = (t * (0.5 + 0.8 * loud) + k / 2) % 1.0
                ring = QColor(ORB_COLORS[k % len(ORB_COLORS)])
                ring.setAlpha(int(60 * math.sin(math.pi * f) * (1 - f) * (0.15 + 0.85 * loud)))
                p.setPen(QPen(ring, 1.0))
                rad = 22 + 24 * f
                p.drawEllipse(c, rad, rad)
            p.restore()
            radius = 16.0 + 6.0 * loud + 0.8 * math.sin(t * 2.0)
            self._paint_orb(p, c, radius, energy=0.35 + 0.65 * loud, speed=1.0 + 3.0 * loud,
                            halo=0.55 + 0.45 * loud)
        else:                                         # transcribing: gathers in, swirling fast
            pulse = 0.5 + 0.5 * math.sin(t * 5.0)
            self._paint_orb(p, c, 14.5 + 1.2 * pulse, energy=0.5 + 0.2 * pulse, speed=4.0, halo=0.5)

    def _paint_status(self, p: QPainter, r: QRectF) -> None:
        mid = r.top() + PILL_H / 2
        self._paint_icon(p, QPointF(r.left() + 22, mid), self.state)
        text_left = r.left() + 40
        chip_w = 0.0
        if self.state == "thinking" and self.model_chip:
            chip_w = self._paint_chip(p, r, self.model_chip)
        if self._tools_visible():
            r = r.adjusted(0, 0, 0, -TOOLS_H)
            p.setPen(QPen(HAIRLINE, 1))
            p.drawLine(QPointF(r.left() + 16, r.bottom()), QPointF(r.right() - 16, r.bottom()))
        main = self.headline or self.subline
        is_dim = not self.headline
        font = self._text_font()
        p.setFont(font)
        if self.compact_text and self._is_toast() and not main:
            # Split mode: the reply is in the top bar. While the buttons show, say which command this was
            # (the bar doesn't) instead of leaving the row empty.
            if self._tools_visible() and self._result_command:
                avail = max(0.0, r.right() - 18 - text_left)
                p.setPen(TEXT_DIM)
                p.drawText(QRectF(text_left, r.top(), avail, PILL_H), Qt.AlignmentFlag.AlignVCenter,
                           QFontMetricsF(font).elidedText(f"\u201c{self._result_command}\u201d",
                                                          Qt.TextElideMode.ElideRight, avail))
            return
        if is_dim:
            # Shimmer sweeping across "Thinking..." / "Looking...".
            avail = r.right() - 18 - text_left - chip_w
            grad = QLinearGradient(QPointF(text_left, 0), QPointF(text_left + max(avail, 1.0), 0))
            pos = (self.phase * 0.6) % 1.4 - 0.2
            grad.setColorAt(_clamp01(pos - 0.22), TEXT_DIM)
            grad.setColorAt(_clamp01(pos), TEXT)
            grad.setColorAt(_clamp01(pos + 0.22), TEXT_DIM)
            p.setPen(QPen(QBrush(grad), 1))
        else:
            p.setPen(TEXT)

        if self.state in ("acting", "observing") and self.steps:
            fm = QFontMetricsF(font)
            count = sum(step.status == "done" for step in self.steps)
            total = len(self.steps)
            track = QRectF(r.left() + 16, r.top() + PILL_H, max(1, r.width() - 32), 3)
            p.fillRect(track, QColor("#303037"))
            p.fillRect(QRectF(track.x(), track.y(), track.width() * count / total, 3), self.accent)
            p.setPen(TEXT_DIM)
            p.setFont(_font(9, QFont.Weight.DemiBold))
            p.drawText(QRectF(r.right() - 140, r.top(), 60, PILL_H), Qt.AlignmentFlag.AlignCenter, f"{count} / {total}")
            p.setFont(font)
            p.setPen(TEXT)
            avail = max(0, r.right() - 145 - text_left)
            p.drawText(QRectF(text_left, r.top(), avail, PILL_H), Qt.AlignmentFlag.AlignVCenter,
                       fm.elidedText(main, Qt.TextElideMode.ElideRight, avail))
            self._paint_steps(p, r)
            return

        _w, text_w, _text_h, line_h = self._text_box()
        pad = (PILL_H - line_h) / 2
        # While the pill is still growing or shrinking its text box is the final size: never let the text
        # run under the model chip or past the pill's edge in the meantime.
        room = max(0.0, r.right() - 18 - text_left - chip_w)
        visible = QRectF(text_left, r.top() + pad, min(text_w + 2, room), max(line_h, r.height() - 2 * pad))
        layout, full_h, _ = _text_layout(main, font, text_w)
        scroll = self._scroll
        if self.state in BUSY_STATES:
            scroll = max(0.0, full_h - visible.height())   # streaming text: keep the newest line in view
        p.save()
        p.setClipRect(visible.adjusted(-2, -1, 2, 1))
        layout.draw(p, QPointF(visible.left(), visible.top() - scroll))
        p.restore()
        if self._is_toast():
            # Fade the clipped edges so it reads as "scroll for more".
            body = QColor(BODY)
            clear = QColor(BODY.red(), BODY.green(), BODY.blue(), 0)
            p.setPen(Qt.PenStyle.NoPen)
            if full_h - scroll > visible.height() + 1:
                fade = QLinearGradient(QPointF(0, visible.bottom() - 18), QPointF(0, visible.bottom() + 1))
                fade.setColorAt(0.0, clear)
                fade.setColorAt(1.0, body)
                p.setBrush(QBrush(fade))
                p.drawRect(QRectF(visible.left() - 2, visible.bottom() - 18, visible.width() + 4, 19))
            if scroll > 0.5:
                fade = QLinearGradient(QPointF(0, visible.top() - 1), QPointF(0, visible.top() + 16))
                fade.setColorAt(0.0, body)
                fade.setColorAt(1.0, clear)
                p.setBrush(QBrush(fade))
                p.drawRect(QRectF(visible.left() - 2, visible.top() - 1, visible.width() + 4, 17))

    def _paint_chip(self, p: QPainter, r: QRectF, text: str) -> float:
        p.setFont(_font(7.5, QFont.Weight.DemiBold))
        fm = QFontMetricsF(p.font())
        w = fm.horizontalAdvance(text) + 14
        chip = QRectF(r.right() - 12 - w, r.top() + (PILL_H - 20) / 2, w, 20)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 14))
        p.drawRoundedRect(chip, 10, 10)
        p.setPen(TEXT_DIM)
        p.drawText(chip, Qt.AlignmentFlag.AlignCenter, text)
        return w + 12

    def _paint_keycap(self, p: QPainter, r: QRectF, text: str) -> None:
        p.setFont(_font(7.5, QFont.Weight.DemiBold))
        w = QFontMetricsF(p.font()).horizontalAdvance(text) + 14
        cap = QRectF(r.right() - 12 - w, r.center().y() - 10, w, 20)
        p.setPen(QPen(QColor(255, 255, 255, 30), 1))
        p.setBrush(QColor(255, 255, 255, 10))
        p.drawRoundedRect(cap, 6, 6)
        p.setPen(TEXT_DIM)
        p.drawText(cap, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_confirm(self, p: QPainter, r: QRectF) -> None:
        self._paint_icon(p, QPointF(r.left() + 24, r.top() + 24), "confirm")
        p.setFont(_font(10.5, QFont.Weight.DemiBold))
        p.setPen(TEXT)
        fm = QFontMetricsF(p.font())
        p.drawText(QRectF(r.left() + 42, r.top() + 10, r.width() - 60, 28), Qt.AlignmentFlag.AlignVCenter,
                   fm.elidedText(self.headline, Qt.TextElideMode.ElideRight, r.width() - 60))
        p.setFont(_font(9.5))
        p.setPen(TEXT_DIM)
        p.drawText(QRectF(r.left() + 42, r.top() + 38, r.width() - 60, 34),
                   int(Qt.AlignmentFlag.AlignLeft) | int(Qt.TextFlag.TextWordWrap), self.subline)

    def _paint_steps(self, p: QPainter, r: QRectF) -> None:
        p.setFont(_font(9.5))
        fm = QFontMetricsF(p.font())
        steps = self.steps
        start = 0
        running = next((i for i, s in enumerate(steps) if s.status == "running"), None)
        if len(steps) > MAX_STEPS_SHOWN and running is not None:
            start = max(0, min(running - 2, len(steps) - MAX_STEPS_SHOWN))
        if running is None and len(steps) > MAX_STEPS_SHOWN:
            start = max(0, sum(step.status == "done" for step in steps) - MAX_STEPS_SHOWN)
        for row, step in enumerate(steps[start:start + MAX_STEPS_SHOWN]):
            y = r.top() + PILL_H + 6 + row * STEP_ROW
            self._paint_step_icon(p, QPointF(r.left() + 22, y + STEP_ROW / 2), step.status)
            p.setPen(TEXT if step.status in ("running", "done") else TEXT_DIM)
            avail = r.width() - 62
            p.drawText(QRectF(r.left() + 40, y, avail, STEP_ROW), Qt.AlignmentFlag.AlignVCenter,
                       fm.elidedText(step.label, Qt.TextElideMode.ElideRight, avail))

    def _paint_step_icon(self, p: QPainter, c: QPointF, status: str) -> None:
        p.setBrush(Qt.BrushStyle.NoBrush)
        if status == "running":
            p.setPen(QPen(QColor(255, 255, 255, 40), 1.6))
            p.drawEllipse(c, 5.5, 5.5)
            p.setPen(QPen(self.accent, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            start = int(-self.phase * 360 * 1.4) % 360
            p.drawArc(QRectF(c.x() - 5.5, c.y() - 5.5, 11, 11), start * 16, 100 * 16)
        elif status == "done":
            p.setPen(QPen(GREEN, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            path = QPainterPath(QPointF(c.x() - 4, c.y()))
            path.lineTo(c.x() - 1.2, c.y() + 2.8)
            path.lineTo(c.x() + 4.2, c.y() - 3.2)
            p.drawPath(path)
        elif status in ("error", "denied"):
            p.setPen(QPen(RED if status == "error" else AMBER, 1.8, Qt.PenStyle.SolidLine,
                          Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(c.x() - 3, c.y() - 3), QPointF(c.x() + 3, c.y() + 3))
            p.drawLine(QPointF(c.x() + 3, c.y() - 3), QPointF(c.x() - 3, c.y() + 3))
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 50))
            p.drawEllipse(c, 2.2, 2.2)


STYLES = ("refined", "glow", "edge", "island", "swarm", "orb")
BARS_COMPACT_W = N_BARS * 2.5 + (N_BARS - 1) * 2.6      # the waveform beside a live caption
CAPTION_CARD_W = 460.0     # live captions: one steady width, like a chat app's dictation box
CAPTION_LINES = 3          # ...growing a line at a time up to this many, newest at the bottom
CAPTION_PAD = 16.0
CAPTION_ROW = 18.0         # waveform + "Listening" row above the words
GLOW_STOPS = ((0.0, "#FF5C8A"), (0.2, "#FF8A4C"), (0.4, "#FFD36B"), (0.6, "#4CD9FF"), (0.8, "#7A5CFF"),
              (1.0, "#FF5C8A"))
SWARM_COLORS = ("#FF8A4C", "#FF5C8A", "#FFC86B", "#4CD9FF", "#8C6BFF", "#FF7AD9")


@dataclass(frozen=True)
class _Particle:
    x1: float
    y1: float
    x2: float
    y2: float
    period: float
    offset: float
    size: float
    color: str
    depth: float = 1.0


def _make_particles(n: int) -> list[_Particle]:
    import random  # noqa: PLC0415

    rnd = random.Random(4)                                   # the same swarm every time
    return [_Particle(rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1),
                      rnd.uniform(0.6, 1.6), rnd.uniform(0, 2 * math.pi), 3.0,
                      SWARM_COLORS[i % len(SWARM_COLORS)], rnd.uniform(0.25, 1.0) ** 0.8) for i in range(n)]


def _palette_at(f: float) -> QColor:
    """A colour from the glow palette (pink, orange, yellow, cyan, violet), blended, for f in 0..1."""
    stops = [QColor(c) for _pos, c in GLOW_STOPS]
    x = (f % 1.0) * (len(stops) - 1)
    i = int(x)
    a, b, t = stops[i], stops[min(i + 1, len(stops) - 1)], x - i
    return QColor(int(a.red() + (b.red() - a.red()) * t), int(a.green() + (b.green() - a.green()) * t),
                  int(a.blue() + (b.blue() - a.blue()) * t))


class _EdgeStrip(QWidget):
    """One edge of the screen-edge glow: a thin, click-through window kept out of screenshots.

    Colour flows continuously round the whole screen (each strip knows where along the
    perimeter it lies) and fades inward on a smooth exponential curve.
    """

    def __init__(self, side: str) -> None:
        super().__init__(None)
        self.side = side
        self.flow = 0.0                 # palette offset, animated
        self.strength = 1.0
        self.screen_w = 1920
        self.screen_h = 1080
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.Tool | Qt.WindowType.NoDropShadowWindowHint
                            | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._hwnd = 0

    def showEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().showEvent(event)
        hwnd = int(self.winId())
        if hwnd != self._hwnd and osc.IS_WINDOWS:
            self._hwnd = hwnd
            osc.set_no_activate(hwnd, True)
            osc.set_exclude_from_capture(hwnd, True)     # never in Claude's screenshots

    def _perimeter_span(self) -> tuple[float, float, bool]:
        """(start, length) of this strip along the screen's perimeter, clockwise from top-left."""
        w, h = float(self.screen_w), float(self.screen_h)
        return {"top": (0.0, w, True), "right": (w, h, False), "bottom": (w + h, w, True),
                "left": (2 * w + h, h, False)}[self.side]

    def paintEvent(self, _event) -> None:  # noqa: ANN001, N802 - Qt override
        p = QPainter(self)
        w, h = self.width(), self.height()
        start, length, horizontal = self._perimeter_span()
        per = 2.0 * (self.screen_w + self.screen_h)
        reverse = self.side in ("bottom", "left")                  # clockwise runs right->left, bottom->top
        # 1) colour flowing along the edge
        along = QLinearGradient(QPointF(0, 0), QPointF(w, 0) if horizontal else QPointF(0, h))
        for i in range(13):
            f = i / 12
            pos = start + (1 - f if reverse else f) * length
            along.setColorAt(f, _palette_at(pos / per * 2 + self.flow))
        p.fillRect(self.rect(), QBrush(along))
        # 2) fade inward from the screen edge (exponential: bright line, long soft falloff)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        a, b = {"top": ((0, 0), (0, h)), "bottom": ((0, h), (0, 0)),
                "left": ((0, 0), (w, 0)), "right": ((w, 0), (0, 0))}[self.side]
        fade = QLinearGradient(QPointF(*a), QPointF(*b))
        for i in range(10):
            x = i / 9
            fade.setColorAt(x, QColor(0, 0, 0, int(255 * self.strength * math.exp(-4.2 * x) * (1 - x * 0.15))))
        p.fillRect(self.rect(), QBrush(fade))
        p.end()


class EdgeGlow:
    """Screen-edge glow: four strips along the active screen's edges, colours flowing round."""

    THICK = 72

    def __init__(self) -> None:
        self.strips = {side: _EdgeStrip(side) for side in ("top", "bottom", "left", "right")}
        self.visible = False

    def show(self) -> None:
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        g, t = screen.geometry(), self.THICK
        geo = {"top": (g.left(), g.top(), g.width(), t), "bottom": (g.left(), g.bottom() - t + 1, g.width(), t),
               "left": (g.left(), g.top(), t, g.height()), "right": (g.right() - t + 1, g.top(), t, g.height())}
        for side, strip in self.strips.items():
            strip.screen_w, strip.screen_h = g.width(), g.height()
            strip.setGeometry(*geo[side])
            strip.show()
        self.visible = True

    def hide(self) -> None:
        for strip in self.strips.values():
            strip.hide()
        self.visible = False

    def animate(self, phase: float, level: float, listening: bool) -> None:
        if not self.visible:
            return
        flow = phase * (0.16 if listening else 0.06)
        strength = (0.62 + 0.38 * _clamp01(level * 1.6)) if listening else (0.42 + 0.12 * math.sin(phase * 2.6))
        for strip in self.strips.values():
            strip.flow, strip.strength = flow, strength
            strip.update()


def make_tray_icon_pixmap(size: int = 64) -> QPixmap:
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = QPointF(size / 2, size / 2)
    g = QRadialGradient(c, size * 0.46, QPointF(size * 0.38, size * 0.36))
    a, b, d = (QColor(x) for x in ACCENTS["default"])
    g.setColorAt(0.0, QColor(255, 255, 255))
    g.setColorAt(0.3, a)
    g.setColorAt(0.75, b)
    g.setColorAt(1.0, d)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(g))
    p.drawEllipse(c, size * 0.46, size * 0.46)
    p.end()
    return pix


class OverlayController(QObject):
    """Thread-safe facade used by the agent, voice listener and hotkeys."""

    _sig_state = Signal(str, dict)
    _sig_text = Signal(str)
    _sig_notice = Signal(str, str)
    _sig_plan = Signal(list)
    _sig_plan_add = Signal(str)
    _sig_click = Signal(int, int)
    _sig_followup = Signal(float)
    _sig_step = Signal(int, str)
    _sig_level = Signal(float)
    _sig_caption = Signal(str)
    _sig_confirm = Signal(str, str)
    _sig_command_bar = Signal(int)
    _sig_call = Signal(object)          # run a callable on the UI thread

    def __init__(self, accent: str, position: str, autohide_s: float,
                 on_command: Callable[[str], None], on_stop: Callable[[], None],
                 on_quit: Callable[[], None], on_open_logs: Callable[[], None],
                 confirm_flag: threading.Event | None = None,
                 idle_handle: bool = True, hint: str = "",
                 on_settings: Callable[[], None] | None = None,
                 on_update: Callable[[], None] | None = None, style: str = "refined",
                 text_surfaces: str = "split", marks_mode: str = "smart", text_scale: float = 1.0,
                 rect_source: Callable[[str], tuple[int, int, int, int] | None] | None = None) -> None:
        super().__init__()
        self.on_result: Callable[[str, str], None] | None = None   # e.g. read the result aloud
        self.on_confirm_needed: Callable[[str, str], None] | None = None
        self._sig_call.connect(lambda fn: fn())
        self.window = OverlayWindow(accent, position, autohide_s, idle_handle=idle_handle, hint=hint, style=style)
        self._position = position
        self._on_command = on_command
        self._confirm_event: threading.Event | None = None
        self._confirm_result = False
        self._confirm_lock = threading.Lock()
        self.confirm_flag = confirm_flag  # GlobalHotkeys.confirm_pending

        # One slot applies a state to the capsule and tells the top bar and the marks; states the capsule
        # changes by itself (Close, right-click, auto-hide) reach the same routing through state_changed.
        self._sig_state.connect(self._on_state)
        self.window.state_changed.connect(self._after_state)
        self._sig_notice.connect(self._show_notice)
        self._notice_gen = 0
        self._status_word = ""
        self._working = False             # a task is past its first action: one status word for all its turns
        self._intent_text = ""
        # Like Skydive: the top bar says what Skyfall is doing and why (your words, its intent, its
        # reply); marks pinned to the controls it acts on or points at say where. No pointer label.
        self.text_surfaces = text_surfaces
        self.subtitles: SubtitleBar | None = None
        self.click_ring = ClickRing(accent)
        self._intent_fresh = True
        if text_surfaces == "split":
            self.subtitles = SubtitleBar(accent)
            self.subtitles.scale = text_scale
            self.window.compact_text = True
            if position == "top_center":
                # The bar sits below the capsule, wherever the capsule's height is now (and follows it).
                self.window.layout_changed.connect(self._sync_bar_offset)
                self._sync_bar_offset()
            self._sig_text.connect(self._route_text)
            self._sig_caption.connect(self._route_caption)
            self._sig_followup.connect(self.subtitles.show_waiting)
        # On-screen marks (both layouts: a review card and "show me where" must work either way).
        self.marks = MarksLayer(accent, mode=marks_mode, scale=text_scale, avoid=self._mark_avoid)
        self.set_rect_source(rect_source)
        self.marks_mode = self.marks.mode
        self._shown = ShownMarks()
        self.marks.removed.connect(self._shown.remove)
        self.window.suppressed_changed.connect(self.marks.set_suppressed)
        if self.subtitles is not None:
            self.window.suppressed_changed.connect(self.subtitles.set_suppressed)    # game mode: no top bar
        self._last_idle_esc = 0.0
        self._last_ring = -1e9
        self._sig_click.connect(self._on_clicked)
        self._review_lock = threading.Lock()
        self._review_event: threading.Event | None = None
        self._review_result = True
        if text_surfaces != "split":
            self._sig_text.connect(self.window.append_text)     # split: Claude's words are the top bar's
        self._sig_plan.connect(self.window.set_plan)
        self._sig_plan_add.connect(self.window.add_step)
        self._sig_step.connect(self.window.set_step)
        self._sig_level.connect(self.window.push_level)
        self._sig_caption.connect(self.window.set_caption)
        self._sig_confirm.connect(self.window.show_confirm)
        self._sig_command_bar.connect(self.window.open_command_bar)
        self.window.stop_requested.connect(on_stop)
        self.window.command_submitted.connect(self._submitted)
        self.window.confirm_resolved.connect(self.resolve_confirm)

        self.tray = QSystemTrayIcon(QIcon(make_tray_icon_pixmap()))
        self.tray.setToolTip("Claude-Skyfall")
        menu = QMenu()
        act_cmd = QAction("Type a command…", menu)
        act_cmd.triggered.connect(lambda: self.open_command_bar(osc.foreground_window()))
        act_stop = QAction("Stop current task   Esc Esc", menu)
        act_stop.triggered.connect(on_stop)
        act_last = QAction("Show last result", menu)
        act_last.triggered.connect(self.show_last_result)
        act_logs = QAction("Open logs folder", menu)
        act_logs.triggered.connect(on_open_logs)
        act_quit = QAction("Quit Claude-Skyfall", menu)
        act_quit.triggered.connect(on_quit)
        for a in (act_cmd, act_stop, act_last):
            menu.addAction(a)
        menu.addSeparator()
        if on_settings is not None:
            act_settings = QAction("Settings...", menu)
            act_settings.triggered.connect(on_settings)
            menu.addAction(act_settings)
            # A plain left click on the tray icon opens Settings too.
            self.tray.activated.connect(
                lambda reason: on_settings() if reason == QSystemTrayIcon.ActivationReason.Trigger else None)
        self.act_update: QAction | None = None
        if on_update is not None:
            self.act_update = QAction("Check for updates...", menu)
            self.act_update.triggered.connect(on_update)
            menu.addAction(self.act_update)
        menu.addAction(act_logs)
        menu.addAction(act_quit)
        self._menu = menu
        self._voice_state: Callable[[], tuple[bool, bool, bool]] | None = None
        self.act_hands_free: QAction | None = None
        self.act_conversation: QAction | None = None
        self.act_mute: QAction | None = None
        self.tray.setContextMenu(menu)
        self.tray.messageClicked.connect(self._notice_clicked)
        self.tray.show()
        if idle_handle:
            self.window.set_state("idle", {}, notify=False)

    # ------------------------------------------------- split text surfaces (UI thread)
    STATUS_WORDS: ClassVar[dict[str, str]] = {"listening": "Listening",
        "transcribing": "Listening", "thinking": "Thinking", "acting": "Working", "observing": "Working",
        "done": "Done", "question": "Question", "error": "Problem", "impossible": "Can't do that",
        "refusal": "Declined", "stopped": "Stopped", "confirm": "Needs you"}

    @Slot(str, dict)
    def _on_state(self, name: str, info: dict) -> None:
        """A state from the agent or the app (any thread, queued here): the capsule, then everything else."""
        self.window.set_state(name, info, notify=False)
        self._after_state(name, info)

    def _after_state(self, name: str, info: dict) -> None:
        """Whoever changed the capsule's state: the marks and the top bar follow."""
        self.marks.set_busy(name in BUSY_STATES or name == "confirm")
        self._route_state(name, info)

    def _busy_now(self) -> bool:
        return self.window.state in BUSY_STATES or self.window.state == "confirm"

    def _set_word(self, word: str) -> None:
        """The task's one status word. It is only put on the bar when the bar isn't reading a reply
        (a late state event must not change the word under text that is still being read)."""
        self._status_word = word
        self._sync_status()

    def _sync_status(self) -> None:
        sub = self.subtitles
        if sub is not None and sub.kind != "reply" and self._status_word:
            sub.set_status(self._status_word)

    def _route_state(self, name: str, info: dict) -> None:
        sub = self.subtitles
        if sub is None:
            return
        if name in ("listening", "transcribing"):
            self._working = False
            if sub.kind == "reply":
                sub.clear()                         # you started talking: the old answer goes
            self._set_word("Listening")
        elif name == "thinking":
            self._intent_fresh = True
            if sub.kind == "waiting":
                sub.clear()                        # the "listening for a reply" cue no longer applies
            cmd = str(info.get("command") or "").strip()
            if cmd and sub.kind != "you":
                self._intent_text = cmd
                sub.show_intent(cmd)               # typed or instant commands: the bar says what was asked
            self._set_word("Working" if self._working else "Thinking")
        elif name in ("acting", "observing"):
            self._working = True
            self._set_word("Working")
        elif name == "confirm":
            self._set_word("Needs you")
        elif name in TERMINAL_STATES and name != "ready":
            self._working = False
            word = self.STATUS_WORDS.get(name, "")
            msg = str(info.get("message") or "")
            self._status_word = word
            if msg:
                sub.show_reply(msg)
                if word:
                    sub.set_status(word)
            else:
                if word:
                    sub.set_status(word)
                if sub.kind in ("intent", "you"):
                    sub.fade_out(400)
        elif name == "idle":
            self._working = False
            if not info.get("auto"):
                sub.clear()                        # Close / right-click / a turn that ended: take it all down
            elif sub.kind in ("intent", "you"):
                sub.fade_out(300)

    def _route_text(self, delta: str) -> None:
        if self.subtitles is None:
            return
        if self._intent_fresh:
            self._intent_fresh = False
            self._intent_text = delta
        else:
            self._intent_text += delta
        self._intent_text = self._intent_text[-240:]
        self.subtitles.show_intent(self._intent_text)
        self._sync_status()

    def _route_caption(self, text: str) -> None:
        if self.subtitles is None or self._busy_now():
            return                                  # a late caption: the task has started, its words win
        self.subtitles.show_user(text)
        self._sync_status()

    # ----------------------------------------------------------- short notices
    def notice(self, text: str, kind: str = "info", speak: bool = False) -> None:
        """A brief message ("Didn't catch that", "Busy - press Esc twice", "Text size 125%") that never
        replaces a running task's card or its words (safe from any thread). ``kind``: info or error."""
        self._sig_notice.emit(str(text), kind)
        if speak and kind == "error" and self.on_result is not None and text:
            self.on_result("error", str(text))

    NOTICE_S = 3.2

    @Slot(str, str)
    def _show_notice(self, text: str, kind: str) -> None:
        text = " ".join(text.split())
        if not text:
            return
        w, sub = self.window, self.subtitles
        busy = self._busy_now()
        self._notice_gen += 1
        gen = self._notice_gen
        if sub is None:
            if busy:
                w.flash_notice(text, int(self.NOTICE_S * 1000))
            elif w.state in ("idle", "ready", "done", "question", "error", "stopped", "refusal", "impossible"):
                w.set_state("ready", {"message": text, "ms": int(self.NOTICE_S * 1000)}, notify=False)
            return
        sub.show_reply(text)
        sub.set_status("Problem" if kind == "error" else "Note")
        if busy:
            QTimer.singleShot(int((self.NOTICE_S + 0.2) * 1000), lambda: self._end_notice(gen))

    def _end_notice(self, gen: int) -> None:
        """The task is still running: put its own line back where the notice was."""
        sub = self.subtitles
        if sub is None or gen != self._notice_gen or not self._busy_now() or sub.kind != "reply":
            return
        if self._intent_text:
            sub.show_intent(self._intent_text)
        else:
            sub.fade_out()
        self._sync_status()

    def shows_text(self) -> bool:
        """Will the overlay show a result's words on screen? (False in game mode.) A Windows notification
        is only worth adding when it won't."""
        return not self.window.suppressed

    def followup_open(self, seconds: float) -> None:
        """Hands-free: Skyfall is listening for your reply for ``seconds`` (safe from any thread)."""
        if self.subtitles is not None:
            self._sig_followup.emit(float(seconds))

    def clicked(self, x: int, y: int) -> None:
        """Skyfall clicked at (x, y) in physical pixels (from the agent thread)."""
        self._sig_click.emit(int(x), int(y))

    RING_GAP_S: ClassVar[float] = 0.3

    def _on_clicked(self, x: int, y: int) -> None:
        # A ring only for a bare screen point: a known control already got its outline (highlight).
        # Clicks under 0.3 s apart share one ring (one window: it would otherwise jump around).
        if self.marks.mode != "smart" or self.marks.suppressed or self.marks.covers(x, y):
            return
        now = time.monotonic()
        if now - self._last_ring < self.RING_GAP_S:
            return
        self._last_ring = now
        self.click_ring.flash_at_native(x, y)

    # ------------------------------------------------------- on-screen marks
    def _sync_bar_offset(self) -> None:
        """Top-of-screen capsule: keep the bar just under it, following the capsule's height as it animates."""
        if self.subtitles is not None and self._position == "top_center":
            self.subtitles.set_top_offset(int(round(self.window._pill_h)) + 14)   # noqa: SLF001

    def _mark_avoid(self) -> list[QRectF]:
        """Marks never cover what is actually drawn: the capsule's pill and the top bar's box (their
        windows are much bigger than that: a transparent canvas with room for shadows)."""
        rects: list[QRectF] = []
        w = self.window
        if w.isVisible() and w.windowOpacity() > 0.05:
            g, pr = w.geometry(), w._pill_rect()     # noqa: SLF001
            rects.append(QRectF(g.x() + pr.x() - 12, g.y() + pr.y() - 12, pr.width() + 24, pr.height() + 24))
        sub = self.subtitles
        if sub is not None and sub.isVisible() and sub.text:
            g = sub.geometry()
            bw, bh = sub.box_size()
            rects.append(QRectF(g.x() + (g.width() - bw) / 2 - 8, g.y() + BAR_MARGIN - 8, bw + 16, bh + 16))
        return [r for r in rects if not r.isEmpty()]

    def show_last_result(self) -> None:
        """Tray "Show last result" and clicking a notification: through the same routing as a live
        result, so the top bar shows the words (the capsule alone shows only the status icon)."""
        def show() -> None:
            w = self.window
            if w.last_result is None or not (w._is_toast() or w.state in ("idle", "ready")):   # noqa: SLF001
                return
            state, text = w.last_result
            self._sig_state.emit(state, {"message": text, "command": w._result_command,   # noqa: SLF001
                                         "voice": w._voice_result})                         # noqa: SLF001
        self.call_soon(show)

    def set_marks_mode(self, mode: str) -> None:
        """Settings: "smart", "asked" or "off" (safe from any thread)."""
        if mode == "off":
            self._shown.clear()
        self.marks_mode = mode
        self.call_soon(lambda: self.marks.set_mode(mode))

    def set_text_scale(self, scale: float) -> None:
        """"Make the text bigger / smaller": the top bar and the marks (safe from any thread)."""
        def apply() -> None:
            self.marks.set_scale(scale)
            if self.subtitles is not None:
                self.subtitles.scale = self.marks.scale
                if self.subtitles.isVisible():
                    self.subtitles.update()
        self.call_soon(apply)

    def set_rect_source(self, source: Callable[[str], tuple[int, int, int, int] | None] | None) -> None:
        """Where a pinned control is now, by its pin key (``perception.element_rect``: a short UI
        Automation re-query; None = gone, scrolled away or slow), so its mark follows scrolling."""
        self.marks.rect_source = (lambda a: source(a.element_id)) if source is not None else None

    def highlight(self, anchor: Anchor) -> None:
        self.call_soon(lambda: self.marks.highlight(anchor))

    def note(self, anchor: Anchor, text: str, ttl_s: float) -> None:
        self.call_soon(lambda: self.marks.note(anchor, text, ttl_s))

    def point(self, anchor: Anchor, text: str, number: int | None) -> str:
        """A mark that stays until closed. Returns its id at once (the window appears on the UI thread)."""
        if self.marks_mode == "off":
            return ""
        mark_id = self._shown.new_id()
        self._shown.add(MarkInfo(mark_id, "point", " ".join((text or "").split()), number, anchor.element_id))
        self.call_soon(lambda: self._pin_if_still_wanted(anchor, text, number, mark_id))
        return mark_id

    def _pin_if_still_wanted(self, anchor: Anchor, text: str, number: int | None, mark_id: str) -> None:
        """Runs on the UI thread. A pin that was queued before a clear (or before marks were switched off)
        but runs after it must not appear: the registry of marks Claude was told about is the one truth, and a
        clear removes the id from it at once, whichever thread asked. (A call made on the UI thread can run
        ahead of calls other threads queued earlier, so queue order alone is not enough.)"""
        if mark_id in self._shown:
            self.marks.pin(anchor, text, number, mark_id)

    def clear_marks(self) -> None:
        self._shown.clear()
        self.call_soon(self.marks.clear)

    def marks_shown(self) -> list[MarkInfo]:
        return self._shown.snapshot()

    def review(self, anchor: Anchor, title: str, seconds: float) -> bool:
        """Countdown before a send: blocks the agent thread. True = go ahead (time ran out, or Enter),
        False = stopped (Esc, Stop / Esc Esc, the mouse moved, or ``cancel_review``)."""
        if seconds <= 0:
            return True
        with self._review_lock:
            ev = threading.Event()
            self._review_event = ev
            self._review_result = True
            if self.confirm_flag is not None:
                self.confirm_flag.set()            # the hotkeys send Enter / Esc to resolve_confirm
            self.call_soon(lambda: self.marks.show_review(anchor, title, seconds))
            deadline = time.monotonic() + seconds
            try:
                while not ev.wait(0.05):
                    if osc.ABORT_EVENT.is_set() or osc.TAKEOVER_EVENT.is_set():
                        self._review_result = False
                        break
                    if time.monotonic() >= deadline:
                        break
                return self._review_result
            finally:
                if self.confirm_flag is not None:
                    self.confirm_flag.clear()
                self._review_event = None
                self.call_soon(self.marks.hide_review)

    def cancel_review(self) -> bool:
        """Stop a pending review (safe from any thread). True if one was pending."""
        ev = self._review_event
        if ev is None:
            return False
        self._review_result = False
        ev.set()
        return True

    @property
    def review_pending(self) -> bool:
        return self._review_event is not None

    ESC_PAIR_S: ClassVar[float] = 1.0

    def escape_pressed(self, busy: bool) -> bool:
        """An Esc press (from main's hotkeys, any thread). One Esc stops a pending send review. With no
        task running, Esc pressed twice within a second clears the pinned marks: a single Esc is for
        the app (closing its menu or dialog), and a guide you are following must not vanish with it.
        True if Esc was used for that (Esc still reaches the app either way)."""
        if self.cancel_review():
            self._last_idle_esc = 0.0
            return True
        if busy or not len(self._shown):
            self._last_idle_esc = 0.0
            return False
        now = time.monotonic()
        if now - self._last_idle_esc <= self.ESC_PAIR_S:
            self._last_idle_esc = 0.0
            self.clear_marks()
            return True
        self._last_idle_esc = now
        return False

    def close(self) -> None:
        """At shutdown: unhook window events, stop the marks' timers and their lookup thread."""
        try:
            self.marks.close()
        except Exception:  # noqa: BLE001 - shutting down anyway
            pass

    def add_voice_controls(self, state: Callable[[], tuple[bool, bool, bool]],
                           on_hands_free: Callable[[bool], None], on_conversation: Callable[[], object],
                           on_mute: Callable[[bool], None]) -> None:
        """Tray items for hands-free listening. ``state`` -> (hands-free on, conversation open, muted);
        the items are refreshed from it each time the menu opens, so they never show a stale state."""
        menu = self._menu
        first = menu.actions()[3] if len(menu.actions()) > 3 else None     # after Type / Stop / Show last
        self._voice_state = state
        self.act_hands_free = QAction("Hands-free", menu, checkable=True)
        self.act_hands_free.triggered.connect(lambda on: on_hands_free(bool(on)))
        self.act_conversation = QAction("Start conversation", menu)
        self.act_conversation.triggered.connect(lambda _checked=False: on_conversation())   # drop the checked flag
        self.act_mute = QAction("Mute microphone", menu, checkable=True)
        self.act_mute.triggered.connect(lambda on: on_mute(bool(on)))
        for act in (self.act_hands_free, self.act_conversation, self.act_mute):
            menu.insertAction(first, act)
        menu.insertSeparator(first)
        menu.aboutToShow.connect(self.refresh_voice_controls)
        self.refresh_voice_controls()

    def refresh_voice_controls(self) -> None:
        if self._voice_state is None or self.act_hands_free is None:
            return
        try:
            hands_free, session, muted = self._voice_state()
        except Exception:  # noqa: BLE001 - a menu must still open
            return
        self.act_hands_free.setChecked(bool(hands_free))
        self.act_conversation.setText("End conversation" if session else "Start conversation")
        self.act_mute.setChecked(bool(muted))
        self.act_mute.setEnabled(bool(hands_free or session))

    def call_soon(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` on the UI thread (safe from any thread)."""
        self._sig_call.emit(fn)

    def notify(self, title: str, message: str, kind: str = "done") -> None:
        """A Windows notification (toast) from the tray icon. Safe from any thread."""
        icon = {"error": QSystemTrayIcon.MessageIcon.Critical,
                "failed": QSystemTrayIcon.MessageIcon.Warning}.get(kind)
        text = message if len(message) <= 240 else message[:237].rsplit(" ", 1)[0] + "..."

        def show() -> None:
            self._last_notice = kind
            if icon is None:
                self.tray.showMessage(title, text, self.tray.icon(), 6000)
            else:
                self.tray.showMessage(title, text, icon, 6000)

        self.call_soon(show)

    def _notice_clicked(self) -> None:
        # Clicking a notification brings the answer back on screen (a pending Allow / Deny card already is).
        if getattr(self, "_last_notice", "") != "confirm":
            self.show_last_result()

    def mark_update_available(self, available: bool) -> None:
        if self.act_update is not None:
            self.act_update.setText("Update available - install..." if available else "Check for updates...")

    # ------------------------------------------------------- AgentUI protocol
    SPOKEN_STATES = ("done", "question", "impossible", "refusal", "error")

    def state(self, name: str, info: dict[str, Any]) -> None:
        info = dict(info)
        msg = str(info.get("message") or "")
        busy = self._busy_now()
        if name == "idle" and msg:
            # "Didn't catch that", "Text size 125%": a notice, never a state change of a running task.
            if not busy:
                self._sig_state.emit("idle", {})
            self.notice(msg)
            return
        self._sig_state.emit(name, info)
        if self.on_result is not None and name in self.SPOKEN_STATES and info.get("message"):
            self.on_result(name, str(info["message"]))

    def stream_text(self, delta: str) -> None:
        self._sig_text.emit(delta)

    def plan(self, labels: list[str]) -> None:
        self._sig_plan.emit(list(labels))

    def plan_add(self, label: str) -> None:
        self._sig_plan_add.emit(label)

    def step(self, index: int, status: str) -> None:
        self._sig_step.emit(index, status)

    def caption(self, text: str) -> None:
        """Live caption while the user talks (safe from any thread)."""
        self._sig_caption.emit(text)

    def level(self, value: float) -> None:
        self._sig_level.emit(float(value))

    def input_active(self, on: bool) -> None:
        """Skyfall is (or stops) sending clicks and keys: let them pass through the capsule and marks."""
        self.window.set_input_active(on)
        self.marks.set_input_active(on)

    def confirm(self, title: str, detail: str, timeout_s: float) -> bool:
        """Blocks the calling (agent) thread until Allow / Deny / timeout."""
        with self._confirm_lock:
            ev = threading.Event()
            self._confirm_event = ev
            self._confirm_result = False
            if self.confirm_flag is not None:
                self.confirm_flag.set()
            self._sig_confirm.emit(title, detail)
            if self.on_confirm_needed is not None:
                try:
                    self.on_confirm_needed(title, detail)
                except Exception:  # noqa: BLE001 - a notice must never block the confirmation
                    pass
            try:
                while not ev.wait(0.05):
                    timeout_s -= 0.05
                    if timeout_s <= 0 or osc.ABORT_EVENT.is_set():
                        break
                return self._confirm_result
            finally:
                if self.confirm_flag is not None:
                    self.confirm_flag.clear()
                self._confirm_event = None
                self._sig_state.emit("acting", {})

    @Slot(bool)
    def resolve_confirm(self, allow: bool) -> None:
        review = self._review_event
        if review is not None:                     # Enter: go now; Esc: stop
            self._review_result = bool(allow)
            review.set()
            return
        ev = self._confirm_event
        if ev is not None:
            self._confirm_result = bool(allow)
            ev.set()

    def open_command_bar(self, prev_fg: int) -> None:
        self._sig_command_bar.emit(int(prev_fg))

    @Slot(str)
    def _submitted(self, text: str) -> None:
        self._on_command(text)
