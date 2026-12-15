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
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import (
    QAbstractAnimation,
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
    QTextLayout,
    QTextOption,
)
from PySide6.QtWidgets import QLineEdit, QMenu, QPushButton, QSystemTrayIcon, QWidget

import glass
import os_control as osc

CANVAS_W = 620
CANVAS_H = 440
MARGIN = 16          # room for the soft shadow
PILL_H = 40
CARD_RADIUS = 18.0
STEP_ROW = 24
MAX_STEPS_SHOWN = 6
HANDLE_W, HANDLE_H = 44.0, 7.0
N_BARS = 15
TOAST_MAX_W = 520.0  # long results wrap onto more lines at this width
COPY_CHIP_W = 58.0

BODY = QColor(14, 14, 17, 238)
HAIRLINE = QColor(255, 255, 255, 24)
TEXT = QColor(240, 240, 243)
TEXT_DIM = QColor(138, 138, 150)
GLASS_TINT_TOP = QColor(20, 20, 26, 160)       # over the blur: smoky, readable over white pages
GLASS_TINT_BOTTOM = QColor(10, 10, 14, 196)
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


def _text_layout(text: str, font: QFont, width: float) -> tuple[QTextLayout, float, float]:
    """Word-wrapped layout (long words/URLs break anywhere). Returns (layout, height, line height)."""
    layout = QTextLayout(text, font)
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


@dataclass
class StepView:
    label: str
    status: str = "pending"   # pending | running | done | error | denied


class OverlayWindow(QWidget):
    command_submitted = Signal(str)
    confirm_resolved = Signal(bool)

    def __init__(self, accent: str, position: str, autohide_s: float,
                 idle_handle: bool = True, hint: str = "", glass_effect: bool = False) -> None:
        super().__init__(None)
        self.glass = glass_effect       # frosted (DWM blur) body; the caller checks Windows supports it
        self._blur_on = False
        self.position = position
        self.autohide_ms = int(autohide_s * 1000)
        self.accent = QColor(accent)
        ACCENTS["default"] = (accent, ACCENTS["default"][1], ACCENTS["default"][2])
        self.idle_handle = idle_handle
        self.hint = hint or "Hold Ctrl+Shift+Space to talk  ·  click to type"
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
        self.hover = False
        self._t0 = time.perf_counter()
        self._prev_fg = 0
        self._hwnd = 0
        self._saved_text = ("", "")
        self._scroll = 0.0
        self._copied_at = 0.0
        self.last_result: tuple[str, str] | None = None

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
        self._ticker.setInterval(16)
        self._ticker.timeout.connect(self._tick)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(lambda: self.set_state("idle", {}))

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

        self.setWindowOpacity(0.0)

    # ------------------------------------------------------------- widgets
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
            return HANDLE_W, HANDLE_H
        if st == "command":
            return 540.0, 44.0
        if st in ("listening", "transcribing"):
            return 128.0, float(PILL_H)
        if st == "confirm":
            return 440.0, 124.0
        if st in ("acting", "observing") and self.steps:
            n = min(len(self.steps), MAX_STEPS_SHOWN)
            return 440.0, PILL_H + n * STEP_ROW + 12.0
        w, _text_w, text_h, line_h = self._text_box()
        pad = (PILL_H - line_h) / 2
        h = PILL_H if text_h <= line_h + 1 else min(text_h + 2 * pad, CANVAS_H - 2 * MARGIN - 12)
        return w, float(h)

    def _is_toast(self) -> bool:
        return self.state in TERMINAL_STATES and self.state != "ready"

    def _text_font(self) -> QFont:
        return _font(10, QFont.Weight.Medium if self.headline else QFont.Weight.Normal)

    def _chip_w(self) -> float:
        if self.state == "thinking" and self.model_chip:
            return self._text_w(self.model_chip, 7.5, QFont.Weight.DemiBold) + 26
        if self._is_toast() and self.hover:
            return COPY_CHIP_W
        return 0.0

    def _text_box(self) -> tuple[float, float, float, float]:
        """(capsule width, text width, full text height, line height) for the status text."""
        text = self.headline or self.subline
        font = self._text_font()
        fm = QFontMetricsF(font)
        chip = self._chip_w()
        one_line = fm.horizontalAdvance(text)
        w = 44 + one_line + 22 + chip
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

    def _on_rise(self, v: Any) -> None:
        self._rise = 1.0 - float(v)
        self._place_children()
        self._update_mask()
        self.update()

    def _place_children(self) -> None:
        r = self._pill_rect()
        if self.state == "command":
            self.input.setGeometry(int(r.left() + 40), int(r.top() + (r.height() - 26) / 2),
                                   int(r.width() - 112), 26)
        if self.state == "confirm":
            by = int(r.bottom() - 40)
            self.btn_allow.adjustSize()
            self.btn_deny.adjustSize()
            self.btn_allow.move(int(r.right() - 14 - self.btn_allow.width()), by)
            self.btn_deny.move(int(self.btn_allow.x() - 8 - self.btn_deny.width()), by)

    def _update_mask(self) -> None:
        r = self._pill_rect()
        body = not (self.state == "idle" and not self.hover)
        path = QPainterPath()
        if self.glass and body:
            # The blur fills the window region, so the region is exactly the capsule.
            radius = r.height() / 2 if r.height() <= PILL_H + 4.5 else CARD_RADIUS
            path.addRoundedRect(r, radius, radius)
        else:
            # Idle: a generous hover target around the slim handle; otherwise the capsule plus its shadow.
            r = r.adjusted(-14, -12, 14, 12) if self.state == "idle" else r.adjusted(-6, -4, 6, 10)
            path.addRoundedRect(r, 24, 24)
        self.setMask(QRegion(path.toFillPolygon().toPolygon()))
        self._sync_blur(body)

    def _sync_blur(self, body: bool) -> None:
        want = self.glass and body and self.isVisible()
        if want == self._blur_on:
            return
        ok = glass.set_blur(self.hwnd, want)
        self._blur_on = want and ok
        if want and not ok:
            self.glass = False          # Windows refused: fall back to the solid look for good
            self._update_mask()
            self.update()

    # ---------------------------------------------------------------- state
    def set_state(self, state: str, info: dict[str, Any]) -> None:
        self._hide_timer.stop()
        prev = self.state
        self.state = state
        if state == "idle":
            self._sync_blur(False)       # the blur doesn't fade with the window: drop it first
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
        elif state == "listening":
            self.headline = "Listening"
            self.levels = [0.0] * len(self.levels)
        elif state == "transcribing":
            self.headline = "Transcribing"
        elif state == "thinking":
            self.headline = ""
            cmd = str(info.get("command", "")).strip()
            self.subline = f"“{cmd}”" if cmd else "Thinking…"
            model = str(info.get("model", ""))
            chip = model.replace("claude-", "").replace("-", " ").upper()
            self.model_chip = chip.replace(" 5 5", " 5.5")
            self.steps = []
        elif state == "acting":
            if prev == "confirm":
                self.headline, self.subline = self._saved_text
        elif state == "observing":
            self.subline = "Looking…"
        elif state in TERMINAL_STATES:
            self.headline = msg or {"done": "Done", "stopped": "Stopped"}.get(state, state.capitalize())
            self.subline = ""
            self.steps = []
            self._hide_confirm()
            if state != "ready":
                self.last_result = (state, self.headline)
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
            return 2600
        words = len(self.headline.split())
        ms = max(float(self.autohide_ms), 1800.0 + 260.0 * words)
        if self.state == "question":
            ms *= 1.6
        return int(min(ms, 60_000.0))

    def show_last_result(self) -> None:
        if self.last_result is not None:
            state, text = self.last_result
            self.set_state(state, {"message": text})

    def set_suppressed(self, on: bool) -> None:
        """Game mode: hide the resting handle while a full-screen app is in front."""
        if on == self.suppressed:
            return
        self.suppressed = on
        if self.state == "idle":
            self.set_state("idle", {})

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
        if self.state == "idle" and self.idle_handle:
            self.hover = True
            self._relayout()
            self.update()

    def leaveEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().leaveEvent(event)
        if self.hover and self.state == "idle":
            self.hover = False
            self._relayout()
            self.update()

    def _set_toast_hover(self, on: bool) -> None:
        """Hovering a result keeps it on screen (and offers Copy); leaving lets it go."""
        self.hover = on
        if on:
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
                QGuiApplication.clipboard().setText(self.headline)
                self._copied_at = time.perf_counter()
                self.update()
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
        visible = self._pill_h - (PILL_H - line_h)
        return max(0.0, text_h - visible)

    # -------------------------------------------------------- command bar
    def open_command_bar(self, prev_fg: int) -> None:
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
            self.command_submitted.emit(text)
        else:
            self.set_state("idle", {})

    def keyPressEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        if self.state == "command" and event.key() == Qt.Key.Key_Escape:
            self.close_command_bar()
            self.set_state("idle", {})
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

    def append_text(self, delta: str) -> None:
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
        if self._is_toast():
            local = QPointF(self.mapFromGlobal(QCursor.pos()))
            inside = self._pill_rect().adjusted(-4, -4, 4, 4).contains(local)
            if inside != self.hover:
                self._set_toast_hover(inside)
        self._step_bars()
        if self.state != "listening":
            self.level *= 0.85
        self.update()
        if self.state == "idle" and self._fade.state() != QAbstractAnimation.State.Running:
            # The resting handle is static: stop repainting (hover repaints on its own).
            self._ticker.stop()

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
            self._paint_handle(p, r)
            p.end()
            return

        self._paint_body(p, r, radius)
        st = self.state
        if self.state == "idle":                       # hover hint
            p.setFont(_font(9))
            p.setPen(TEXT_DIM)
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, self.hint)
        elif st in ("listening", "transcribing"):
            self._paint_bars(p, r)
        elif st == "command":
            self._paint_dot(p, QPointF(r.left() + 22, r.center().y()), self.accent, pulse=False)
            self._paint_keycap(p, r, "Enter")
        elif st == "confirm":
            self._paint_confirm(p, r)
        else:
            self._paint_status(p, r)
        p.end()

    def _paint_handle(self, p: QPainter, r: QRectF) -> None:
        p.setPen(QPen(QColor(255, 255, 255, 46), 1.0))
        p.setBrush(QColor(20, 20, 24, 170))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)

    def _paint_body(self, p: QPainter, r: QRectF, radius: float) -> None:
        if self.glass:
            self._paint_glass(p, r, radius)
            return
        # Soft, wide shadow: stacked translucent rounded rects, offset down.
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(10, 0, -1):
            sr = r.adjusted(-i * 0.9, -i * 0.5 + 3, i * 0.9, i * 1.0 + 3)
            p.setBrush(QColor(0, 0, 0, int(4 + (10 - i) * 1.6)))
            p.drawRoundedRect(sr, radius + i, radius + i)
        p.setBrush(BODY)
        p.setPen(QPen(HAIRLINE, 1.0))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)
        # A whisper of light along the top edge.
        hl = QLinearGradient(r.topLeft(), QPointF(r.left(), r.top() + 14))
        hl.setColorAt(0.0, QColor(255, 255, 255, 16))
        hl.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(hl))
        p.drawRoundedRect(r.adjusted(1, 1, -1, -1), radius - 1, radius - 1)

    def _paint_glass(self, p: QPainter, r: QRectF, radius: float) -> None:
        """Frosted acrylic: a smoky tint over the blur, a soft light falloff, fine grain and a glass edge."""
        shape = QPainterPath()
        shape.addRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)
        p.setPen(Qt.PenStyle.NoPen)
        # Tint: darker at the bottom so white text stays readable over any wallpaper.
        tint = QLinearGradient(r.topLeft(), r.bottomLeft())
        tint.setColorAt(0.0, GLASS_TINT_TOP)
        tint.setColorAt(1.0, GLASS_TINT_BOTTOM)
        p.setBrush(QBrush(tint))
        p.drawPath(shape)
        # Light catching the upper-left of the pane.
        sheen = QRadialGradient(QPointF(r.left() + r.width() * 0.25, r.top() - r.height() * 0.6),
                                max(r.width(), r.height()) * 0.9)
        sheen.setColorAt(0.0, QColor(255, 255, 255, 26))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setBrush(QBrush(sheen))
        p.drawPath(shape)
        # Grain: what makes blur read as frosted glass rather than out-of-focus.
        p.save()
        p.setClipPath(shape)
        p.setOpacity(0.55)
        p.drawTiledPixmap(r.toAlignedRect(), _noise_tile())
        p.restore()
        # Edge: a bright rim on top, fading round the sides, and a faint dark line at the bottom.
        rim = QLinearGradient(r.topLeft(), r.bottomLeft())
        rim.setColorAt(0.0, QColor(255, 255, 255, 90))
        rim.setColorAt(0.5, QColor(255, 255, 255, 28))
        rim.setColorAt(1.0, QColor(255, 255, 255, 18))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QBrush(rim), 1.0))
        p.drawPath(shape)
        inner = QPainterPath()
        inner.addRoundedRect(r.adjusted(1.5, 1.5, -1.5, -1.5), radius - 1, radius - 1)
        p.setPen(QPen(QColor(0, 0, 0, 40), 1.0))
        p.drawPath(inner)

    def _paint_bars(self, p: QPainter, r: QRectF) -> None:
        bar_w, gap, max_h = 3.0, 3.6, 22.0
        total = N_BARS * bar_w + (N_BARS - 1) * gap
        x0 = r.center().x() - total / 2
        mid = r.top() + PILL_H / 2
        alpha = 240 if self.state == "listening" else 150
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, alpha))
        for i, v in enumerate(self.bars):
            h = max(bar_w, v * max_h)
            p.drawRoundedRect(QRectF(x0 + i * (bar_w + gap), mid - h / 2, bar_w, h), bar_w / 2, bar_w / 2)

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

    def _paint_status(self, p: QPainter, r: QRectF) -> None:
        mid = r.top() + PILL_H / 2
        self._paint_icon(p, QPointF(r.left() + 22, mid), self.state)
        text_left = r.left() + 40
        chip_w = 0.0
        if self.state == "thinking" and self.model_chip:
            chip_w = self._paint_chip(p, r, self.model_chip)
        elif self._is_toast() and self.hover:
            copied = time.perf_counter() - self._copied_at < 1.5
            self._paint_chip(p, r, "COPIED" if copied else "COPY")
            chip_w = COPY_CHIP_W
        main = self.headline or self.subline
        is_dim = not self.headline
        font = self._text_font()
        p.setFont(font)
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
            avail = r.right() - 18 - text_left
            p.drawText(QRectF(text_left, r.top(), avail, PILL_H), Qt.AlignmentFlag.AlignVCenter,
                       fm.elidedText(main, Qt.TextElideMode.ElideRight, avail))
            self._paint_steps(p, r)
            return

        _w, text_w, _text_h, line_h = self._text_box()
        pad = (PILL_H - line_h) / 2
        visible = QRectF(text_left, r.top() + pad, text_w + 2, max(line_h, r.height() - 2 * pad))
        layout, full_h, _ = _text_layout(main, font, text_w)
        scroll = self._scroll
        if self.state in BUSY_STATES:
            scroll = max(0.0, full_h - visible.height())   # streaming text: keep the newest line in view
        area = visible.adjusted(-2, -1, 2, 1)
        fade_bottom = self._is_toast() and full_h - scroll > visible.height() + 1
        fade_top = self._is_toast() and scroll > 0.5
        if not (fade_bottom or fade_top):
            p.save()
            p.setClipRect(area)
            layout.draw(p, QPointF(visible.left(), visible.top() - scroll))
            p.restore()
            return
        # Clipped edges fade out so it reads as "scroll for more". The text itself is faded (drawn on a
        # layer, then masked) rather than painted over, so it works on glass as well as on solid.
        dpr = self.devicePixelRatioF()
        img = QImage(int(area.width() * dpr) + 1, int(area.height() * dpr) + 1,
                     QImage.Format.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(dpr)
        img.fill(Qt.GlobalColor.transparent)
        q = QPainter(img)
        q.setRenderHints(p.renderHints())
        q.setFont(p.font())
        q.setPen(p.pen())
        layout.draw(q, QPointF(visible.left() - area.left(), visible.top() - area.top() - scroll))
        q.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        h = area.height()
        solid, clear = QColor(0, 0, 0, 255), QColor(0, 0, 0, 0)
        mask = QLinearGradient(QPointF(0, 0), QPointF(0, h))
        mask.setColorAt(0.0, clear if fade_top else solid)
        mask.setColorAt(min(0.45, 17 / h) if fade_top else 0.0, solid)
        mask.setColorAt(max(0.55, 1 - 19 / h) if fade_bottom else 1.0, solid)
        mask.setColorAt(1.0, clear if fade_bottom else solid)
        q.fillRect(QRectF(0, 0, area.width(), h), QBrush(mask))
        q.end()
        p.drawImage(area.topLeft(), img)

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
        p.setPen(QPen(QColor(255, 255, 255, 16), 1))
        p.drawLine(QPointF(r.left() + 16, r.top() + PILL_H), QPointF(r.right() - 16, r.top() + PILL_H))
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


_NOISE: QPixmap | None = None


def _noise_tile() -> QPixmap:
    """A 128 px tile of soft monochrome grain (made once)."""
    global _NOISE
    if _NOISE is None:
        import numpy as np  # noqa: PLC0415

        rng = np.random.default_rng(7)
        size = 128
        v = rng.integers(0, 256, (size, size), dtype=np.uint8)
        a = (rng.random((size, size)) * 18).astype(np.uint8)            # very faint
        rgba = np.dstack([v, v, v, a]).copy()
        img = QImage(rgba.data, size, size, size * 4, QImage.Format.Format_RGBA8888).copy()
        _NOISE = QPixmap.fromImage(img)
    return _NOISE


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
    _sig_plan = Signal(list)
    _sig_step = Signal(int, str)
    _sig_level = Signal(float)
    _sig_confirm = Signal(str, str)
    _sig_command_bar = Signal(int)
    _sig_call = Signal(object)          # run a callable on the UI thread

    def __init__(self, accent: str, position: str, autohide_s: float,
                 on_command: Callable[[str], None], on_stop: Callable[[], None],
                 on_quit: Callable[[], None], on_open_logs: Callable[[], None],
                 confirm_flag: threading.Event | None = None,
                 idle_handle: bool = True, hint: str = "",
                 on_settings: Callable[[], None] | None = None,
                 on_update: Callable[[], None] | None = None, glass_effect: bool = False) -> None:
        super().__init__()
        self.on_result: Callable[[str, str], None] | None = None   # e.g. read the result aloud
        self.on_confirm_needed: Callable[[str, str], None] | None = None
        self._sig_call.connect(lambda fn: fn())
        self.window = OverlayWindow(accent, position, autohide_s, idle_handle=idle_handle, hint=hint,
                                    glass_effect=glass_effect)
        self._on_command = on_command
        self._confirm_event: threading.Event | None = None
        self._confirm_result = False
        self._confirm_lock = threading.Lock()
        self.confirm_flag = confirm_flag  # GlobalHotkeys.confirm_pending

        self._sig_state.connect(self.window.set_state)
        self._sig_text.connect(self.window.append_text)
        self._sig_plan.connect(self.window.set_plan)
        self._sig_step.connect(self.window.set_step)
        self._sig_level.connect(self.window.push_level)
        self._sig_confirm.connect(self.window.show_confirm)
        self._sig_command_bar.connect(self.window.open_command_bar)
        self.window.command_submitted.connect(self._submitted)
        self.window.confirm_resolved.connect(self.resolve_confirm)

        self.tray = QSystemTrayIcon(QIcon(make_tray_icon_pixmap()))
        self.tray.setToolTip("Claude-Skyfall")
        menu = QMenu()
        act_cmd = QAction("Type a command…   Ctrl+Shift+Enter", menu)
        act_cmd.triggered.connect(lambda: self.open_command_bar(osc.foreground_window()))
        act_stop = QAction("Stop current task   Esc Esc", menu)
        act_stop.triggered.connect(on_stop)
        act_last = QAction("Show last result", menu)
        act_last.triggered.connect(self.window.show_last_result)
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
        self.tray.setContextMenu(menu)
        self.tray.messageClicked.connect(self._notice_clicked)
        self.tray.show()
        if idle_handle:
            self.window.set_state("idle", {})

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
            self.window.show_last_result()

    def mark_update_available(self, available: bool) -> None:
        if self.act_update is not None:
            self.act_update.setText("Update available - install..." if available else "Check for updates...")

    # ------------------------------------------------------- AgentUI protocol
    SPOKEN_STATES = ("done", "question", "impossible", "refusal", "error")

    def state(self, name: str, info: dict[str, Any]) -> None:
        self._sig_state.emit(name, dict(info))
        if self.on_result is not None and name in self.SPOKEN_STATES and info.get("message"):
            self.on_result(name, str(info["message"]))

    def stream_text(self, delta: str) -> None:
        self._sig_text.emit(delta)

    def plan(self, labels: list[str]) -> None:
        self._sig_plan.emit(list(labels))

    def step(self, index: int, status: str) -> None:
        self._sig_step.emit(index, status)

    def level(self, value: float) -> None:
        self._sig_level.emit(float(value))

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
        ev = self._confirm_event
        if ev is not None:
            self._confirm_result = bool(allow)
            ev.set()

    def open_command_bar(self, prev_fg: int) -> None:
        self._sig_command_bar.emit(int(prev_fg))

    @Slot(str)
    def _submitted(self, text: str) -> None:
        self._on_command(text)
