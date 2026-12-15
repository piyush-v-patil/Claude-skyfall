"""The floating "dark glass" overlay (PySide6).

A frameless, always-on-top, per-pixel-alpha window that never takes focus
(WS_EX_NOACTIVATE) and is excluded from screen capture
(WDA_EXCLUDEFROMCAPTURE), so Claude never sees it in screenshots and clicking
its buttons never steals focus from the app being driven.

States::

    idle         fully transparent
    ready        "Ready" hint, fades out
    listening    breathing orb driven by mic level + live waveform
    transcribing orb shimmer
    thinking     streams Claude's one-line intent, model chip on the right
    acting       action checklist with per-step status
    observing    same card, header "Looking…"
    confirm      amber card with Deny (Esc) / Allow (Enter)
    command      text field (Ctrl+Shift+Enter), Enter submits, Esc cancels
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

from PySide6.QtCore import QEasingCurve, QObject, QPointF, QRectF, Qt, QTimer, QVariantAnimation, Signal, Slot
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
    QRegion,
)
from PySide6.QtWidgets import QLineEdit, QMenu, QPushButton, QSystemTrayIcon, QWidget

import os_control as osc

CANVAS_W = 620
CANVAS_H = 330
MARGIN = 14          # room for the soft shadow
PILL_H = 56
STEP_ROW = 26
MAX_STEPS_SHOWN = 6

TEXT = QColor(242, 242, 245)
TEXT_DIM = QColor(150, 150, 162)
ACCENTS = {
    "default": ("#FF8A4C", "#FF5C8A", "#7A5CFF"),
    "done": ("#3DDC97", "#22B8A0", "#1E90FF"),
    "error": ("#FF5A5F", "#FF2E63", "#B5179E"),
    "confirm": ("#FFB020", "#FF8A4C", "#FF5C8A"),
    "question": ("#4CA8FF", "#6C7BFF", "#A35CFF"),
    "idle": ("#8A8A96", "#5A5A66", "#3A3A46"),
}
STATE_ACCENT = {
    "done": "done", "error": "error", "stopped": "error", "refusal": "error", "impossible": "error",
    "confirm": "confirm", "question": "question", "ready": "idle",
}
TERMINAL_STATES = {"done", "question", "error", "stopped", "refusal", "impossible", "ready"}


def _font(size: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont()
    f.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Inter", "Arial"])
    f.setPointSizeF(size)
    f.setWeight(weight)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


@dataclass
class StepView:
    label: str
    status: str = "pending"   # pending | running | done | error | denied


class OverlayWindow(QWidget):
    command_submitted = Signal(str)
    confirm_resolved = Signal(bool)

    def __init__(self, accent: str, position: str, autohide_s: float) -> None:
        super().__init__(None)
        self.position = position
        self.autohide_ms = int(autohide_s * 1000)
        ACCENTS["default"] = (accent, ACCENTS["default"][1], ACCENTS["default"][2])
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.Tool | Qt.WindowType.NoDropShadowWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFixedSize(CANVAS_W, CANVAS_H)
        self.setWindowTitle("Claude-Skyfall")

        self.state = "idle"
        self.headline = ""
        self.subline = ""
        self.model_chip = ""
        self.steps: list[StepView] = []
        self.levels = [0.0] * 32
        self.level = 0.0
        self.phase = 0.0
        self._t0 = time.perf_counter()
        self._prev_fg = 0
        self._hwnd = 0
        self._saved_text = ("", "")

        self._pill_w = 56.0
        self._pill_h = float(PILL_H)
        self._target = (56.0, float(PILL_H))
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(260)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)
        self._anim_from = (56.0, float(PILL_H))

        self._fade = QVariantAnimation(self)
        self._fade.setDuration(220)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade.valueChanged.connect(lambda v: self.setWindowOpacity(float(v)))
        # Hide (not just fade) when idle, so no invisible window ever eats clicks.
        self._fade.finished.connect(self._after_fade)

        self._ticker = QTimer(self)
        self._ticker.setInterval(16)
        self._ticker.timeout.connect(self._tick)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(lambda: self.set_state("idle", {}))

        self.input = QLineEdit(self)
        self.input.setPlaceholderText("Ask Skyfall to do anything…")
        self.input.setFont(_font(11.5))
        self.input.setFrame(False)
        self.input.setStyleSheet(
            "QLineEdit { background: transparent; color: #F2F2F5; border: none; "
            "selection-background-color: rgba(255,138,76,0.45); }"
            "QLineEdit[placeholderText] { color: #8A8A96; }")
        self.input.returnPressed.connect(self._submit)
        self.input.hide()

        self.btn_deny = self._make_button("Deny  ·  Esc", primary=False)
        self.btn_allow = self._make_button("Allow  ·  Enter", primary=True)
        self.btn_deny.clicked.connect(lambda: self.confirm_resolved.emit(False))
        self.btn_allow.clicked.connect(lambda: self.confirm_resolved.emit(True))

        self.setWindowOpacity(0.0)

    # ------------------------------------------------------------- widgets
    def _make_button(self, text: str, primary: bool) -> QPushButton:
        b = QPushButton(text, self)
        b.setFont(_font(9.5, QFont.Weight.DemiBold))
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if primary:
            b.setStyleSheet(
                "QPushButton { background: #FFB020; color: #1A1206; border: none; border-radius: 10px;"
                " padding: 6px 14px; } QPushButton:hover { background: #FFC24D; }")
        else:
            b.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,0.08); color: #E8E8EE; border: 1px solid "
                "rgba(255,255,255,0.12); border-radius: 10px; padding: 6px 14px; }"
                "QPushButton:hover { background: rgba(255,255,255,0.14); }")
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
        y = geo.top() + 4 if self.position == "top_center" else geo.bottom() - CANVAS_H - 4
        self.move(x, y)

    def _pill_rect(self) -> QRectF:
        x = (CANVAS_W - self._pill_w) / 2
        if self.position == "bottom_right":
            x = CANVAS_W - MARGIN - self._pill_w
        y = MARGIN if self.position == "top_center" else CANVAS_H - MARGIN - self._pill_h
        return QRectF(x, y, self._pill_w, self._pill_h)

    def _desired_size(self) -> tuple[float, float]:
        fm = QFontMetricsF(_font(11))
        st = self.state
        if st == "command":
            return 560.0, float(PILL_H)
        if st == "listening":
            return 340.0, float(PILL_H)
        if st == "transcribing":
            return 250.0, float(PILL_H)
        if st == "confirm":
            return 470.0, 136.0
        if st in ("acting", "observing") and self.steps:
            n = min(len(self.steps), MAX_STEPS_SHOWN)
            return 470.0, PILL_H + n * STEP_ROW + 10.0
        text = self.headline or self.subline
        chip = 96 if self.model_chip and st == "thinking" else 0
        w = 64 + fm.horizontalAdvance(text) + 28 + chip
        return float(max(196, min(CANVAS_W - 2 * MARGIN, w))), float(PILL_H)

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

    def _place_children(self) -> None:
        r = self._pill_rect()
        if self.state == "command":
            self.input.setGeometry(int(r.left() + 58), int(r.top() + 14), int(r.width() - 76), 28)
        if self.state == "confirm":
            by = int(r.bottom() - 46)
            self.btn_allow.adjustSize()
            self.btn_deny.adjustSize()
            self.btn_allow.move(int(r.right() - 18 - self.btn_allow.width()), by)
            self.btn_deny.move(int(self.btn_allow.x() - 10 - self.btn_deny.width()), by)

    def _update_mask(self) -> None:
        r = self._pill_rect().adjusted(-6, -4, 6, 10)
        path = QPainterPath()
        path.addRoundedRect(r, 30, 30)
        self.setMask(QRegion(path.toFillPolygon().toPolygon()))

    # ---------------------------------------------------------------- state
    def set_state(self, state: str, info: dict[str, Any]) -> None:
        self._hide_timer.stop()
        prev = self.state
        self.state = state
        if state == "idle":
            self._fade_to(0.0)
            self._ticker.stop()
            self.input.hide()
            self._hide_confirm()
            return
        if prev == "idle" or not self.isVisible():
            self._place_on_active_screen()
            self.show()
            self.raise_()
        self._fade_to(1.0)
        if not self._ticker.isActive():
            self._ticker.start()

        msg = info.get("message", "")
        if state == "ready":
            self.headline, self.subline = msg or "Ready", ""
        elif state == "listening":
            self.headline, self.levels = "Listening…", [0.0] * len(self.levels)
        elif state == "transcribing":
            self.headline = "Transcribing…"
        elif state == "thinking":
            self.headline = ""
            cmd = str(info.get("command", "")).strip()
            self.subline = f"“{cmd}”" if cmd else "Thinking…"
            model = str(info.get("model", ""))
            self.model_chip = model.replace("claude-", "").replace("-", " ").upper()
            self.model_chip = self.model_chip.replace(" 5 5", " 5.5")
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
            delay = self.autohide_ms * (2.5 if state == "question" else 1.0)
            if state == "ready":
                delay = 2600
            self._hide_timer.start(int(delay))

        if state != "command":
            self.input.hide()
        if state != "confirm":
            self._hide_confirm()
        self._relayout()
        self.update()

    def _after_fade(self) -> None:
        if self.state == "idle" and self.windowOpacity() <= 0.02:
            self.hide()

    def _fade_to(self, target: float) -> None:
        self._fade.stop()
        self._fade.setStartValue(self.windowOpacity())
        self._fade.setEndValue(target)
        self._fade.start()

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
        if self.state != "listening":
            self.level *= 0.85
        self.update()

    # -------------------------------------------------------------- painting
    def paintEvent(self, _event) -> None:  # noqa: ANN001, N802 - Qt override
        if self.state == "idle" and self.windowOpacity() <= 0.01:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        r = self._pill_rect()
        radius = min(28.0, r.height() / 2) if r.height() <= PILL_H + 1 else 22.0

        # Soft shadow: stacked translucent rounded rects.
        for i in range(8, 0, -1):
            sr = r.adjusted(-i * 0.8, -i * 0.4 + 2, i * 0.8, i * 1.1 + 2)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, int(10 + (8 - i) * 2.2)))
            p.drawRoundedRect(sr, radius + i, radius + i)

        # Glass body.
        body = QLinearGradient(r.topLeft(), r.bottomLeft())
        body.setColorAt(0.0, QColor(36, 36, 42, 238))
        body.setColorAt(1.0, QColor(16, 16, 20, 242))
        p.setBrush(QBrush(body))
        p.setPen(QPen(QColor(255, 255, 255, 30), 1.0))
        p.drawRoundedRect(r, radius, radius)
        # Top inner highlight.
        hl = QLinearGradient(r.topLeft(), QPointF(r.left(), r.top() + 18))
        hl.setColorAt(0.0, QColor(255, 255, 255, 26))
        hl.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setBrush(QBrush(hl))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(r.adjusted(1, 1, -1, -1), radius - 1, radius - 1)

        accent_key = STATE_ACCENT.get(self.state, "default")
        colors = [QColor(c) for c in ACCENTS[accent_key]]
        orb_c = QPointF(r.left() + 28, r.top() + PILL_H / 2)
        self._paint_orb(p, orb_c, colors)

        text_left = r.left() + 56
        text_right = r.right() - 18
        p.setFont(_font(11))

        if self.state == "listening":
            self._paint_wave(p, QRectF(text_left + 92, r.top() + 14, text_right - text_left - 92, 28), colors)
            p.setPen(TEXT)
            p.drawText(QRectF(text_left, r.top(), 90, PILL_H), Qt.AlignmentFlag.AlignVCenter, "Listening")
        elif self.state == "command":
            pass  # QLineEdit draws itself
        elif self.state == "confirm":
            p.setFont(_font(11.5, QFont.Weight.DemiBold))
            p.setPen(TEXT)
            p.drawText(QRectF(text_left, r.top() + 8, text_right - text_left, 40),
                       Qt.AlignmentFlag.AlignVCenter, self.headline)
            p.setFont(_font(10))
            p.setPen(TEXT_DIM)
            p.drawText(QRectF(r.left() + 20, r.top() + PILL_H - 6, r.width() - 40, 36),
                       int(Qt.AlignmentFlag.AlignLeft) | int(Qt.TextFlag.TextWordWrap), self.subline)
        else:
            chip_w = 0.0
            if self.state == "thinking" and self.model_chip:
                chip_w = self._paint_chip(p, r, self.model_chip)
            main = self.headline or self.subline
            is_dim = not self.headline
            p.setFont(_font(11, QFont.Weight.Medium if not is_dim else QFont.Weight.Normal))
            fm = QFontMetricsF(p.font())
            avail = text_right - text_left - chip_w
            if is_dim:
                # Shimmer across "Thinking…" / "Looking…" / "Transcribing…".
                grad = QLinearGradient(QPointF(text_left, 0), QPointF(text_left + avail, 0))
                pos = (self.phase * 0.6) % 1.4 - 0.2

                def clamp01(v: float) -> float:
                    return min(1.0, max(0.0, v))

                grad.setColorAt(clamp01(pos - 0.2), TEXT_DIM)
                grad.setColorAt(clamp01(pos), TEXT)
                grad.setColorAt(clamp01(pos + 0.2), TEXT_DIM)
                p.setPen(QPen(QBrush(grad), 1))
            else:
                p.setPen(TEXT)
            p.drawText(QRectF(text_left, r.top(), avail, PILL_H), Qt.AlignmentFlag.AlignVCenter,
                       fm.elidedText(main, Qt.TextElideMode.ElideRight, avail))

            if self.state in ("acting", "observing") and self.steps:
                self._paint_steps(p, r, colors[0])
        p.end()

    def _paint_orb(self, p: QPainter, c: QPointF, colors: list[QColor]) -> None:
        t = self.phase
        if self.state == "listening":
            radius = 11 + 7 * min(1.0, self.level * 1.4) + 1.2 * math.sin(t * 6)
        elif self.state in ("thinking", "transcribing", "observing", "acting"):
            radius = 12 + 1.5 * math.sin(t * 3.2)
        else:
            radius = 12 + 0.8 * math.sin(t * 1.6)
        # Halo.
        halo = QRadialGradient(c, radius * 2.1)
        glow = QColor(colors[0])
        glow.setAlpha(70)
        halo.setColorAt(0.0, glow)
        halo.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(halo))
        p.drawEllipse(c, radius * 2.1, radius * 2.1)
        # Core: a radial gradient whose focal point orbits the centre.
        spin = t * (2.4 if self.state in ("thinking", "transcribing", "acting", "observing") else 0.8)
        focal = QPointF(c.x() + math.cos(spin) * radius * 0.45, c.y() + math.sin(spin) * radius * 0.45)
        core = QRadialGradient(c, radius, focal)
        core.setColorAt(0.0, QColor(255, 255, 255, 235))
        core.setColorAt(0.25, colors[0])
        core.setColorAt(0.7, colors[1])
        core.setColorAt(1.0, colors[2])
        p.setBrush(QBrush(core))
        p.drawEllipse(c, radius, radius)
        if self.state == "done":
            p.setPen(QPen(QColor(255, 255, 255, 240), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            path = QPainterPath(QPointF(c.x() - 5, c.y()))
            path.lineTo(c.x() - 1.5, c.y() + 4)
            path.lineTo(c.x() + 5.5, c.y() - 4)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)

    def _paint_wave(self, p: QPainter, area: QRectF, colors: list[QColor]) -> None:
        n = len(self.levels)
        gap = 3.0
        bar_w = max(2.0, (area.width() - gap * (n - 1)) / n)
        grad = QLinearGradient(area.topLeft(), area.topRight())
        grad.setColorAt(0.0, colors[0])
        grad.setColorAt(1.0, colors[2])
        p.setBrush(QBrush(grad))
        p.setPen(Qt.PenStyle.NoPen)
        mid = area.center().y()
        for i, lv in enumerate(self.levels):
            h = max(3.0, min(area.height(), (0.08 + lv) * area.height()))
            x = area.left() + i * (bar_w + gap)
            p.drawRoundedRect(QRectF(x, mid - h / 2, bar_w, h), bar_w / 2, bar_w / 2)

    def _paint_chip(self, p: QPainter, r: QRectF, text: str) -> float:
        p.setFont(_font(8, QFont.Weight.DemiBold))
        fm = QFontMetricsF(p.font())
        w = fm.horizontalAdvance(text) + 16
        chip = QRectF(r.right() - 16 - w, r.top() + (PILL_H - 22) / 2, w, 22)
        p.setPen(QPen(QColor(255, 255, 255, 40), 1))
        p.setBrush(QColor(255, 255, 255, 18))
        p.drawRoundedRect(chip, 11, 11)
        p.setPen(TEXT_DIM)
        p.drawText(chip, Qt.AlignmentFlag.AlignCenter, text)
        return w + 10

    def _paint_steps(self, p: QPainter, r: QRectF, accent: QColor) -> None:
        p.setFont(_font(10))
        fm = QFontMetricsF(p.font())
        steps = self.steps
        start = 0
        running = next((i for i, s in enumerate(steps) if s.status == "running"), None)
        if len(steps) > MAX_STEPS_SHOWN and running is not None:
            start = max(0, min(running - 2, len(steps) - MAX_STEPS_SHOWN))
        p.setPen(QPen(QColor(255, 255, 255, 22), 1))
        p.drawLine(QPointF(r.left() + 18, r.top() + PILL_H - 2), QPointF(r.right() - 18, r.top() + PILL_H - 2))
        for row, step in enumerate(steps[start:start + MAX_STEPS_SHOWN]):
            y = r.top() + PILL_H + row * STEP_ROW + 4
            icon_c = QPointF(r.left() + 30, y + STEP_ROW / 2)
            self._paint_step_icon(p, icon_c, step.status, accent)
            p.setPen(TEXT if step.status in ("running", "done") else TEXT_DIM)
            avail = r.width() - 70
            p.drawText(QRectF(r.left() + 48, y, avail, STEP_ROW), Qt.AlignmentFlag.AlignVCenter,
                       fm.elidedText(step.label, Qt.TextElideMode.ElideRight, avail))

    def _paint_step_icon(self, p: QPainter, c: QPointF, status: str, accent: QColor) -> None:
        p.setBrush(Qt.BrushStyle.NoBrush)
        if status == "running":
            p.setPen(QPen(accent, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            start = int(-self.phase * 360 * 1.5) % 360
            p.drawArc(QRectF(c.x() - 6, c.y() - 6, 12, 12), start * 16, 270 * 16)
        elif status == "done":
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#3DDC97"))
            p.drawEllipse(c, 7, 7)
            p.setPen(QPen(QColor(10, 30, 20), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            path = QPainterPath(QPointF(c.x() - 3, c.y()))
            path.lineTo(c.x() - 0.8, c.y() + 2.4)
            path.lineTo(c.x() + 3.2, c.y() - 2.6)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        elif status in ("error", "denied"):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#FF5A5F") if status == "error" else QColor("#FFB020"))
            p.drawEllipse(c, 7, 7)
            p.setPen(QPen(QColor(30, 10, 10), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(c.x() - 2.6, c.y() - 2.6), QPointF(c.x() + 2.6, c.y() + 2.6))
            p.drawLine(QPointF(c.x() + 2.6, c.y() - 2.6), QPointF(c.x() - 2.6, c.y() + 2.6))
        else:
            p.setPen(QPen(QColor(255, 255, 255, 60), 1.4))
            p.drawEllipse(c, 6, 6)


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

    def __init__(self, accent: str, position: str, autohide_s: float,
                 on_command: Callable[[str], None], on_stop: Callable[[], None],
                 on_quit: Callable[[], None], on_open_logs: Callable[[], None],
                 confirm_flag: threading.Event | None = None) -> None:
        super().__init__()
        self.window = OverlayWindow(accent, position, autohide_s)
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
        act_logs = QAction("Open logs folder", menu)
        act_logs.triggered.connect(on_open_logs)
        act_quit = QAction("Quit Claude-Skyfall", menu)
        act_quit.triggered.connect(on_quit)
        for a in (act_cmd, act_stop):
            menu.addAction(a)
        menu.addSeparator()
        menu.addAction(act_logs)
        menu.addAction(act_quit)
        self._menu = menu
        self.tray.setContextMenu(menu)
        self.tray.show()

    # ------------------------------------------------------- AgentUI protocol
    def state(self, name: str, info: dict[str, Any]) -> None:
        self._sig_state.emit(name, dict(info))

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
