"""A small label that travels with the mouse pointer while Skyfall acts: "Click “Send”", "Type “hello”".

It sits just below-right of the pointer (flipping left/up near the screen's edges), follows it at
60 fps only while it is shown, and fades out shortly after the batch ends. Like the subtitles it is
click-through, never activated and kept out of screen captures: it sits right where Skyfall clicks.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEasingCurve, QPoint, QPointF, QRect, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QColor, QCursor, QFont, QFontMetricsF, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

from subtitles import font, make_overlay_window, paint_dot, paint_glass, protect

MARGIN = 18                  # shadow room
PILL_H = 28.0
PAD_X = 11.0
DOT_W = 15.0
MAX_TEXT_W = 260.0
OFFSET = QPoint(16, 20)      # below-right of the pointer tip
EDGE_GAP = 6
FOLLOW_MS = 16
TEXT = QColor(238, 238, 242)


def place_near(cursor: QPoint, size: tuple[int, int], screen: QRect) -> QPoint:
    """Top-left of a box of ``size`` (incl. margins) next to ``cursor``, kept inside ``screen``.

    Below-right by default; to the left when it would cross the right edge, above when it would
    cross the bottom one.
    """
    w, h = size
    x = cursor.x() + OFFSET.x() - MARGIN
    y = cursor.y() + OFFSET.y() - MARGIN
    if x + w - MARGIN > screen.right() - EDGE_GAP:
        x = cursor.x() - OFFSET.x() // 2 - (w - MARGIN)
    if y + h - MARGIN > screen.bottom() - EDGE_GAP:
        y = cursor.y() - OFFSET.y() // 2 - (h - MARGIN)
    x = max(screen.left() - MARGIN + EDGE_GAP, x)
    y = max(screen.top() - MARGIN + EDGE_GAP, y)
    return QPoint(int(x), int(y))


class CursorLabel(QWidget):
    """``show_label(text)`` while a step runs; ``hide_soon()`` when the batch is over."""

    def __init__(self, accent: str = "#FF8A4C",
                 cursor_pos: Callable[[], QPoint] | None = None,
                 screen_at: Callable[[QPoint], QRect] | None = None) -> None:
        super().__init__(None)
        make_overlay_window(self)
        self.accent = QColor(accent)
        self.text = ""
        self._shown_text = ""
        self._cursor_pos = cursor_pos or QCursor.pos          # logical coordinates, any DPI mix
        self._screen_at = screen_at or self._qt_screen_at
        self._hwnd = 0
        self._reveal = 0.0
        self.paint_ms = 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_reveal)
        self._anim.finished.connect(self._after_anim)
        self._follow = QTimer(self)
        self._follow.setInterval(FOLLOW_MS)
        self._follow.timeout.connect(self.follow)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._fade_out)

    @staticmethod
    def _qt_screen_at(pos: QPoint) -> QRect:
        scr = QGuiApplication.screenAt(pos) or QGuiApplication.primaryScreen()
        return scr.geometry() if scr is not None else QRect(0, 0, 1920, 1080)

    # ------------------------------------------------------------------ API
    def show_label(self, text: str) -> None:
        text = " ".join(text.split())
        if not text:
            return
        self._hide_timer.stop()
        self.text = text
        fm = QFontMetricsF(self._font())
        self._shown_text = fm.elidedText(text, Qt.TextElideMode.ElideRight, MAX_TEXT_W)
        tw = fm.horizontalAdvance(self._shown_text)
        self.resize(int(PAD_X + DOT_W + tw + PAD_X + 2 * MARGIN + 1), int(PILL_H + 2 * MARGIN))
        self.follow()
        if not self.isVisible():
            self._reveal = 0.0
            self.show()
        if not self._follow.isActive():
            self._follow.start()
        if self._reveal < 1.0:
            self._animate(1.0, 150)
        self.update()

    def hide_soon(self, delay_ms: int = 700) -> None:
        if self.isVisible() and not self._hide_timer.isActive():
            self._hide_timer.start(delay_ms)

    def hide_now(self) -> None:
        self._hide_timer.stop()
        self._follow.stop()
        self._anim.stop()
        self._reveal = 0.0
        self.hide()

    def follow(self) -> None:
        pos = self._cursor_pos()
        target = place_near(pos, (self.width(), self.height()), self._screen_at(pos))
        if target != self.pos():
            self.move(target)

    # -------------------------------------------------------------- internals
    def _font(self) -> QFont:
        return font(9.0, QFont.Weight.DemiBold)

    def _fade_out(self) -> None:
        self._animate(0.0, 220)

    def _animate(self, to: float, ms: int) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._reveal)
        self._anim.setEndValue(to)
        self._anim.setDuration(ms)
        self._anim.start()

    def _on_reveal(self, v: Any) -> None:
        self._reveal = float(v)
        self.update()

    def _after_anim(self) -> None:
        if self._reveal <= 0.01:
            self._follow.stop()
            self.hide()

    def showEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().showEvent(event)
        hwnd = int(self.winId())
        if hwnd != self._hwnd:
            self._hwnd = hwnd
            protect(hwnd)

    def paintEvent(self, _event) -> None:  # noqa: ANN001, N802 - Qt override
        t0 = time.perf_counter()
        if not self._shown_text:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.setOpacity(max(0.0, min(1.0, self._reveal)))
        scale = 0.92 + 0.08 * self._reveal                     # a small pop as it appears
        r = QRectF(MARGIN, MARGIN, self.width() - 2 * MARGIN, PILL_H)
        p.translate(r.center())
        p.scale(scale, scale)
        p.translate(-r.center())
        paint_glass(p, r, PILL_H / 2)
        paint_dot(p, QPointF(r.left() + PAD_X + 3.5, r.center().y()), self.accent, 3.0)
        p.setFont(self._font())
        p.setPen(TEXT)
        p.drawText(QRectF(r.left() + PAD_X + DOT_W, r.top(), r.width() - PAD_X - DOT_W, r.height()),
                   Qt.AlignmentFlag.AlignVCenter, self._shown_text)
        p.end()
        self.paint_ms = (time.perf_counter() - t0) * 1000


RING_SIZE = 64
RING_MS = 420


def native_to_logical(x: int, y: int, screens: list[Any] | None = None) -> QPoint:
    """Physical desktop pixels (SendInput, GetCursorPos) -> Qt's logical coordinates.

    With per-monitor DPI, Qt keeps each screen's top-left at its physical position and scales
    the rest of the screen by its device pixel ratio, so the mapping is per screen.
    """
    for scr in screens if screens is not None else QGuiApplication.screens():
        g = scr.geometry()
        dpr = scr.devicePixelRatio() or 1.0
        if g.x() <= x < g.x() + g.width() * dpr and g.y() <= y < g.y() + g.height() * dpr:
            return QPoint(int(round(g.x() + (x - g.x()) / dpr)), int(round(g.y() + (y - g.y()) / dpr)))
    return QPoint(int(x), int(y))


class ClickRing(QWidget):
    """A soft ring that blooms and fades where Skyfall just clicked, so you can follow what it does."""

    def __init__(self, accent: str = "#FF8A4C") -> None:
        super().__init__(None)
        make_overlay_window(self)
        self.accent = QColor(accent)
        self.resize(RING_SIZE, RING_SIZE)
        self._t = 1.0
        self._hwnd = 0
        self._anim = QVariantAnimation(self)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setDuration(RING_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_t)
        self._anim.finished.connect(self.hide)

    def flash_at_native(self, x: int, y: int) -> None:
        """Flash at a point in physical desktop pixels (where Skyfall's click landed)."""
        self.flash_at(native_to_logical(x, y))

    def flash_at(self, pos: QPoint) -> None:
        self.move(pos.x() - RING_SIZE // 2, pos.y() - RING_SIZE // 2)
        self._t = 0.0
        if not self.isVisible():
            self.show()
        self._anim.stop()
        self._anim.start()

    def _on_t(self, v: Any) -> None:
        self._t = float(v)
        self.update()

    def showEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().showEvent(event)
        hwnd = int(self.winId())
        if hwnd != self._hwnd:
            self._hwnd = hwnd
            protect(hwnd)

    def paintEvent(self, _event) -> None:  # noqa: ANN001, N802 - Qt override
        if self._t >= 1.0:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = QPointF(RING_SIZE / 2, RING_SIZE / 2)
        radius = 7 + 21 * self._t
        fade = (1 - self._t) ** 1.4
        col = QColor(self.accent)
        col.setAlphaF(0.9 * fade)
        p.setPen(QPen(col, 2.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, radius, radius)
        fill = QColor(self.accent)
        fill.setAlphaF(0.18 * fade)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fill)
        p.drawEllipse(c, radius * 0.7, radius * 0.7)
        p.end()
