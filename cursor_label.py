"""The click ring: a soft ring that blooms where Skyfall clicked at a bare screen point.

Clicks on a known control get an outline around the control instead (marks.py). The pointer-following
step label that used to live here is gone: it only repeated the top bar. What remains is the ring and
the physical-to-Qt coordinate mapping both use.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QEasingCurve, QPoint, QPointF, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

from subtitles import make_overlay_window, protect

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
