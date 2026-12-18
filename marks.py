"""On-screen marks: Skyfall shows *where*, the top bar says what and why.

Like Skydive's overlay, marks sit next to the thing they are about, never at the mouse pointer:

- **highlight**: a soft outline around the control Skyfall is acting on, gone a moment later;
- **note**: a few words beside a control, only when they add something the top bar doesn't say;
- **point**: a numbered note plus an outline that stays (guide mode, "where is ...?" answers) until
  you close it (its X), press Esc, say "clear the marks", or start something new;
- **review**: a countdown card beside a Send / Post button; Esc or the mouse stops it.

Every mark is its own small window (frameless, always on top, never activated, kept out of screen
captures), reused from a small pool. They repaint only when they change, animate briefly (not at all
with Windows' "Show animations" off), and use no timers while nothing is pinned. Pinned marks follow
their window when it moves (a WinEvent hook limited to that app) and refresh the control's position a
few times a second, hiding while the app is minimised, cloaked or behind another app.

Coordinates: anchors arrive in physical desktop pixels (UI Automation); each mark maps them with the
geometry and scale of the screen it is on, and stays on that one screen.
"""

from __future__ import annotations

import itertools
import math
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPointF,
    QRectF,
    QSizeF,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QWidget

import os_control as osc
from marks_api import RECT_UNKNOWN, Anchor
from subtitles import font, make_overlay_window, paint_glass, protect, text_layout

MARGIN = 18                    # shadow room around every mark's body
GAP = 10.0                     # between a control and its note
EDGE_PAD = 8.0                 # notes keep this far inside the screen's work area
NOTE_MAX_W = 280.0             # text width before wrapping (at TEXT_SCALE 1)
NOTE_LINES = 2
HL_PAD = 5.0                   # the outline sits this far outside the control
HL_RADIUS = 9.0
POINT_RING_R = 16.0            # vision anchors (no control rectangle): a ring of this radius
HIGHLIGHT_S = 1.2              # an action highlight stays this long, then fades
MAX_PINNED = 4
TRACK_FAST_MS = 200            # pinned marks: control position refresh, 5 Hz just after a change...
TRACK_SLOW_MS = 1000           # ...then 1 Hz (a query into the app's accessibility layer each time)
TRACK_BOOST_S = 5.0            # how long "just after" a pin or a window event lasts
LOST_GRACE_S = 0.6             # a control must be missing this long before its mark hides (no flicker)
FOLLOW_MS = 33                 # while their window is being dragged (between move-size start and end)
FOLLOW_MAX_S = 30.0            # a missed "move ended" event can't leave the follow timer running
PIN_MAX_AGE_S = 600.0          # guide marks nobody closed go away after 10 minutes
WIDE_RATIO = 3.0               # a control at least 3x as wide as tall...
WIDE_MAX_H = 64.0              # ...and at most this tall (logical px) is a row: notes go beside it
NEARBY_WEIGHT = 0.25           # how much covering a neighbouring control counts against a placement
TEXT = QColor(240, 240, 244)
TEXT_DIM = QColor(160, 160, 172)
INK = QColor(14, 14, 18)
MODES = ("smart", "asked", "off")


# =============================================================================
# Coordinates
# =============================================================================
def _screens() -> list[Any]:
    return list(QGuiApplication.screens())


def _screen_for_native(x: int, y: int, screens: Sequence[Any]) -> Any:
    for scr in screens:
        g = scr.geometry()
        dpr = scr.devicePixelRatio() or 1.0
        if g.x() <= x < g.x() + g.width() * dpr and g.y() <= y < g.y() + g.height() * dpr:
            return scr
    return screens[0] if screens else None


def native_rect_to_logical(rect: tuple[int, int, int, int], screens: Sequence[Any] | None = None) -> QRectF:
    """A physical-pixel rectangle -> Qt logical coordinates, with the scale of the screen at its centre
    (a control is drawn on one screen; mapping its corners separately could straddle two)."""
    screens = list(screens) if screens is not None else _screens()
    left, top, right, bottom = rect
    scr = _screen_for_native((left + right) // 2, (top + bottom) // 2, screens)
    if scr is None:
        return QRectF(left, top, right - left, bottom - top)
    g = scr.geometry()
    dpr = scr.devicePixelRatio() or 1.0
    return QRectF(g.x() + (left - g.x()) / dpr, g.y() + (top - g.y()) / dpr,
                  (right - left) / dpr, (bottom - top) / dpr)


def anchor_target(anchor: Anchor, screens: Sequence[Any] | None = None) -> QRectF:
    """The anchor's area in logical coordinates: the control's rectangle, or a small square at a point."""
    if anchor.rect is not None:
        return native_rect_to_logical(anchor.rect, screens)
    x, y = int(anchor.x or 0), int(anchor.y or 0)
    r = native_rect_to_logical((x, y, x + 1, y + 1), screens)
    c = r.topLeft()
    return QRectF(c.x() - POINT_RING_R, c.y() - POINT_RING_R, 2 * POINT_RING_R, 2 * POINT_RING_R)


def nearby_logical(anchor: Anchor, screens: Sequence[Any] | None = None,
                   shift: tuple[int, int] = (0, 0)) -> list[QRectF]:
    """The anchor's neighbouring controls in logical coordinates (moved along if the control moved)."""
    dx, dy = shift
    return [native_rect_to_logical((r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy), screens)
            for r in anchor.nearby]


def on_screen(target: QRectF, screens: Sequence[Any] | None = None) -> bool:
    """Is any part of ``target`` (logical coordinates) on a screen? A control that scrolled away, or one
    UI Automation reports at (-32000, -32000), must not get a mark clamped into a screen corner."""
    if not (math.isfinite(target.x()) and math.isfinite(target.y())
            and math.isfinite(target.width()) and math.isfinite(target.height())):
        return False
    screens = list(screens) if screens is not None else _screens()
    if not screens:
        return True
    probe = target.normalized()
    return any(not probe.intersected(QRectF(scr.geometry())).isEmpty() for scr in screens)


def work_area_for(target: QRectF, screens: Sequence[Any] | None = None) -> QRectF:
    screens = list(screens) if screens is not None else _screens()
    c = target.center().toPoint()
    for scr in screens:
        if scr.geometry().contains(c):
            return QRectF(scr.availableGeometry())
    scr = QGuiApplication.primaryScreen() if screens is None or not screens else screens[0]
    return QRectF(scr.availableGeometry()) if scr is not None else QRectF(0, 0, 1920, 1080)


# =============================================================================
# Placement: offset -> preferred side (away from the pointer) -> flip -> shift
# =============================================================================
SIDES = ("bottom", "right", "top", "left")


def _overlap(a: QRectF, b: QRectF) -> float:
    r = a.intersected(b)
    return 0.0 if r.isEmpty() else r.width() * r.height()


def is_wide(target: QRectF) -> bool:
    """A list row, table row or menu item: wide and short, with neighbours above and below it."""
    return target.height() <= WIDE_MAX_H and target.width() >= WIDE_RATIO * max(1.0, target.height())


def side_order(target: QRectF, pointer: QPointF | None) -> list[str]:
    """Below first, as people read down; but never on the side the pointer is on, so a note doesn't sit
    under the hand (or under Skyfall's own next click).

    A wide, short target (a row) is different: above or below it are the neighbouring rows, whose text a
    note would cover, so it goes beside the row (right, then left: the pointer only swaps those two),
    and only then below or above."""
    if is_wide(target):
        order = ["right", "left", "bottom", "top"]
        if pointer is not None and pointer.x() > target.center().x():
            order[0], order[1] = "left", "right"
        return order
    order = list(SIDES)
    if pointer is None:
        return order
    c = target.center()
    dx, dy = pointer.x() - c.x(), pointer.y() - c.y()
    if abs(dy) >= abs(dx):
        near, far = ("bottom", "top") if dy > 0 else ("top", "bottom")
    else:
        near, far = ("right", "left") if dx > 0 else ("left", "right")
    order.remove(far)
    order.insert(0, far)
    order.remove(near)
    order.append(near)
    return order


def place_box(target: QRectF, size: QSizeF, area: QRectF, avoid: Sequence[QRectF] = (),
              pointer: QPointF | None = None, gap: float = GAP, pad: float = EDGE_PAD,
              nearby: Sequence[QRectF] = ()) -> tuple[QRectF, str]:
    """Where a box of ``size`` goes next to ``target`` (all logical coordinates).

    Tries each side in order; on a side, centres the box on the target (a row's note: aligned to its
    right end, where rows are usually emptier), then slides it along that side to stay inside ``area``
    (minus ``pad``). A side that would need the box to cover the target is out unless nothing else
    works; among sides that fit, the one overlapping ``avoid`` least wins, with covering ``nearby``
    controls counting a quarter as much (ties: the preferred order). -> (box, side)
    """
    inner = area.adjusted(pad, pad, -pad, -pad)
    w, h = size.width(), size.height()
    wide = is_wide(target)
    best: tuple[float, int, QRectF, str] | None = None
    for rank, side in enumerate(side_order(target, pointer)):
        if side == "bottom":
            x = target.right() - w if wide else target.center().x() - w / 2
            y = target.bottom() + gap
        elif side == "top":
            x = target.right() - w if wide else target.center().x() - w / 2
            y = target.top() - gap - h
        elif side == "right":
            x, y = target.right() + gap, target.center().y() - h / 2
        else:
            x, y = target.left() - gap - w, target.center().y() - h / 2
        fits = (side == "bottom" and y + h <= inner.bottom()) or (side == "top" and y >= inner.top()) \
            or (side == "right" and x + w <= inner.right()) or (side == "left" and x >= inner.left())
        # slide along the side to stay on screen
        x = min(max(x, inner.left()), max(inner.left(), inner.right() - w))
        y = min(max(y, inner.top()), max(inner.top(), inner.bottom() - h))
        box = QRectF(x, y, w, h)
        covers = _overlap(box, target.adjusted(-2, -2, 2, 2)) > 0
        score = (0.0 if fits and not covers else 1e12) + sum(_overlap(box, a) for a in avoid) \
            + NEARBY_WEIGHT * sum(_overlap(box, n) for n in nearby)
        if best is None or (score, rank) < (best[0], best[1]):
            best = (score, rank, box, side)
    assert best is not None
    return best[2], best[3]


# =============================================================================
# Windows
# =============================================================================
class _MarkWindow(QWidget):
    """Base: an overlay window with a short reveal; repaints only while it animates or changes."""

    closed = Signal()

    def __init__(self, accent: QColor, clickable: bool = False) -> None:
        super().__init__(None)
        make_overlay_window(self)
        if clickable:                                  # pinned notes: their X takes a click
            self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, False)
            self.setMouseTracking(True)
        self.clickable = clickable
        self.accent = QColor(accent)
        self.scale = 1.0
        self.motion = True
        self.reveal = 0.0
        self.paint_ms = 0.0
        self._hwnd = 0
        self._input_active = False
        self._anim = QVariantAnimation(self)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_reveal)
        self._anim.finished.connect(self._after_anim)
        self._ttl = QTimer(self)
        self._ttl.setSingleShot(True)
        self._ttl.timeout.connect(self.fade_out)

    @property
    def hwnd(self) -> int:
        return self._hwnd

    def appear(self, ttl_s: float = 0.0) -> None:
        self._ttl.stop()
        if not self.isVisible():
            self.reveal = 0.0 if self.motion else 1.0
            self.show()
        if self.reveal < 1.0:
            self._animate(1.0, 160)
        if ttl_s > 0:
            self._ttl.start(int(ttl_s * 1000))
        self.update()

    def fade_out(self) -> None:
        self._ttl.stop()
        if not self.isVisible():
            return
        if self.motion:
            self._animate(0.0, 260)
        else:
            self.reveal = 0.0
            self.hide()

    def hide_now(self) -> None:
        self._ttl.stop()
        self._anim.stop()
        self.reveal = 0.0
        self.hide()

    def set_input_active(self, on: bool) -> None:
        """While Skyfall sends input, even a clickable mark lets clicks through (Claude can't see it)."""
        self._input_active = on
        if self.clickable and self._hwnd:
            osc.set_click_through(self._hwnd, on)

    def _animate(self, to: float, ms: int) -> None:
        self._anim.stop()
        self._anim.setStartValue(self.reveal)
        self._anim.setEndValue(to)
        self._anim.setDuration(ms)
        self._anim.start()

    def _on_reveal(self, v: Any) -> None:
        self.reveal = float(v)
        self.update()

    def _after_anim(self) -> None:
        if self.reveal <= 0.01:
            self.hide()

    def showEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().showEvent(event)
        hwnd = int(self.winId())
        if hwnd != self._hwnd:
            self._hwnd = hwnd
            protect(hwnd)                              # no-activate, out of captures, click-through
            if self.clickable and osc.IS_WINDOWS and not self._input_active:
                osc.set_click_through(hwnd, False)


class Highlight(_MarkWindow):
    """A soft outline around a control (or a ring at a point)."""

    def __init__(self, accent: QColor) -> None:
        super().__init__(accent)
        self.target = QRectF()
        self.round = False
        self.strong = False                            # pinned / review: a touch brighter

    def set_target(self, target: QRectF, round_: bool) -> None:
        self.target, self.round = QRectF(target), round_
        m = MARGIN + HL_PAD
        geo = target.adjusted(-m, -m, m, m).toAlignedRect()
        if geo != self.geometry():
            self.setGeometry(geo)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: ANN001, N802 - Qt override
        t0 = time.perf_counter()
        if self.reveal <= 0.0:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setOpacity(min(1.0, self.reveal))
        local = QRectF(self.target).translated(-self.x(), -self.y())
        grow = 4.0 * (1.0 - self.reveal)                # settles inward as it appears
        r = local.adjusted(-HL_PAD - grow, -HL_PAD - grow, HL_PAD + grow, HL_PAD + grow)
        radius = min(r.width(), r.height()) / 2 if self.round else min(HL_RADIUS, min(r.width(), r.height()) / 2)
        glow = QColor(self.accent)
        for width, alpha in ((9.0, 0.10), (5.0, 0.16)):     # soft halo, no blur pass needed
            glow.setAlphaF(alpha)
            p.setPen(QPen(glow, width))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r, radius, radius)
        fill = QColor(self.accent)
        fill.setAlphaF(0.10 if self.strong else 0.07)
        line = QColor(self.accent)
        line.setAlphaF(1.0 if self.strong else 0.92)
        p.setBrush(fill)
        p.setPen(QPen(line, 2.0))
        p.drawRoundedRect(r, radius, radius)
        p.end()
        self.paint_ms = (time.perf_counter() - t0) * 1000


class Note(_MarkWindow):
    """A few words next to a control, with a small notch pointing at it; optional step number and X."""

    def __init__(self, accent: QColor, clickable: bool = False) -> None:
        super().__init__(accent, clickable)
        self.text = ""
        self.number: int | None = None
        self.side = "bottom"
        self.box = QRectF()
        self.target = QRectF()
        self._hover_x = False

    # ---- size and position
    def _font(self) -> QFont:
        return font(10.5 * self.scale, QFont.Weight.Medium)

    def _badge(self) -> float:
        return (20.0 * self.scale) if self.number is not None else 0.0

    def _x_size(self) -> float:
        return 16.0 * self.scale if self.clickable else 0.0

    def body_size(self) -> QSizeF:
        fm = QFontMetricsF(self._font())
        pad_x, pad_y = 13.0 * self.scale, 9.0 * self.scale
        lead = self._badge() + (8.0 * self.scale if self.number is not None else 0.0)
        tail = self._x_size() + (6.0 * self.scale if self.clickable else 0.0)
        max_w = NOTE_MAX_W * self.scale
        one = fm.horizontalAdvance(self.text)
        text_w = min(one, max_w)
        _, tops = text_layout(self.text, self._font(), max_w)
        lines = max(1, min(NOTE_LINES, len(tops)))
        text_h = lines * fm.height()
        h = max(text_h, self._badge()) + 2 * pad_y
        return QSizeF(math.ceil(pad_x + lead + text_w + tail + pad_x + 1), math.ceil(h))

    def place(self, target: QRectF, area: QRectF, avoid: Sequence[QRectF], pointer: QPointF | None,
              nearby: Sequence[QRectF] = ()) -> QRectF:
        self.target = QRectF(target)
        self.box, self.side = place_box(target, self.body_size(), area, avoid, pointer, nearby=nearby)
        geo = self.box.adjusted(-MARGIN, -MARGIN, MARGIN, MARGIN).toAlignedRect()
        if geo != self.geometry():
            self.setGeometry(geo)
        self.update()
        return self.box

    # ---- input (pinned notes only)
    def _x_rect(self) -> QRectF:
        s = self._x_size()
        b = self.box.translated(-self.x(), -self.y())
        return QRectF(b.left() - s * 0.35, b.top() - s * 0.35, s, s)       # upper-left corner, like Skydive

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        hover = self._x_rect().adjusted(-4, -4, 4, 4).contains(event.position())
        if hover != self._hover_x:
            self._hover_x = hover
            self.update()

    def leaveEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().leaveEvent(event)
        if self._hover_x:
            self._hover_x = False
            self.update()

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        if self.clickable and event.button() == Qt.MouseButton.LeftButton:
            self.closed.emit()                         # anywhere on a pinned note closes it

    # ---- paint
    def paintEvent(self, _event) -> None:  # noqa: ANN001, N802 - Qt override
        t0 = time.perf_counter()
        if self.reveal <= 0.0 or not self.text:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.setOpacity(min(1.0, self.reveal))
        b = self.box.translated(-self.x(), -self.y())
        slide = 5.0 * (1.0 - self.reveal)                # glides out from the control
        dx, dy = {"bottom": (0, -slide), "top": (0, slide), "right": (-slide, 0), "left": (slide, 0)}[self.side]
        p.translate(dx, dy)
        radius = min(10.0 * self.scale, b.height() / 2)
        paint_glass(p, b, radius)
        self._paint_notch(p, b)
        pad_x = 13.0 * self.scale
        x = b.left() + pad_x
        if self.number is not None:                      # step number badge
            d = self._badge()
            c = QPointF(x + d / 2, b.center().y())
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(self.accent)
            p.drawEllipse(c, d / 2, d / 2)
            p.setPen(INK)
            p.setFont(font(8.5 * self.scale, QFont.Weight.Bold))
            p.drawText(QRectF(c.x() - d / 2, c.y() - d / 2, d, d), Qt.AlignmentFlag.AlignCenter, str(self.number))
            x += d + 8.0 * self.scale
        f = self._font()
        width = b.right() - pad_x - x - (self._x_size() + 6.0 * self.scale if self.clickable else 0.0)
        layout, tops = text_layout(self.text, f, max(10.0, width))
        lh = QFontMetricsF(f).height()
        n = min(NOTE_LINES, len(tops))
        top = b.center().y() - n * lh / 2
        p.setPen(TEXT)
        p.save()
        p.setClipRect(QRectF(x - 1, top, width + 2, n * lh + 1))
        layout.draw(p, QPointF(x, top))
        p.restore()
        if self.clickable:
            self._paint_x(p)
        p.end()
        self.paint_ms = (time.perf_counter() - t0) * 1000

    def _paint_notch(self, p: QPainter, b: QRectF) -> None:
        """A small triangle on the side facing the control, aimed at its centre."""
        t = self.target.translated(-self.x(), -self.y())
        s = 6.0 * self.scale
        path = QPainterPath()
        if self.side in ("bottom", "top"):
            cx = min(max(t.center().x(), b.left() + 14), b.right() - 14)
            y = b.top() if self.side == "bottom" else b.bottom()
            tip = y - s if self.side == "bottom" else y + s
            path.moveTo(cx - s, y)
            path.lineTo(cx, tip)
            path.lineTo(cx + s, y)
        else:
            cy = min(max(t.center().y(), b.top() + 10), b.bottom() - 10)
            x = b.left() if self.side == "right" else b.right()
            tip = x - s if self.side == "right" else x + s
            path.moveTo(x, cy - s)
            path.lineTo(tip, cy)
            path.lineTo(x, cy + s)
        path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(7, 7, 10, 246))
        p.drawPath(path)

    def _paint_x(self, p: QPainter) -> None:
        r = self._x_rect()
        p.setPen(QPen(QColor(255, 255, 255, 40), 1.0))
        p.setBrush(QColor(38, 38, 46) if not self._hover_x else QColor(70, 70, 82))
        p.drawEllipse(r)
        k = r.width() * 0.22
        c = r.center()
        p.setPen(QPen(TEXT if self._hover_x else TEXT_DIM, 1.4 * self.scale, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(c.x() - k, c.y() - k), QPointF(c.x() + k, c.y() + k))
        p.drawLine(QPointF(c.x() - k, c.y() + k), QPointF(c.x() + k, c.y() - k))


class ReviewCard(_MarkWindow):
    """"Sending in 3 s · Esc to stop": a countdown beside a send-like button."""

    def __init__(self, accent: QColor) -> None:
        super().__init__(accent)
        self.title = ""
        self.seconds = 3.0
        self.started = 0.0
        self.box = QRectF()
        self.target = QRectF()
        self.side = "bottom"
        self._tick = QTimer(self)
        self._tick.timeout.connect(self.update)

    def body_size(self) -> QSizeF:
        s = self.scale
        f = font(10.0 * s, QFont.Weight.DemiBold)
        w = max(QFontMetricsF(f).horizontalAdvance(self._headline()),
                QFontMetricsF(font(8.5 * s)).horizontalAdvance(self._hint()))
        return QSizeF(math.ceil(14 * s + 30 * s + 12 * s + w + 16 * s), math.ceil(52 * s))

    def _left(self) -> float:
        return max(0.0, self.seconds - (time.monotonic() - self.started))

    def _headline(self) -> str:
        title = re.sub(r"\s+in\s+\d+(?:\.\d+)?\s*s\b\.?$", "", self.title.strip()) or "Sending"
        return f"{title} in {math.ceil(self._left()) if self.started else int(self.seconds)} s"

    @staticmethod
    def _hint() -> str:
        return "Esc to stop · Enter to go now"

    def start(self, title: str, seconds: float, target: QRectF, area: QRectF, avoid: Sequence[QRectF],
              pointer: QPointF | None) -> None:
        self.title, self.seconds, self.started = title, max(0.1, seconds), time.monotonic()
        self.target = QRectF(target)
        self.box, self.side = place_box(target, self.body_size(), area, avoid, pointer)
        self.setGeometry(self.box.adjusted(-MARGIN, -MARGIN, MARGIN, MARGIN).toAlignedRect())
        # Smooth ring with animations on; otherwise only the number changes, once a second.
        self._tick.start(33 if self.motion else 1000)
        self.appear()

    def stop(self) -> None:
        self._tick.stop()
        self.fade_out()

    def paintEvent(self, _event) -> None:  # noqa: ANN001, N802 - Qt override
        t0 = time.perf_counter()
        if self.reveal <= 0.0 or not self.title:
            return
        s = self.scale
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.setOpacity(min(1.0, self.reveal))
        b = self.box.translated(-self.x(), -self.y())
        paint_glass(p, b, min(14.0 * s, b.height() / 2))
        c = QPointF(b.left() + 14 * s + 15 * s, b.center().y())
        rad = 12.5 * s
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 34), 3.0 * s))
        p.drawEllipse(c, rad, rad)
        frac = self._left() / self.seconds if self.seconds else 0.0
        if self.motion:
            arc = QPen(self.accent, 3.0 * s, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            p.setPen(arc)
            p.drawArc(QRectF(c.x() - rad, c.y() - rad, 2 * rad, 2 * rad), 90 * 16, int(360 * 16 * frac))
        else:
            p.setPen(QPen(self.accent, 3.0 * s))
            p.drawEllipse(c, rad, rad)
        p.setPen(TEXT)
        p.setFont(font(9.0 * s, QFont.Weight.Bold))
        p.drawText(QRectF(c.x() - rad, c.y() - rad, 2 * rad, 2 * rad), Qt.AlignmentFlag.AlignCenter,
                   str(max(1, math.ceil(self._left()))))
        x = c.x() + rad + 12 * s
        p.setFont(font(10.0 * s, QFont.Weight.DemiBold))
        p.drawText(QRectF(x, b.top() + 8 * s, b.right() - x, 20 * s), Qt.AlignmentFlag.AlignVCenter,
                   self._headline())
        p.setPen(TEXT_DIM)
        p.setFont(font(8.5 * s))
        p.drawText(QRectF(x, b.top() + 26 * s, b.right() - x, 18 * s), Qt.AlignmentFlag.AlignVCenter,
                   self._hint())
        p.end()
        self.paint_ms = (time.perf_counter() - t0) * 1000


# =============================================================================
# The layer
# =============================================================================
@dataclass
class Pinned:
    id: str
    anchor: Anchor
    text: str
    number: int | None
    highlight: Highlight
    note: Note
    rect: tuple[int, int, int, int] | None = None      # latest known control rectangle (physical)
    frame: tuple[int, int, int, int] | None = None     # its window when that was measured
    hidden: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


RectSource = Callable[[Anchor], "tuple[int, int, int, int] | None"]


def _default_window_frame(hwnd: int) -> tuple[int, int, int, int] | None:
    if not osc.IS_WINDOWS or not hwnd or not osc.is_window(hwnd):
        return None
    try:
        return osc.window_rect(hwnd).as_tuple()
    except Exception:  # noqa: BLE001 - window went away
        return None


def _default_window_visible(hwnd: int) -> bool:
    """Is that window's content on screen: not minimised or cloaked, and its app in front (or us)?"""
    if not osc.IS_WINDOWS or not hwnd:
        return True
    if osc.window_hidden(hwnd):
        return False
    fg = osc.foreground_window()
    if not fg:
        return True
    if osc.root_window(fg) == osc.root_window(hwnd) or osc.window_pid(fg) == os.getpid():
        return True
    return osc.window_pid(fg) == osc.window_pid(hwnd)


class MarksLayer(QObject):
    """Owns every mark window. Call only on the UI thread (OverlayController marshals for the agent)."""

    removed = Signal(str)               # a pinned mark went away (X, Esc, clear, replaced)
    _rects_ready = Signal(object)       # {id: rect | None} from the background refresh

    def __init__(self, accent: str = "#FF8A4C", *, mode: str = "smart", scale: float = 1.0,
                 avoid: Callable[[], list[QRectF]] | None = None,
                 rect_source: RectSource | None = None,
                 window_frame: Callable[[int], tuple[int, int, int, int] | None] | None = None,
                 window_visible: Callable[[int], bool] | None = None,
                 pointer: Callable[[], QPointF | None] | None = None,
                 screens: Callable[[], Sequence[Any]] | None = None,
                 async_refresh: bool = True) -> None:
        super().__init__()
        self.accent = QColor(accent)
        self.mode = mode if mode in MODES else "smart"
        self.scale = scale
        self.suppressed = False
        self.input_active = False
        self.busy = False                 # a task is running: no accessibility queries into other apps
        self.motion = osc.animations_enabled()
        self.avoid = avoid or (lambda: [])
        self.rect_source = rect_source
        self.window_frame = window_frame or _default_window_frame
        self.window_visible = window_visible or _default_window_visible
        self.pointer = pointer or (lambda: QPointF(QCursor.pos()))
        self.screens = screens or _screens
        self._async = async_refresh
        self._pool: ThreadPoolExecutor | None = None
        self._refreshing = False
        self._ids = itertools.count(1)
        self.pinned: list[Pinned] = []
        self._spare: list[tuple[Highlight, Note]] = []
        self.hl = Highlight(self.accent)                  # the one transient highlight
        self.note_win = Note(self.accent)                 # the one transient note
        self.review_hl = Highlight(self.accent)
        self.review_hl.strong = True
        self.review = ReviewCard(self.accent)
        self.last_highlight: tuple[float, tuple[int, int, int, int] | None] = (0.0, None)
        self._track = QTimer(self)
        self._track.setInterval(TRACK_FAST_MS)
        self._track.timeout.connect(self._tick)
        self._boost_until = 0.0
        self._follow = QTimer(self)
        self._follow.setInterval(FOLLOW_MS)
        self._follow.timeout.connect(self._follow_tick)
        self._follow_since = 0.0
        self._event_pending = False
        self.hook = osc.WinEventHook(self._on_win_event)
        self._rects_ready.connect(self._apply_rects)
        self._apply_style()

    # ------------------------------------------------------------- settings
    def set_mode(self, mode: str) -> None:
        self.mode = mode if mode in MODES else "smart"
        if self.mode == "off":
            self.clear()
            self.hide_transient()
        elif self.mode == "asked":
            self.hide_transient()

    def set_scale(self, scale: float) -> None:
        self.scale = max(0.75, min(2.0, float(scale)))
        self._apply_style()
        for pin in self.pinned:
            self._place_pin(pin)

    def set_suppressed(self, on: bool) -> None:
        """Game mode: nothing on top of a full-screen app."""
        self.suppressed = on
        windows = self._all_windows()
        if on:
            for w in windows:
                if w is not self.review and w is not self.review_hl:   # a send review stays visible
                    w.hide_now()
            self._stop_tracking()            # nothing polls while a game is in front
        elif self.pinned:
            for pin in self.pinned:
                self._show_pin(pin)
            self._start_tracking()

    def set_busy(self, on: bool) -> None:
        """A task is running (thinking, acting, looking): don't query other apps' controls meanwhile;
        Skyfall's own screen reads use the same accessibility thread. Window moves are still followed."""
        if on == self.busy:
            return
        self.busy = on
        if not on and self.pinned and not self.suppressed:
            self._boost()
            self._refresh_rects()

    def set_input_active(self, on: bool) -> None:
        """Safe from any thread: a plain window-style change on the pinned notes."""
        self.input_active = on
        for pin in list(self.pinned):
            pin.note.set_input_active(on)

    def _apply_style(self) -> None:
        self.motion = osc.animations_enabled()
        for w in self._all_windows():
            w.scale, w.motion = self.scale, self.motion

    def _all_windows(self) -> list[_MarkWindow]:
        ws: list[_MarkWindow] = [self.hl, self.note_win, self.review_hl, self.review]
        for pin in self.pinned:
            ws += [pin.highlight, pin.note]
        for h, n in self._spare:
            ws += [h, n]
        return ws

    # ------------------------------------------------------------ transient
    def highlight(self, anchor: Anchor, ttl_s: float = HIGHLIGHT_S) -> bool:
        """Skyfall is acting here. False when nothing was shown (mode, game mode)."""
        if self.mode != "smart" or self.suppressed:
            return False
        screens = self.screens()
        target = anchor_target(anchor, screens)
        if not on_screen(target, screens):
            return False
        self._apply_style()
        self.hl.set_target(target, round_=anchor.rect is None)
        self.hl.appear(ttl_s)
        self.last_highlight = (time.monotonic(), anchor.rect)
        return True

    def note(self, anchor: Anchor, text: str, ttl_s: float = 2.5) -> bool:
        """A few words at the control. Empty text takes the current note down (a prompt was answered)."""
        text = " ".join((text or "").split())
        if not text:
            self.note_win.fade_out()
            return False
        if self.mode != "smart" or self.suppressed:
            return False
        screens = self.screens()
        target = anchor_target(anchor, screens)
        if not on_screen(target, screens):
            return False
        self._apply_style()
        n = self.note_win
        n.text, n.number = text, None
        n.place(target, work_area_for(target, screens), self._avoid_for(None), self.pointer(),
                nearby_logical(anchor, screens))
        n.appear(ttl_s)
        return True

    def hide_transient(self) -> None:
        self.hl.fade_out()
        self.note_win.fade_out()

    def covers(self, x: int, y: int, within_s: float = 0.4) -> bool:
        """Is a highlight around (x, y) up, or did one just appear? (Then the click ring would only repeat
        it. The outline can lead the click by 0.4 s or more at deliberate speed, so "still on screen" counts
        as well as "just appeared".)"""
        t, rect = self.last_highlight
        if rect is None or (time.monotonic() - t > within_s and not self.hl.isVisible()):
            return False
        left, top, right, bottom = rect
        return left - 6 <= x <= right + 6 and top - 6 <= y <= bottom + 6

    # --------------------------------------------------------------- pinned
    def pin(self, anchor: Anchor, text: str, number: int | None = None, mark_id: str = "") -> str:
        """A mark that stays: guide steps, "where is ..." answers. -> its id ("" when not shown)."""
        if self.mode == "off":
            return ""
        mark_id = mark_id or f"m{next(self._ids)}"
        while len(self.pinned) >= MAX_PINNED:
            self.unpin(self.pinned[0].id)
        if self._spare:
            hl, note = self._spare.pop()
        else:
            hl, note = Highlight(self.accent), Note(self.accent, clickable=True)
            hl.strong = True
        note.text, note.number = " ".join((text or "").split()), number
        pin = Pinned(mark_id, anchor, note.text, number, hl, note, rect=anchor.rect,
                     frame=self.window_frame(anchor.hwnd) if anchor.hwnd else None)
        pin.extra["t"] = time.monotonic()
        note.closed.connect(lambda mid=mark_id: self.unpin(mid))
        self.pinned.append(pin)
        self._apply_style()
        note.set_input_active(self.input_active)
        self._show_pin(pin)
        self._reflow()                  # earlier notes must not cover the control this one points at
        self._start_tracking()
        return mark_id

    def unpin(self, mark_id: str) -> None:
        for pin in list(self.pinned):
            if pin.id == mark_id:
                self.pinned.remove(pin)
                try:
                    pin.note.closed.disconnect()
                except (RuntimeError, TypeError):
                    pass
                pin.highlight.fade_out()
                pin.note.fade_out()
                self._spare.append((pin.highlight, pin.note))
                self.removed.emit(mark_id)
        if not self.pinned:
            self._stop_tracking()

    def clear(self) -> None:
        for pin in list(self.pinned):
            self.unpin(pin.id)

    def shown(self) -> list[Pinned]:
        return list(self.pinned)

    def _show_pin(self, pin: Pinned) -> None:
        if self.suppressed or pin.hidden or pin.extra.get("lost"):
            return
        if not self._place_pin(pin):               # its control is off every screen: nothing to point at
            return
        pin.highlight.appear()
        if pin.note.text or pin.number is not None:
            pin.note.appear()

    def _place_pin(self, pin: Pinned) -> bool:
        """Put the pinned mark next to its control. False (and hidden) when the control is off screen."""
        screens = self.screens()
        anchor = Anchor(rect=pin.rect, x=pin.anchor.x, y=pin.anchor.y) if pin.rect is not None else pin.anchor
        target = anchor_target(anchor, screens)
        if not on_screen(target, screens):
            pin.highlight.hide_now()
            pin.note.hide_now()
            return False
        pin.highlight.set_target(target, round_=anchor.rect is None)
        if pin.note.text or pin.number is not None:
            if not pin.note.text:
                pin.note.text = "Here"
            shift = (0, 0)
            if pin.rect is not None and pin.anchor.rect is not None:
                shift = (pin.rect[0] - pin.anchor.rect[0], pin.rect[1] - pin.anchor.rect[1])
            pin.note.place(target, work_area_for(target, screens), self._avoid_for(pin), None,
                           nearby_logical(pin.anchor, screens, shift))
        return True

    def _reflow(self) -> None:
        """Place the pinned notes again, in order, each avoiding every pinned control and earlier note."""
        for pin in self.pinned:
            if not pin.hidden and not self.suppressed:
                self._place_pin(pin)

    def _avoid_for(self, pin: Pinned | None) -> list[QRectF]:
        rects = list(self.avoid())
        placed = True
        for other in self.pinned:
            if other is pin:
                placed = False                  # notes after this one are placed after it
                continue
            rects.append(QRectF(other.highlight.target).adjusted(-HL_PAD, -HL_PAD, HL_PAD, HL_PAD))
            if placed and other.note.isVisible():
                rects.append(other.note.box)
        if pin is not None and self.note_win.isVisible():
            rects.append(self.note_win.box)
        p = self.pointer()
        if p is not None:
            rects.append(QRectF(p.x() - 12, p.y() - 12, 36, 36))       # never under the pointer
        return rects

    # ------------------------------------------------------------- tracking
    def _start_tracking(self) -> None:
        if self.suppressed or not self.pinned:
            return
        self._boost()
        if not self._track.isActive():
            self._track.start()
        pid = next((p.anchor.pid for p in reversed(self.pinned) if p.anchor.pid), 0)
        if pid:
            self.hook.watch(pid)

    def _stop_tracking(self) -> None:
        self._track.stop()
        self._follow.stop()
        self.hook.unwatch()
        if self._pool is not None:                     # nothing pinned: no idle worker thread either
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
            self._refreshing = False

    def _boost(self) -> None:
        """Check often for a few seconds (just pinned, or a window just changed), then settle to 1 Hz."""
        self._boost_until = time.monotonic() + TRACK_BOOST_S
        if self._track.interval() != TRACK_FAST_MS:
            self._track.setInterval(TRACK_FAST_MS)

    def _on_win_event(self, event: int, hwnd: int) -> None:
        """WinEvent (UI thread): a window of the watched app moved, minimised, was cloaked or closed, or
        the foreground changed. Dragging: follow every 33 ms until it ends. Anything else: one update."""
        del hwnd
        if not any(pin.anchor.hwnd for pin in self.pinned) or self.suppressed:
            return
        self._boost()
        if event == osc.EVENT_SYSTEM_MOVESIZESTART:
            self._follow_since = time.monotonic()
            if not self._follow.isActive():
                self._follow.start()
            return
        if event == osc.EVENT_SYSTEM_MOVESIZEEND:
            self._follow.stop()
            self._apply_visibility_and_frames()
            self._refresh_rects()                      # it settled: ask where the control is now
            return
        if not self._event_pending:                    # coalesce bursts into one update
            self._event_pending = True
            QTimer.singleShot(0, self._event_update)

    def _event_update(self) -> None:
        self._event_pending = False
        if self.pinned and not self.suppressed:
            self._apply_visibility_and_frames()

    def _follow_tick(self) -> None:
        """While a window is dragged: shift its marks by the window's own movement (no UI Automation)."""
        self._apply_visibility_and_frames()
        if time.monotonic() - self._follow_since > FOLLOW_MAX_S:
            self._follow.stop()                        # the "move ended" event never came

    def _tick(self) -> None:
        if not self.pinned or self.suppressed:
            self._stop_tracking()
            return
        now = time.monotonic()
        for pin in list(self.pinned):                  # guide marks nobody closed
            if now - float(pin.extra.get("t", now)) > PIN_MAX_AGE_S:
                self.unpin(pin.id)
        if not self.pinned:
            return
        if now > self._boost_until and self._track.interval() != TRACK_SLOW_MS:
            self._track.setInterval(TRACK_SLOW_MS)
        self._apply_visibility_and_frames()
        self._refresh_rects()

    def _apply_visibility_and_frames(self) -> None:
        for pin in list(self.pinned):
            hwnd = pin.anchor.hwnd
            visible = self.window_visible(hwnd) if hwnd else True
            if not visible:
                if not pin.hidden:
                    pin.hidden = True
                    pin.highlight.hide_now()
                    pin.note.hide_now()
                continue
            frame = self.window_frame(hwnd) if hwnd else None
            if frame is not None and pin.frame is not None and pin.rect is not None and frame != pin.frame:
                dx, dy = frame[0] - pin.frame[0], frame[1] - pin.frame[1]
                if (frame[2] - frame[0], frame[3] - frame[1]) == (pin.frame[2] - pin.frame[0],
                                                                    pin.frame[3] - pin.frame[1]):
                    left, top, right, bottom = pin.rect
                    pin.rect = (left + dx, top + dy, right + dx, bottom + dy)
                pin.frame = frame
                if not pin.hidden and not self.suppressed:
                    self._place_pin(pin)
            if pin.hidden:
                pin.hidden = False
                self._show_pin(pin)

    def _refresh_rects(self) -> None:
        if self.rect_source is None or not self.pinned or self._refreshing or self.busy or self.suppressed:
            return
        work = [(pin.id, pin.anchor) for pin in self.pinned if not pin.hidden and pin.anchor.element_id]
        if not work:
            return
        source = self.rect_source

        def run() -> dict[str, Any]:
            out: dict[str, Any] = {}
            for mid, anchor in work:
                try:
                    out[mid] = source(anchor)
                except Exception:  # noqa: BLE001 - the app went away mid-query
                    out[mid] = None
            return out

        if not self._async:
            self._apply_rects(run())
            return
        self._refreshing = True
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="marks-rects")
        fut = self._pool.submit(run)
        fut.add_done_callback(lambda f: self._rects_ready.emit(f.result() if not f.exception() else {}))

    def _apply_rects(self, rects: dict[str, Any]) -> None:
        self._refreshing = False
        for pin in self.pinned:
            if pin.id not in rects:
                continue
            rect = rects[pin.id]
            if isinstance(rect, str) and rect == RECT_UNKNOWN:
                continue                               # the lookup was busy or slow: keep it where it is
            if rect is None:                           # scrolled away or gone: hide until it returns
                now = time.monotonic()
                first = pin.extra.setdefault("none_since", now)
                if now - first >= LOST_GRACE_S and not pin.hidden and not pin.extra.get("lost"):
                    pin.extra["lost"] = True           # (a lookup that misses once or twice is a blip)
                    pin.highlight.hide_now()
                    pin.note.hide_now()
                continue
            pin.extra.pop("none_since", None)
            rect = tuple(int(v) for v in rect)
            lost = pin.extra.pop("lost", False)
            if rect != pin.rect or lost:
                pin.rect = rect                        # type: ignore[assignment]
                if pin.anchor.hwnd:
                    pin.frame = self.window_frame(pin.anchor.hwnd)
                if not self.suppressed and not pin.hidden:
                    if lost or not pin.highlight.isVisible():
                        self._show_pin(pin)             # back in view (or never shown: it started off screen)
                    else:
                        self._place_pin(pin)

    # --------------------------------------------------------------- review
    def show_review(self, anchor: Anchor, title: str, seconds: float) -> None:
        """Shown whatever the marks setting (it is a safety step with its own setting), and even in game
        mode: a send must never count down invisibly."""
        self._apply_style()
        target = anchor_target(anchor, self.screens())
        self.review_hl.set_target(target, round_=anchor.rect is None)
        self.review_hl.appear()
        self.review.start(title, seconds, target, work_area_for(target, self.screens()),
                          self._avoid_for(None), self.pointer())

    def hide_review(self) -> None:
        self.review.stop()
        self.review_hl.fade_out()

    def close(self) -> None:
        self._stop_tracking()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        for w in self._all_windows():
            w.hide_now()


# =============================================================================
# Thread-safe bookkeeping for the controller (what Claude is told is on screen)
# =============================================================================
class ShownMarks:
    """The pinned marks as Claude is told about them; updated from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[Any] = []
        self._ids = itertools.count(1)

    def new_id(self) -> str:
        return f"m{next(self._ids)}"

    def add(self, info: Any) -> None:
        with self._lock:
            self._items.append(info)
            del self._items[:-MAX_PINNED]

    def remove(self, mark_id: str) -> None:
        with self._lock:
            self._items = [i for i in self._items if i.id != mark_id]

    def clear(self) -> None:
        with self._lock:
            self._items = []

    def snapshot(self) -> list[Any]:
        with self._lock:
            return list(self._items)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __contains__(self, mark_id: object) -> bool:
        with self._lock:
            return any(i.id == mark_id for i in self._items)


def logical_rect(widget: QWidget) -> QRectF:
    """A visible window's area, for the avoid list."""
    return QRectF(widget.geometry()) if widget.isVisible() else QRectF()


__all__ = ["MAX_PINNED", "Highlight", "MarksLayer", "Note", "ReviewCard", "ShownMarks", "anchor_target",
           "logical_rect", "native_rect_to_logical", "place_box", "side_order", "work_area_for"]
