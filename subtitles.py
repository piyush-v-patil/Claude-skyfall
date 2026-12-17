"""Top-of-screen subtitles: what you are saying, and what Skyfall is doing or saying back.

A calm panel centred at the top of the active monitor, like subtitles: a small status word
(Listening, Thinking, Working, Done...) and under it the words themselves:

- while you talk: your words as they are heard, settled words white, the newest one grey;
- while Skyfall works: its one-line intent, as Claude writes it;
- when it answers: the reply (up to three lines at a time, longer ones a few sentences at a
  time), on screen for as long as it takes to read or hear, then it fades away.

The bar never takes focus or clicks and is kept out of screen captures, so Claude never sees it.
"""

from __future__ import annotations

import math
import re
import time
from typing import Any

from PySide6.QtCore import QEasingCurve, QPoint, QPointF, QRect, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QLinearGradient,
    QPainter,
    QPen,
    QRadialGradient,
    QTextCharFormat,
    QTextLayout,
    QTextOption,
)
from PySide6.QtWidgets import QWidget

import fx
import os_control as osc

MARGIN = 28                 # room for the soft shadow around the bar
PAD_X, PAD_Y = 22.0, 12.0
RADIUS = 18.0
MAX_LINES = 2                # your words
REPLY_LINES = 3              # a short reply fits whole
STATUS_H = 18.0              # the status row above the words
MAX_W = 760.0               # never a full-width banner: at most this, and at most 56% of the screen
MIN_W = 220.0
TOP_GAP = 14                # below the top of the work area
WIDTH_STEP = 40.0           # the bar's width moves in steps, so streamed words don't resize it each time
GROW_BY = 1.3               # and when it must grow while shown, it grows with room to spare
BODY = QColor(7, 7, 10, 238)
TEXT = QColor(242, 242, 245)
TEXT_DIM = QColor(142, 142, 154)
TEXT_TENTATIVE = QColor(150, 150, 162)
READ_CPS = 15.5             # Kokoro at speed ~1.05 reads roughly this many characters a second
MIN_CHUNK_S = 1.6
LINGER_S = 1.4              # after the last chunk
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def font(size: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont()
    f.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Inter", "Arial"])
    f.setPointSizeF(size)
    f.setWeight(weight)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


def text_layout(text: str, f: QFont, width: float,
                formats: list[QTextLayout.FormatRange] | None = None) -> tuple[QTextLayout, list[float]]:
    """Word-wrapped layout; formats must be set before the layout is built. -> (layout, line tops)."""
    layout = QTextLayout(text, f)
    if formats:
        layout.setFormats(formats)
    opt = QTextOption()
    opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(opt)
    layout.beginLayout()
    tops: list[float] = []
    y = 0.0
    while True:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(max(10.0, width))
        line.setPosition(QPointF(0, y))
        tops.append(y)
        y += line.height()
    layout.endLayout()
    return layout, tops


def paint_glass(p: QPainter, r: QRectF, radius: float, opacity: float = 1.0) -> None:
    """The OLED surface used across Skyfall: soft shadow, near-black body, faint sheen, light-catching rim."""
    img, m = fx.soft_rrect(int(round(r.width())), int(round(r.height())), round(radius, 1), 16,
                           (0, 0, 0), 0.55 * opacity)
    p.drawImage(QPointF(r.left() - m, r.top() - m + 6), img)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(BODY)
    p.drawRoundedRect(r, radius, radius)
    sheen = QLinearGradient(r.topLeft(), QPointF(r.left(), r.top() + min(r.height(), 28)))
    sheen.setColorAt(0.0, QColor(255, 255, 255, 14))
    sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
    p.setBrush(QBrush(sheen))
    p.drawRoundedRect(r, radius, radius)
    rim = QLinearGradient(r.topLeft(), r.bottomLeft())
    rim.setColorAt(0.0, QColor(255, 255, 255, 56))
    rim.setColorAt(0.5, QColor(255, 255, 255, 18))
    rim.setColorAt(1.0, QColor(255, 255, 255, 10))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QBrush(rim), 1.0))
    p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), radius - 0.5, radius - 0.5)


def paint_dot(p: QPainter, c: QPointF, color: QColor, r: float = 3.6) -> None:
    glow = QRadialGradient(c, r * 2.6)
    g = QColor(color)
    g.setAlpha(80)
    glow.setColorAt(0.0, g)
    glow.setColorAt(1.0, QColor(0, 0, 0, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(glow))
    p.drawEllipse(c, r * 2.6, r * 2.6)
    p.setBrush(color)
    p.drawEllipse(c, r, r)


def screen_for_cursor() -> Any:
    return QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()


def make_overlay_window(w: QWidget) -> None:
    """Frameless, always on top, click-through, never activated."""
    w.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                     | Qt.WindowType.Tool | Qt.WindowType.NoDropShadowWindowHint
                     | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus)
    w.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    w.setFocusPolicy(Qt.FocusPolicy.NoFocus)


def protect(hwnd: int) -> None:
    """Never in Claude's screenshots, never takes focus or a click (Skyfall clicks right next to it)."""
    if osc.IS_WINDOWS and hwnd:
        osc.set_no_activate(hwnd, True)
        osc.set_exclude_from_capture(hwnd, True)
        osc.set_click_through(hwnd, True)


def reply_chunks(text: str, fits: Any) -> list[str]:
    """Split a reply into subtitle-sized pieces: whole sentences, merged while they fit two lines."""
    text = " ".join(text.split())
    if not text:
        return []
    pieces: list[str] = []
    for sentence in _SENTENCE.split(text):
        if fits(sentence):
            pieces.append(sentence)
            continue
        words, cur = sentence.split(), ""          # a very long sentence: cut it at word boundaries
        for word in words:
            trial = f"{cur} {word}".strip()
            if cur and not fits(trial):
                pieces.append(cur)
                cur = word
            else:
                cur = trial
        if cur:
            pieces.append(cur)
    merged: list[str] = []
    for piece in pieces:
        if merged and fits(f"{merged[-1]} {piece}"):
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return merged


class SubtitleBar(QWidget):
    """The top line. ``show_user`` while you speak, ``show_intent`` while working, ``show_reply`` for answers."""

    def __init__(self, accent: str = "#FF8A4C") -> None:
        super().__init__(None)
        make_overlay_window(self)
        self.accent = QColor(accent)
        self.kind = ""                 # "you" | "intent" | "reply" | ""
        self.status = ""               # Listening / Thinking / Working / Done / Question / Problem / Stopped
        self.text = ""
        self._stable = 0               # characters of ``text`` that are settled (your words)
        self.top_offset = 0            # extra room when the capsule itself sits at the top
        self.scale = 1.0               # TEXT_SCALE ("make the text bigger")
        self.screen_rect: QRect | None = None     # set to pin a work area (tests, previews)
        self._area: QRect | None = None           # the screen chosen when the bar appeared (kept until it hides)
        self._box: tuple[float, float] | None = None    # the bar's size while visible: it only ever grows
        self._box_kind = ""
        self._chunks: list[str] = []
        self._hold = False
        self._intent_raw = ""
        self._hwnd = 0
        self._reveal = 0.0             # 0 hidden .. 1 fully shown (fade + small slide)
        self._anim = QVariantAnimation(self)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_reveal)
        self._anim.finished.connect(self._after_anim)
        self._chunk_timer = QTimer(self)
        self._chunk_timer.setSingleShot(True)
        self._chunk_timer.timeout.connect(self._next_chunk)
        self._fade_timer = QTimer(self)
        self._fade_timer.setSingleShot(True)
        self._fade_timer.timeout.connect(self.fade_out)
        self.paint_ms = 0.0

    # ------------------------------------------------------------------ API
    def set_top_offset(self, px: int) -> None:
        """Room above the bar when the capsule sits at the top of the screen (it changes height)."""
        if px != self.top_offset:
            self.top_offset = px
            if self.isVisible():
                self._place()

    def set_status(self, status: str) -> None:
        """The small word above the text."""
        if status != self.status:
            self.status = status
            if self.isVisible():
                self._place()
                self.update()

    def show_user(self, text: str) -> None:
        """Live caption: words that survived a re-read are settled, the newest is still being heard."""
        new = text.split()
        old = self.text.split() if self.kind == "you" else []
        same = 0
        while same < min(len(old), len(new)) and old[same] == new[same]:
            same += 1
        settled = min(same, max(0, len(new) - 1))
        self._set("you", " ".join(new), len(" ".join(new[:settled])))

    def show_intent(self, text: str) -> None:
        """Skyfall's one-line intent while it works (the newest words win)."""
        self._intent_raw = text[-240:]
        line = " ".join(self._intent_raw.split())
        self._set("intent", line, len(line))

    def append_intent(self, delta: str) -> None:
        """Claude's streamed words, as they arrive (spaces arrive inside the pieces)."""
        base = self._intent_raw if self.kind == "intent" else ""
        self.show_intent(base + delta)

    def show_reply(self, text: str, *, hold: bool = False) -> None:
        """Skyfall's answer, paced like subtitles while the voice reads it. ``hold``: stay until cleared."""
        self._chunks = reply_chunks(text, self._fits)
        if not self._chunks:
            self.fade_out()
            return
        self._hold = hold
        self._next_chunk()

    def show_waiting(self, seconds: float, text: str = "Listening for a reply") -> None:
        """Hands-free: for ``seconds`` you can reply without the wake word. Say so, without hiding a reply
        that is still on screen (it only changes the small word above it)."""
        if self.isVisible() and self.kind == "reply":
            self.set_status(text)
            if not self._chunks:
                self.fade_out(int(seconds * 1000))
            return
        self.status = "Listening"
        self._set("waiting", text + "\u2026", 0)
        self.fade_out(int(seconds * 1000))

    def fade_out(self, delay_ms: int = 0) -> None:
        self._chunk_timer.stop()
        if delay_ms:
            self._fade_timer.start(delay_ms)
            return
        self._fade_timer.stop()
        if self.isVisible():
            self._animate(0.0, 260)

    def clear(self) -> None:
        self._chunks = []
        self.kind, self.text = "", ""
        self.fade_out()

    # -------------------------------------------------------------- internals
    def _next_chunk(self) -> None:
        if not self._chunks:
            if not self._hold:
                self.fade_out(int(LINGER_S * 1000))
            return
        chunk = self._chunks.pop(0)
        self._set("reply", chunk, len(chunk))
        self._chunk_timer.start(int(max(MIN_CHUNK_S, len(chunk) / READ_CPS) * 1000))

    def _set(self, kind: str, text: str, stable: int) -> None:
        self._fade_timer.stop()
        if kind != "reply":
            self._chunk_timer.stop()
            self._chunks = []
        if not text:
            return
        if kind != self.kind:
            self._box = None                       # a new kind of text starts from its own size
        self.kind, self.text, self._stable = kind, text, stable
        if not self.isVisible():
            self._area = None                      # pick the screen afresh, then keep it while shown
            self._box = None
            self._place()
            self._reveal = 0.0
            self.show()
        else:
            self._grow_box()
        if self._reveal < 1.0 and (self._anim.state() != QVariantAnimation.State.Running
                                   or self._anim.endValue() != 1.0):
            self._animate(1.0, 220)
        self.update()

    def _font(self) -> QFont:
        return font((12.5 if self.kind == "reply" else 12.0) * self.scale,
                    QFont.Weight.Medium if self.kind != "you" else QFont.Weight.Normal)

    def _work_area(self) -> QRect:
        if self.screen_rect is not None:
            return self.screen_rect
        if self._area is None:
            # Chosen once per appearance: Skyfall moves the pointer across monitors while it works,
            # and the bar must not hop after it.
            scr = screen_for_cursor()
            self._area = scr.availableGeometry() if scr is not None else QRect(0, 0, 1920, 1080)
        return self._area

    def _max_text_w(self) -> float:
        return max(MIN_W, min(MAX_W, self._work_area().width() * 0.56)) - 2 * PAD_X - 18

    def _fits(self, text: str) -> bool:
        kind, self.kind = self.kind, "reply"
        try:
            _layout, tops = text_layout(text, self._font(), self._max_text_w())
        finally:
            self.kind = kind
        return len(tops) <= REPLY_LINES

    def _lines(self) -> tuple[QTextLayout, list[float], float]:
        f = self._font()
        width = self._max_text_w()
        formats: list[QTextLayout.FormatRange] = []
        if self.kind == "you" and self._stable < len(self.text):
            fr = QTextLayout.FormatRange()
            fr.start, fr.length = self._stable, len(self.text) - self._stable
            fmt = QTextCharFormat()
            fmt.setForeground(TEXT_TENTATIVE)
            fr.format = fmt
            formats.append(fr)
        text = self.text
        if self.kind == "intent":                  # one line: the newest words, older ones elided
            text = QFontMetricsF(f).elidedText(text, Qt.TextElideMode.ElideLeft, width)
        layout, tops = text_layout(text, f, width, formats)
        return layout, tops, QFontMetricsF(f).height()

    def content_size(self) -> tuple[float, float]:
        layout, tops, line_h = self._lines()
        n = min(self._max_lines(), max(1, len(tops)))
        widest = max((layout.lineAt(i).naturalTextWidth() for i in range(layout.lineCount())), default=0.0)
        w = max(MIN_W, min(widest, self._max_text_w()) + 2 * PAD_X + 18)
        return w, n * line_h + 2 * PAD_Y + (STATUS_H if self.status else 0.0)

    def _max_lines(self) -> int:
        return {"reply": REPLY_LINES, "intent": 1}.get(self.kind, MAX_LINES)

    def box_size(self) -> tuple[float, float]:
        """The size the bar is drawn at: the text's size, widths rounded up to WIDTH_STEP, and while
        visible it never shrinks (so it doesn't sway, and only a few shadow sizes are ever cached)."""
        self._grow_box()
        assert self._box is not None
        return self._box

    def _grow_box(self) -> None:
        w, h = self.content_size()
        cap = self._max_text_w() + 2 * PAD_X + 18
        w = min(cap, math.ceil(w / WIDTH_STEP) * WIDTH_STEP)
        if self._box is not None and self._box_kind == self.kind:
            if w > self._box[0]:
                # Grow with headroom, so a line being written word by word settles in a few steps.
                w = min(cap, math.ceil(max(w, self._box[0] * GROW_BY) / WIDTH_STEP) * WIDTH_STEP)
            w, h = max(w, self._box[0]), max(h, self._box[1])
        if (w, h) != self._box:
            self._box, self._box_kind = (float(round(w)), float(round(h))), self.kind
            self.update()

    def _full_size(self) -> tuple[int, int]:
        """The window itself: the largest the bar can get, so it is never resized while shown."""
        f = font(12.5 * self.scale, QFont.Weight.Medium)
        h = max(REPLY_LINES, MAX_LINES) * QFontMetricsF(f).height() + 2 * PAD_Y + STATUS_H
        w = self._max_text_w() + 2 * PAD_X + 18
        return int(math.ceil(w + 2 * MARGIN)), int(math.ceil(h + 2 * MARGIN))

    def _place(self) -> None:
        self.resize(*self._full_size())
        geo = self._work_area()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + TOP_GAP + self.top_offset - MARGIN + 8
        self.move(QPoint(x, y))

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
            self.hide()
            self.kind, self.text = "", ""
            self._box, self._area = None, None

    def showEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().showEvent(event)
        hwnd = int(self.winId())
        if hwnd != self._hwnd:
            self._hwnd = hwnd
            protect(hwnd)

    def paintEvent(self, _event) -> None:  # noqa: ANN001, N802 - Qt override
        t0 = time.perf_counter()
        if not self.text:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.setOpacity(max(0.0, min(1.0, self._reveal)))
        p.translate(0, -8 * (1 - self._reveal))              # slides down into place
        w, h = self.box_size()
        r = QRectF((self.width() - w) / 2, MARGIN, w, h)
        paint_glass(p, r, min(RADIUS, h / 2))
        layout, tops, line_h = self._lines()
        dot = self.accent if self.kind != "you" else QColor(205, 205, 214)
        text_left = r.left() + PAD_X + 18
        top = r.top() + PAD_Y
        if self.status:                                    # status row: dot + small word
            paint_dot(p, QPointF(r.left() + PAD_X + 2, top + STATUS_H / 2 - 2), dot, 3.4)
            p.setFont(font(8.0 * self.scale, QFont.Weight.DemiBold))
            p.setPen(TEXT_DIM)
            p.drawText(QRectF(text_left, top - 4, r.width() - 2 * PAD_X, STATUS_H),
                       Qt.AlignmentFlag.AlignVCenter, self.status.upper())
            top += STATUS_H
        else:
            paint_dot(p, QPointF(r.left() + PAD_X + 2, top + line_h / 2), dot, 3.4)
        p.setPen(TEXT if self.kind != "intent" else QColor(222, 222, 228))
        n = len(tops)
        first = max(0, n - self._max_lines())              # the newest lines win (live words, intent)
        body_h = min(n, self._max_lines()) * line_h
        p.save()
        p.setClipRect(QRectF(text_left - 2, top, r.right() - text_left, body_h + 3))
        layout.draw(p, QPointF(text_left, top - (tops[first] if tops else 0.0)))
        p.restore()
        if first > 0 and self.kind == "you":               # older words scroll away under a soft fade
            fade = QLinearGradient(QPointF(0, top), QPointF(0, top + line_h * 0.5))
            fade.setColorAt(0.0, QColor(BODY.red(), BODY.green(), BODY.blue(), 200))
            fade.setColorAt(1.0, QColor(BODY.red(), BODY.green(), BODY.blue(), 0))
            p.fillRect(QRectF(text_left - 2, top, r.right() - text_left - PAD_X + 4, line_h * 0.5),
                       QBrush(fade))
        p.end()
        self.paint_ms = (time.perf_counter() - t0) * 1000
