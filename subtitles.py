"""Top-of-screen subtitles: what you are saying, and what Skyfall is doing or saying back.

A calm panel centred at the top of the active monitor, like subtitles: a small status word
(Listening, Thinking, Working, Done...) and under it the words themselves:

- while you talk: your words as they are heard, settled words white, the newest one grey;
- while Skyfall works: its one-line intent, as Claude writes it;
- when it answers: the reply (up to three lines at a time, longer ones a few sentences at a
  time), on screen for as long as it takes to read or hear, then it fades away.

The bar never takes focus or clicks and is kept out of screen captures, so Claude never sees it.

How it stays steady: every moment something should happen (the next reply piece, a fade, the
fail-safe) is a *deadline*, and one single timer serves the nearest deadline and the fade
animation. There is nothing else to race: a new message cancels the old one's deadlines, the
fade is a plain function of time, and when nothing is showing no timer runs at all. Time comes
from ``_now()``, so tests can drive it with a fake clock.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer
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
from speech_output import speakable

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
FADE_IN_MS = 220
FADE_OUT_MS = 260
FRAME_S = 0.016             # the animation's frame step while the bar fades in or out
MAX_REPLY_PIECES = 8        # a very long reply: the first pieces are read, the full text stays in the tray
MAX_READ_S = 28.0           # click-through bar: a reply pages at most about this long (the voice reads ~420 chars)
TRUNCATED_NOTE = "The full reply is in the tray: Show last result."
# The longest each kind of text may stay without being refreshed: nothing can ever be stuck on screen.
LIFE_S = {"you": 30.0, "intent": 180.0, "reply": 120.0, "waiting": 125.0}
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _now() -> float:
    """Seconds; replaced by a fake clock in tests."""
    return time.monotonic()


def _motion() -> bool:
    """False when Windows' "Show animations" is off: appear and disappear without moving."""
    try:
        return bool(osc.animations_enabled())
    except Exception:  # noqa: BLE001 - never break the bar over a settings lookup
        return True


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


def display_text(text: str) -> str:
    """What the bar shows for a reply: the same cleaning the voice gets (no markdown marks, links turned into
    "a link", lines made into sentences), but the whole text, never cut short."""
    cleaned = speakable(text, limit=len(text) + 1)
    if "\n" not in text.strip() and cleaned.endswith(".") and not text.rstrip().endswith("."):
        cleaned = cleaned[:-1]            # one line the writer left unpunctuated ("Text size 125%"): keep it so
    return cleaned


def piece_seconds(piece: str) -> float:
    """How long the bar keeps a piece up (also what the pacing timer uses)."""
    return max(MIN_CHUNK_S, len(piece) / READ_CPS)


def within_reading_budget(pieces: list[str], fits: Any) -> list[str]:
    """A long reply can't be dismissed (the bar ignores the mouse), so it never pages for minutes: keep the
    first pieces that fit the budget, end the last with an ellipsis and say where the full text is."""
    kept: list[str] = []
    total = 0.0
    for piece in pieces:
        total += piece_seconds(piece)
        if len(kept) >= MAX_REPLY_PIECES - 1 or (kept and total > MAX_READ_S):
            break
        kept.append(piece)
    if len(kept) == len(pieces):
        return pieces
    kept[-1] = kept[-1].rstrip(" .,;:") + "\u2026"
    note = TRUNCATED_NOTE if fits(TRUNCATED_NOTE) else "Full reply: tray, Show last result."
    return [*kept, note]


def reply_chunks(text: str, fits: Any) -> list[str]:
    """Split a reply into subtitle-sized pieces: whole sentences, merged while they fit two lines."""
    text = " ".join(display_text(text).split())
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
    return within_reading_budget(merged, fits)


def one_line(text: str, f: QFont, width: float) -> bool:
    """Does ``text`` fit one line of ``width`` when laid out exactly as the bar draws it?"""
    _layout, tops = text_layout(text, f, width)
    return len(tops) <= 1


def elide_left_words(text: str, f: QFont, width: float) -> str:
    """The newest words that fit one line, behind an ellipsis: cut between words, never through one.

    Measured with the same layout the bar draws, so the line can never wrap and lose its beginning.
    """
    text = " ".join(text.split())
    if one_line(text, f, width - 1):
        return text
    words = text.split(" ")
    lo, hi = 1, len(words)                      # drop the first ``lo``..``hi`` words; find the fewest that fit
    while lo < hi:
        mid = (lo + hi) // 2
        if one_line("\u2026 " + " ".join(words[mid:]), f, width - 1):
            hi = mid
        else:
            lo = mid + 1
    kept = " ".join(words[lo:]) if lo < len(words) else ""
    if kept and one_line("\u2026 " + kept, f, width - 1):
        return "\u2026 " + kept
    # one single word wider than the line: keep its end
    tail = QFontMetricsF(f).elidedText(words[-1], Qt.TextElideMode.ElideLeft, width - 4)
    while len(tail) > 1 and not one_line(tail, f, width - 1):
        tail = "\u2026" + tail[2:]
    return tail


class SubtitleBar(QWidget):
    """The top line. ``show_user`` while you speak, ``show_intent`` while working, ``show_reply`` for answers."""

    def __init__(self, accent: str = "#FF8A4C") -> None:
        super().__init__(None)
        make_overlay_window(self)
        self.accent = QColor(accent)
        self.kind = ""                 # "you" | "intent" | "reply" | "waiting" | ""
        self.status = ""               # Listening / Thinking / Working / Done / Question / Problem / Stopped
        self.text = ""
        self._stable = 0               # characters of ``text`` that are settled (your words)
        self._top_offset: int | Callable[[], int] = 0   # room for the capsule when it sits at the top
        self._scale = 1.0              # TEXT_SCALE ("make the text bigger")
        self.screen_rect: QRect | None = None     # set to pin a work area (tests, previews)
        self._area: QRect | None = None           # the screen chosen when the bar appeared (kept until it hides)
        self._box: tuple[float, float] | None = None    # the bar's size while visible: it only ever grows
        self._box_kind = ""
        self._chunks: list[str] = []
        self._hold = False
        self._intent_raw = ""
        self._hwnd = 0
        self._live = False             # showing, or fading out (the window is up)
        self._suppressed = False
        self._self_hide = False
        # the fade: a plain function of time between two reveal values (0 hidden .. 1 fully shown)
        self._reveal = 0.0
        self._target = 0.0
        self._rv_from = 0.0
        self._rv_t0 = 0.0
        self._rv_s = 0.0
        # deadlines (seconds on ``_now()``; None = nothing scheduled)
        self._chunk_at: float | None = None    # show the next piece of a long reply
        self._fade_at: float | None = None     # start fading
        self._life_at: float | None = None     # fail-safe: nothing stays on screen forever
        self._wait_until = 0.0                 # the "Listening for a reply" cue outlives a reply's own fade
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._service)
        self._lines_key: tuple | None = None
        self._lines_val: tuple[QTextLayout, list[float], float] | None = None
        self.paint_ms = 0.0
        self.expired = 0               # how many times the fail-safe had to take something down
        self._watch_screens()

    # ------------------------------------------------------------ properties
    @property
    def top_offset(self) -> int | Callable[[], int]:
        return self._top_offset

    @top_offset.setter
    def top_offset(self, value: int | Callable[[], int]) -> None:
        """Room below the top of the screen for the capsule: a number, or a callable the controller keeps
        current (the capsule changes height while it works)."""
        if value == self._top_offset:
            return                  # the capsule reports every animation frame: only real changes move us
        self._top_offset = value
        self.reposition()

    @property
    def scale(self) -> float:
        return self._scale

    @scale.setter
    def scale(self, value: float) -> None:
        value = float(value)
        if value == self._scale:
            return
        self._scale = value
        self._box = None
        self._lines_key = None
        if self._live:
            self._place()
            self._grow_box()
            self.update()

    def set_top_offset(self, value: int | Callable[[], int]) -> None:
        """Room above the bar when the capsule sits at the top of the screen (it changes height).
        Repeated identical values (the capsule reports every animation frame) do nothing."""
        if value == self.top_offset:
            return
        self.top_offset = value
        if self._live:
            self._place()

    def reposition(self) -> None:
        """The capsule moved or changed size: put the bar back where it belongs (cheap; no-op if hidden)."""
        if self._live:
            self._place()

    # ------------------------------------------------------------------ API
    def set_status(self, status: str) -> None:
        """The small word above the text."""
        if status == self.status:
            return
        self.status = status
        if not self._live:
            return
        if self.kind == "waiting" and status != "Listening":
            self.fade_out()                    # the reply cue no longer applies: Skyfall is busy again
            return
        self._grow_box()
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
        if self._suppressed:
            return
        picked = False
        if not self._live and self._area is None:
            self._area = self._pick_area()         # the pieces are sized for the screen it will appear on
            picked = True
        try:
            chunks = reply_chunks(text, self._fits)
            if not chunks:
                self.fade_out()
                return
            self._cancel_chunks()
            self._chunks = chunks
            self._hold = hold
            self._next_chunk()
        finally:
            if picked and not self._live:
                self._area = None

    def show_waiting(self, seconds: float, text: str = "Listening for a reply") -> None:
        """Hands-free: for ``seconds`` you can reply without the wake word. Say so, without hiding a reply
        that is still on screen (it only changes the small word above it)."""
        if self._suppressed:
            return
        seconds = max(0.0, float(seconds))
        self._wait_until = _now() + seconds
        if self._live and self.kind == "reply":
            self.set_status(text)
            if not self._chunks and not self._hold:
                self._schedule_fade(seconds)
            return
        self.status = "Listening"
        self._set("waiting", text + "\u2026", 0)
        self._schedule_fade(seconds)

    def fade_out(self, delay_ms: int = 0) -> None:
        """Fade away now, or after ``delay_ms``. Anything still queued behind the current text is dropped."""
        self._cancel_chunks()
        if delay_ms > 0:
            self._schedule_fade(delay_ms / 1000.0)
            return
        self._fade_at = None
        self._life_at = None
        if self._live and self._target != 0.0:
            self._animate(0.0, FADE_OUT_MS)
        self._arm()

    def clear(self) -> None:
        """Take it down (it fades; a new message during the fade takes it straight back up)."""
        self._hold = False
        self.fade_out()

    def set_suppressed(self, on: bool) -> None:
        """Game mode: nothing is shown while on (and what is up goes at once)."""
        self._suppressed = bool(on)
        if on:
            self._finish_hide()

    # -------------------------------------------------------------- internals
    def _schedule_fade(self, seconds: float) -> None:
        if not self._live:
            return                                 # nothing to fade: and no stale deadline for the next text
        self._fade_at = _now() + max(0.0, seconds, self._wait_until - _now() if self.kind != "waiting" else 0.0)
        self._arm()

    def _cancel_chunks(self) -> None:
        self._chunks = []
        self._chunk_at = None
        self._hold = False

    def _next_chunk(self) -> None:
        if not self._chunks:
            self._chunk_at = None
            if not self._hold and self.kind == "reply":
                self._schedule_fade(LINGER_S)
            return
        chunk = self._chunks.pop(0)
        hold = self._hold
        self._set("reply", chunk, len(chunk))
        self._hold = hold
        if self.kind == "reply" and self._live:
            self._chunk_at = _now() + piece_seconds(chunk)
            self._arm()

    def _set(self, kind: str, text: str, stable: int) -> None:
        if self._suppressed:
            return
        if not text:
            if self._live and self.kind == kind:
                self.fade_out()                    # that kind of text is over
            return
        self._fade_at = None
        if kind != "reply":
            self._cancel_chunks()
        if kind != self.kind:
            self._box = None                       # a new kind of text starts from its own size
        self.kind, self.text, self._stable = kind, text, stable
        self._life_at = _now() + LIFE_S.get(kind, 60.0)
        if not self._live:
            self._appear()
        else:
            self._grow_box()
            if self._target != 1.0:
                self._animate(1.0, FADE_IN_MS)     # it was on its way out: bring it back
        self._arm()
        self.update()

    def _appear(self) -> None:
        if self._area is None:
            self._area = self._pick_area()         # chosen once per appearance, kept until it hides
        self._box = None
        self._grow_box()
        self._place()
        self._live = True
        self._reveal = self._target = 0.0
        self.show()
        self._animate(1.0, FADE_IN_MS)

    def _finish_hide(self, call_hide: bool = True) -> None:
        """Back to the idle state: hidden, empty, no timer, nothing scheduled."""
        self._timer.stop()
        self._chunk_at = self._fade_at = self._life_at = None
        self._chunks, self._hold, self._wait_until = [], False, 0.0
        self._live = False
        self.kind, self.text, self._stable, self.status = "", "", 0, ""
        self._box, self._box_kind, self._area = None, "", None
        self._reveal = self._target = 0.0
        self._lines_key = None
        if call_hide and self.isVisible():
            self._self_hide = True
            try:
                self.hide()
            finally:
                self._self_hide = False

    def _after_anim(self) -> None:
        """The fade has run its course: hide once it is fully transparent."""
        if self._reveal <= 0.01 and self._target == 0.0:
            self._finish_hide()

    def _animate(self, to: float, ms: float) -> None:
        if not _motion():
            ms = 0
        self._rv_from, self._target = self._reveal, to
        self._rv_t0, self._rv_s = _now(), ms / 1000.0
        if ms <= 0 or self._reveal == to:
            self._reveal = to
            self.update()
            self._after_anim()
        else:
            self.update()

    def _animating(self) -> bool:
        return self._live and self._reveal != self._target

    def _arm(self) -> None:
        """Point the one timer at whatever is due next (nothing due: no timer at all)."""
        if not self._live:
            self._timer.stop()
            return
        now = _now()
        due = [t for t in (self._chunk_at, self._fade_at, self._life_at) if t is not None]
        wait = min(due) - now if due else None
        if self._animating():
            wait = FRAME_S if wait is None else min(wait, FRAME_S)
        if wait is None:
            self._timer.stop()
        else:
            self._timer.start(max(1, int(math.ceil(max(0.0, wait) * 1000))))

    def _service(self) -> None:
        """The timer fired (or a test advanced the clock): do everything that is due, then re-arm."""
        now = _now()
        if self._animating():
            t = 1.0 if self._rv_s <= 0 else max(0.0, (now - self._rv_t0) / self._rv_s)
            if t >= 1.0:
                self._reveal = self._target
            else:
                eased = 1.0 - (1.0 - t) ** 3                       # out-cubic
                self._reveal = self._rv_from + (self._target - self._rv_from) * eased
            self.update()
            self._after_anim()
        if not self._live:
            return
        if self._chunk_at is not None and now >= self._chunk_at:
            self._chunk_at = None
            self._next_chunk()
        if self._fade_at is not None and now >= self._fade_at:
            self._fade_at = None
            self.fade_out()
        if self._life_at is not None and now >= self._life_at:
            self._life_at = None
            self.expired += 1                                       # nothing refreshed it: take it down
            self._hold = False
            self.fade_out()
        self._arm()

    # ---------------------------------------------------------------- screens
    def _watch_screens(self) -> None:
        app = QGuiApplication.instance()
        if app is None:
            return
        try:
            app.screenAdded.connect(self._watch_screen)
            app.screenRemoved.connect(self._screens_changed)
            app.primaryScreenChanged.connect(self._screens_changed)
            for scr in QGuiApplication.screens():
                self._watch_screen(scr)
        except (AttributeError, RuntimeError):
            pass

    def _watch_screen(self, scr: Any) -> None:
        try:
            scr.availableGeometryChanged.connect(self._screens_changed)
            scr.geometryChanged.connect(self._screens_changed)
        except (AttributeError, RuntimeError):
            pass
        self._screens_changed()

    def _screens_changed(self, *_args: Any) -> None:
        """A monitor came, went or changed: keep the bar on a screen that exists."""
        if not self._live or self.screen_rect is not None or self._area is None:
            return
        old = self._area
        best, best_area = None, -1
        for scr in QGuiApplication.screens():
            geo = scr.availableGeometry()
            inter = geo.intersected(old)
            area = max(0, inter.width()) * max(0, inter.height())
            if area > best_area:
                best, best_area = geo, area
        if best is None:
            best = self._pick_area()
        if best != old:
            self._area = best
            self._box = None
            self._grow_box()
        self._place()
        self.update()

    def _pick_area(self) -> QRect:
        scr = screen_for_cursor()
        return scr.availableGeometry() if scr is not None else QRect(0, 0, 1920, 1080)

    # ----------------------------------------------------------------- layout
    def _font_for(self, kind: str) -> QFont:
        return font((12.5 if kind == "reply" else 12.0) * self._scale,
                    QFont.Weight.Medium if kind != "you" else QFont.Weight.Normal)

    def _font(self) -> QFont:
        return self._font_for(self.kind)

    def _work_area(self) -> QRect:
        if self.screen_rect is not None:
            return self.screen_rect
        # The screen is chosen once per appearance (``_appear``) and kept until the bar hides: Skyfall moves
        # the pointer across monitors while it works, and the bar must not hop after it. A lookup while
        # hidden never sticks, so no stale screen is left for the next appearance.
        return self._area if self._area is not None else self._pick_area()

    def _max_text_w(self) -> float:
        return max(MIN_W, min(MAX_W, self._work_area().width() * 0.56)) - 2 * PAD_X - 18

    def _fits(self, text: str) -> bool:
        _layout, tops = text_layout(text, self._font_for("reply"), self._max_text_w())
        return len(tops) <= REPLY_LINES

    def _lines(self) -> tuple[QTextLayout, list[float], float]:
        key = (self.kind, self.text, self._stable, self._scale, self._max_text_w())
        if key == self._lines_key and self._lines_val is not None:
            return self._lines_val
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
            text = elide_left_words(text, f, width)
        layout, tops = text_layout(text, f, width, formats)
        self._lines_key, self._lines_val = key, (layout, tops, QFontMetricsF(f).height())
        return self._lines_val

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
        if not self.text:
            return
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

    def _full_size(self) -> tuple[int, int]:
        """The window itself: the largest the bar can get, so it is never resized while shown."""
        f = font(12.5 * self._scale, QFont.Weight.Medium)
        h = max(REPLY_LINES, MAX_LINES) * QFontMetricsF(f).height() + 2 * PAD_Y + STATUS_H
        w = self._max_text_w() + 2 * PAD_X + 18
        return int(math.ceil(w + 2 * MARGIN)), int(math.ceil(h + 2 * MARGIN))

    def _offset(self) -> int:
        try:
            v = self._top_offset() if callable(self._top_offset) else self._top_offset
            return max(0, int(v))
        except Exception:  # noqa: BLE001 - a broken callback must not take the bar down
            return 0

    def _place(self) -> None:
        w, h = self._full_size()
        if (self.width(), self.height()) != (w, h):
            self.resize(w, h)
        geo = self._work_area()
        x = geo.x() + (geo.width() - w) // 2
        y = geo.y() + TOP_GAP + self._offset() - MARGIN + 8
        # The visible bar (the window minus its shadow margin) always stays inside the work area.
        x = max(geo.left() - MARGIN, min(x, geo.right() + 1 - w + MARGIN))
        y = max(geo.top() - MARGIN, min(y, geo.bottom() + 1 - h + MARGIN))
        if (self.x(), self.y()) != (x, y):
            self.move(QPoint(x, y))

    # ------------------------------------------------------------------ Qt
    def showEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().showEvent(event)
        hwnd = int(self.winId())
        if hwnd != self._hwnd:
            self._hwnd = hwnd
            protect(hwnd)

    def hideEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().hideEvent(event)
        if self._live and not self._self_hide:
            self._finish_hide(call_hide=False)     # hidden from outside: don't keep running behind it

    def paintEvent(self, _event) -> None:  # noqa: ANN001, N802 - Qt override
        t0 = time.perf_counter()
        if not self.text:
            return
        if self._box is None:
            self._grow_box()
        if self._box is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        reveal = max(0.0, min(1.0, self._reveal))
        p.setOpacity(reveal)
        if _motion():
            p.translate(0, -8 * (1 - reveal))              # slides down into place
        w, h = self._box
        r = QRectF((self.width() - w) / 2, MARGIN, w, h)
        paint_glass(p, r, min(RADIUS, h / 2))
        layout, tops, line_h = self._lines()
        dot = self.accent if self.kind != "you" else QColor(205, 205, 214)
        text_left = r.left() + PAD_X + 18
        top = r.top() + PAD_Y
        if self.status:                                    # status row: dot + small word
            paint_dot(p, QPointF(r.left() + PAD_X + 2, top + STATUS_H / 2 - 2), dot, 3.4)
            p.setFont(font(8.0 * self._scale, QFont.Weight.DemiBold))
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
