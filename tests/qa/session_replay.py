"""Whole-session replay for the overlay: a fake clock, snapshots of every on-screen surface after every
event, and invariants that must hold at all times ("no text on two surfaces", "nothing stuck half-faded").

The real OverlayController (offscreen Qt) is driven through realistic timelines. Qt timers and animations
are replaced by fakes that run on a clock this module controls, so a 30 s session replays in milliseconds
and every timing is deterministic. Run the report from the command line::

    QT_QPA_PLATFORM=offscreen python tests/qa/session_replay.py            # all timelines, all layouts
    QT_QPA_PLATFORM=offscreen python tests/qa/session_replay.py --film      # also write filmstrip PNGs
    QT_QPA_PLATFORM=offscreen python tests/qa/session_replay.py --only done_reply

Nothing here changes production code.
"""

from __future__ import annotations

import contextlib
import os
import re
import sys
import types
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from PySide6.QtCore import QEasingCurve, QObject, QPoint, QRect, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QApplication

SCREEN = QRect(0, 0, 800, 800)       # replaced by the real offscreen screen when the first Rig is built
DESIGN = (1600, 900)                 # timelines place controls in these coordinates; they are scaled to the screen
STEP_S = 0.016


# =============================================================================
# The fake clock
# =============================================================================
class Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.timers: list[FakeTimer] = []
        self.anims: list[FakeAnim] = []
        self.later: list[tuple[float, Callable[[], None]]] = []

    def monotonic(self) -> float:
        return self.now

    perf_counter = monotonic

    def sleep(self, s: float) -> None:
        self.advance(s)

    def advance(self, seconds: float, app: QApplication | None = None) -> None:
        end = self.now + seconds
        while self.now < end - 1e-9:
            self.now = min(end, self.now + STEP_S)
            for t in list(self.timers):
                t._due(self.now)
            for a in list(self.anims):
                a._advance(self.now)
            for item in [x for x in self.later if x[0] <= self.now]:
                self.later.remove(item)
                item[1]()
            if app is not None:
                app.processEvents()


class FakeTimer(QObject):
    timeout = Signal()
    clock: Clock

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._single = False
        self._ms = 0
        self._deadline: float | None = None
        self.clock.timers.append(self)

    def setSingleShot(self, on: bool) -> None:  # noqa: N802
        self._single = on

    def setInterval(self, ms: int) -> None:  # noqa: N802
        self._ms = int(ms)

    def setTimerType(self, _kind: object) -> None:  # noqa: N802 - the real timer's precision hint
        return None

    def interval(self) -> int:
        return self._ms

    def start(self, ms: int | None = None) -> None:
        if ms is not None:
            self._ms = int(ms)
        self._deadline = self.clock.now + self._ms / 1000.0

    def stop(self) -> None:
        self._deadline = None

    def isActive(self) -> bool:  # noqa: N802
        return self._deadline is not None

    def remainingTime(self) -> int:  # noqa: N802
        return -1 if self._deadline is None else max(0, int((self._deadline - self.clock.now) * 1000))

    def _due(self, now: float) -> None:
        if self._deadline is not None and now >= self._deadline - 1e-9:
            if self._single:
                self._deadline = None
            else:
                self._deadline = now + max(1, self._ms) / 1000.0
            self.timeout.emit()

    @staticmethod
    def singleShot(ms: int, fn: Callable[[], None]) -> None:  # noqa: N802
        FakeTimer.clock.later.append((FakeTimer.clock.now + ms / 1000.0, fn))


class FakeAnim(QObject):
    """QVariantAnimation, as measured: start() emits the start value at once, stop() emits nothing,
    finished comes only at the end (after the final value)."""

    valueChanged = Signal(object)  # noqa: N815
    finished = Signal()
    State = QVariantAnimation.State
    clock: Clock

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._dur = 250
        self._a: Any = 0.0
        self._b: Any = 1.0
        self._curve = QEasingCurve(QEasingCurve.Type.Linear)
        self._state = QVariantAnimation.State.Stopped
        self._t0 = 0.0
        self._cur: Any = 0.0
        self.clock.anims.append(self)

    def setDuration(self, ms: int) -> None:  # noqa: N802
        self._dur = int(ms)

    def setEasingCurve(self, curve: Any) -> None:  # noqa: N802
        self._curve = QEasingCurve(curve)

    def setStartValue(self, v: Any) -> None:  # noqa: N802
        self._a = v

    def setEndValue(self, v: Any) -> None:  # noqa: N802
        self._b = v

    def endValue(self) -> Any:  # noqa: N802
        return self._b

    def startValue(self) -> Any:  # noqa: N802
        return self._a

    def currentValue(self) -> Any:  # noqa: N802
        return self._cur

    def state(self) -> Any:
        return self._state

    def start(self) -> None:
        if self._state == QVariantAnimation.State.Running:
            return
        self._state = QVariantAnimation.State.Running
        self._t0 = self.clock.now
        self._emit(0.0)

    def stop(self) -> None:
        self._state = QVariantAnimation.State.Stopped

    def _emit(self, progress: float) -> None:
        k = self._curve.valueForProgress(max(0.0, min(1.0, progress)))
        self._cur = self._a + (self._b - self._a) * k
        self.valueChanged.emit(self._cur)

    def _advance(self, now: float) -> None:
        if self._state != QVariantAnimation.State.Running:
            return
        p = (now - self._t0) / max(0.001, self._dur / 1000.0)
        if p >= 1.0:
            self._emit(1.0)
            self._state = QVariantAnimation.State.Stopped
            self.finished.emit()
        else:
            self._emit(p)


# =============================================================================
# Install the fakes into the overlay modules
# =============================================================================
@contextlib.contextmanager
def fake_time() -> Iterator[Clock]:
    import cursor_label as cl
    import marks as mk
    import overlay as ov
    import subtitles as sb

    clock = Clock()
    FakeTimer.clock = clock
    FakeAnim.clock = clock
    shim = types.SimpleNamespace(monotonic=clock.monotonic, perf_counter=clock.perf_counter, sleep=clock.sleep,
                                 time=clock.monotonic)
    saved: list[tuple[Any, str, Any]] = []

    def patch(mod: Any, name: str, value: Any) -> None:
        if hasattr(mod, name):
            saved.append((mod, name, getattr(mod, name)))
            setattr(mod, name, value)

    import os_control as osc

    for name, value in (("focus_window", lambda hwnd: True), ("foreground_window", lambda: 0),
                        ("set_no_activate", lambda *a: None), ("set_click_through", lambda *a: None),
                        ("set_exclude_from_capture", lambda *a: None)):
        patch(osc, name, value)
    for mod in (ov, sb, mk, cl):
        patch(mod, "time", shim)
        patch(mod, "QTimer", FakeTimer)
        patch(mod, "QVariantAnimation", FakeAnim)
    try:
        yield clock
    finally:
        for mod, name, value in reversed(saved):
            setattr(mod, name, value)


_app: QApplication | None = None


def qapp() -> QApplication:
    global _app
    _app = QApplication.instance() or QApplication([])  # type: ignore[assignment]
    return _app  # type: ignore[return-value]


# =============================================================================
# Snapshots
# =============================================================================
_WORD = re.compile(r"[a-z0-9\u20b9$%.\u00b0]+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("\u201c", " ").replace("\u201d", " "))


def same_message(a: str, b: str) -> bool:
    """Do two surfaces say (nearly) the same thing? Containment of one in the other, or heavy word overlap."""
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return False
    if wa == wb:
        return True                     # the very same words, however few
    if len(wa) < 2 or len(wb) < 2:
        return False
    sa, sb = set(wa), set(wb)
    overlap = len(sa & sb) / max(1, min(len(sa), len(sb)))
    return overlap >= 0.7


@dataclass
class Surface:
    name: str
    visible: bool
    opacity: float
    text: str = ""
    rect: QRect | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def shown(self) -> bool:
        return self.visible and self.opacity > 0.05


@dataclass
class Snap:
    t: float
    label: str
    surfaces: dict[str, Surface]
    state: str
    timers: list[str]
    anims: list[str]
    toasts: list[str]
    spoken: list[str]

    def get(self, name: str) -> Surface:
        return self.surfaces[name]


def capsule_text(win: Any) -> str:
    """What the capsule actually has to say in its current state (not the waveform or the dot)."""
    st = win.state
    if st in ("idle", "ready", "listening", "transcribing", "command"):
        return ""
    parts = [win.headline or win.subline]
    if st in ("acting", "observing") and win.steps:
        parts += [s.label for s in win.steps]
    if st == "confirm":
        parts = [win.headline, win.subline]
    return " ".join(p for p in parts if p).strip()


def snapshot(rig: Rig, label: str) -> Snap:
    ctl = rig.ctl
    w = ctl.window
    surfaces: dict[str, Surface] = {}
    pill = w._pill_rect()
    gtl = w.mapToGlobal(QPoint(int(pill.left()), int(pill.top())))
    caps_rect = QRect(gtl.x(), gtl.y(), int(pill.width()), int(pill.height()))
    surfaces["capsule"] = Surface("capsule", w.isVisible(), w.windowOpacity(), capsule_text(w), caps_rect,
                                  {"state": w.state, "headline": w.headline, "subline": w.subline,
                                   "steps": [s.label for s in w.steps], "idle_handle": w.state == "idle"})
    sub = ctl.subtitles
    if sub is not None:
        box_w, box_h = sub._box if sub._box else (0.0, 0.0)
        bar_rect = QRect(sub.x() + int((sub.width() - box_w) / 2), sub.y() + 28, int(box_w), int(box_h))
        surfaces["bar"] = Surface("bar", sub.isVisible(), sub._reveal, sub.text, bar_rect,
                                  {"kind": sub.kind, "status": sub.status, "chunks_left": len(sub._chunks),
                                   "window": sub.geometry()})
    m = ctl.marks
    for nm, win in (("mark_hl", m.hl), ("mark_note", m.note_win), ("mark_review", m.review),
                    ("mark_review_hl", m.review_hl)):
        surfaces[nm] = Surface(nm, win.isVisible(), getattr(win, "reveal", 1.0), getattr(win, "text", "") or
                               getattr(win, "title", ""), win.geometry())
    for i, pin in enumerate(m.pinned):
        surfaces[f"pin{i}"] = Surface(f"pin{i}", pin.note.isVisible(), pin.note.reveal, pin.note.text,
                                      pin.note.geometry(), {"id": pin.id, "hidden": pin.hidden})
    return Snap(rig.clock.now, label, surfaces, w.state,
                [f"{type(t.parent()).__name__}:{t.interval()}ms" for t in rig.clock.timers if t.isActive()],
                [type(a.parent()).__name__ for a in rig.clock.anims if a.state() == QVariantAnimation.State.Running],
                list(rig.toasts), list(rig.spoken))


# =============================================================================
# Invariants
# =============================================================================
@dataclass
class Violation:
    rule: str
    detail: str
    label: str = ""
    t: float = 0.0

    def __str__(self) -> str:
        return f"[{self.rule}] {self.detail}  (after: {self.label})"


def check(snap: Snap, *, settled: bool, rest: bool = False, ctx: dict[str, Any] | None = None) -> list[Violation]:
    ctx = ctx or {}
    out: list[Violation] = []
    cap, bar = snap.get("capsule"), snap.surfaces.get("bar")

    def v(rule: str, detail: str) -> None:
        out.append(Violation(rule, detail, snap.label, snap.t))

    # 1. the same message must not be on two surfaces at once
    if bar is not None and cap.shown and bar.shown and cap.text and bar.text and same_message(cap.text, bar.text):
        v("DUPLICATE_TEXT", f"capsule says {cap.text!r} while the top bar says {bar.text!r}")
    for name, s in snap.surfaces.items():
        if name.startswith(("mark_", "pin")) and s.shown and s.text and bar is not None and bar.shown and bar.text \
                and same_message(s.text, bar.text):
            v("DUPLICATE_TEXT", f"{name} {s.text!r} repeats the top bar {bar.text!r}")
    if ctx.get("bar_text_in_capsule_too") and bar is not None and bar.shown and cap.shown and cap.extra["headline"] \
            and bar.kind == "reply" and same_message(cap.extra["headline"], bar.text):  # pragma: no cover
        v("DUPLICATE_TEXT", "reply in both")
    # 2. nothing visible with nothing to say
    if bar is not None and bar.shown and not bar.text:
        v("EMPTY_BAR", "the top bar is visible but has no text")
    for name, s in snap.surfaces.items():
        if name.startswith("mark_") and s.shown and not s.text and name not in ("mark_hl", "mark_review_hl"):
            v("EMPTY_MARK", f"{name} is visible without text")
    # 3. settled means finished: nothing half-faded, nothing visible that is fading to nothing
    if settled:
        for name, s in snap.surfaces.items():
            if s.visible and 0.05 < s.opacity < 0.95 and not snap.anims:
                v("STUCK_HALF_FADED", f"{name} sits at opacity {s.opacity:.2f} with no animation running")
            if s.visible and s.opacity <= 0.02 and name != "capsule":
                v("INVISIBLE_BUT_SHOWN", f"{name} is shown (visible=True) at opacity {s.opacity:.2f}")
        if cap.visible and cap.opacity < 0.95 and cap.extra["state"] != "idle" and not snap.anims:
            v("STUCK_HALF_FADED", f"capsule at opacity {cap.opacity:.2f} in state {cap.extra['state']}")
    # 4. geometry: the bar stays on screen and never overlaps the capsule
    if bar is not None and bar.shown and bar.rect is not None:
        area = ctx.get("area", SCREEN)
        if not area.contains(bar.rect):
            v("BAR_OFF_SCREEN", f"bar rect {bar.rect} leaves the work area {area}")
        if cap.shown and cap.rect is not None and cap.extra["state"] not in ("idle", "ready") \
                and bar.rect.intersects(cap.rect):
            v("BAR_OVERLAPS_CAPSULE", f"bar {bar.rect} overlaps the capsule {cap.rect}")
    # 5. at rest: everything quiet
    if rest:
        if cap.extra["state"] != "idle":
            v("NOT_BACK_TO_REST", f"capsule still in state {cap.extra['state']!r}")
        if bar is not None and bar.visible:
            v("BAR_STILL_VISIBLE", f"top bar still visible at rest: kind={bar.kind!r} text={bar.text!r}")
        for name, s in snap.surfaces.items():
            if name.startswith(("mark_", "pin")) and s.visible and not name.startswith("pin"):
                v("MARK_STILL_VISIBLE", f"{name} still visible at rest")
        allowed = ("_breath", "MarksLayer")
        loud = [t for t in snap.timers if not any(a in t for a in allowed)]
        if loud:
            v("TIMERS_AT_REST", f"timers still running at rest: {loud}")
        if snap.anims:
            v("ANIMS_AT_REST", f"animations still running at rest: {snap.anims}")
    return out


# =============================================================================
# The rig
# =============================================================================
class Rig:
    def __init__(self, clock: Clock, *, position: str = "bottom_center", text_surfaces: str = "split",
                 marks_mode: str = "smart", scale: float = 1.0, style: str = "refined", film: bool = False,
                 name: str = "") -> None:
        import overlay as ov

        self.app = qapp()
        self.clock = clock
        self.position, self.text_surfaces, self.marks_mode, self.scale = position, text_surfaces, marks_mode, scale
        self.name = name
        self.toasts: list[str] = []
        self.spoken: list[str] = []
        self.snaps: list[Snap] = []
        self.violations: list[Violation] = []
        self.bar_texts: list[str] = []           # every distinct text the bar showed, in order
        self.stopped = False
        self.ctl = ov.OverlayController(
            accent="#FF8A4C", position=position, autohide_s=4.0, on_command=lambda _t: None,
            on_stop=lambda: setattr(self, "stopped", True), on_quit=lambda: None, on_open_logs=lambda: None,
            style=style, text_surfaces=text_surfaces, marks_mode=marks_mode, text_scale=scale)
        self.ctl.tray.showMessage = lambda title, text, *a, **k: self.toasts.append(f"{title}: {text}")  # type: ignore[method-assign]
        from PySide6.QtCore import QPointF

        global SCREEN
        SCREEN = self.app.primaryScreen().availableGeometry()
        self.ctl.marks.pointer = lambda: QPointF(SCREEN.width() * 0.75, SCREEN.height() * 0.75)  # type: ignore[assignment]
        self.film_frames: list[tuple[str, QPixmap]] | None = [] if film else None
        self.ctx: dict[str, Any] = {"area": SCREEN}
        self.pump(0.3)

    # ---- time
    def pump(self, seconds: float) -> None:
        self.clock.advance(seconds, self.app)

    def wait(self, seconds: float, label: str = "", *, settled: bool = False) -> Snap:
        """Let time pass in 100 ms slices, snapshotting (and checking) between them."""
        left = seconds
        snap = None
        while left > 1e-9:
            dt = min(0.1, left)
            self.pump(dt)
            left -= dt
            snap = self.record(label or f"wait {seconds:g}s", settled=False)
        if snap is None:
            snap = self.record(label or "now", settled=settled)
        if settled:
            snap = self.record(label or "settled", settled=True)
        return snap

    def record(self, label: str, *, settled: bool = False, rest: bool = False) -> Snap:
        snap = snapshot(self, label)
        self.snaps.append(snap)
        bar = snap.surfaces.get("bar")
        if bar is not None and bar.shown and bar.text and (not self.bar_texts or self.bar_texts[-1] != bar.text):
            self.bar_texts.append(bar.text)
        self.violations += check(snap, settled=settled, rest=rest, ctx=self.ctx)
        if self.film_frames is not None:
            self.film_frames.append((f"{snap.t - 1000:5.2f}s  {label}", self.grab()))
        return snap

    def do(self, label: str, fn: Callable[[], Any], after: float = 0.05) -> Snap:
        fn()
        self.pump(after)
        return self.record(label)

    def settle(self, label: str = "settled", seconds: float = 12.0, *, rest: bool = False) -> Snap:
        """Run out every timer and fade; check the strict 'nothing stuck' rules."""
        left = seconds
        while left > 1e-9:
            dt = min(0.25 if seconds <= 30 else 1.0, left)        # fine slices for a reply being paged
            self.pump(dt)
            left -= dt
            self.record(f"{label} (+{seconds - left:g}s)")
        return self.record(label, settled=True, rest=rest)

    # ---- pictures
    def grab(self) -> QPixmap:
        """The screen as the user would see it, cropped to the bands where Skyfall draws (top and bottom)."""
        full = QPixmap(SCREEN.width(), SCREEN.height())
        full.fill(QColor("#46598a"))
        p = QPainter(full)
        wins = [self.ctl.window, self.ctl.subtitles, self.ctl.marks.hl, self.ctl.marks.note_win,
                self.ctl.marks.review, self.ctl.marks.review_hl]
        wins += [pin.highlight for pin in self.ctl.marks.pinned] + [pin.note for pin in self.ctl.marks.pinned]
        for w in wins:
            if w is None or not w.isVisible():
                continue
            op = getattr(w, "_reveal", None)
            if op is None:
                op = getattr(w, "reveal", None)
            if w is self.ctl.window:
                op = w.windowOpacity()
            if op is not None and op <= 0.02:
                continue
            pm = w.grab()
            if op is not None and op < 1.0:
                p.setOpacity(max(0.0, op))
            p.drawPixmap(w.geometry().topLeft(), pm)
            p.setOpacity(1.0)
        p.end()
        top_h, bot_h = 200, 240
        out = QPixmap(SCREEN.width(), top_h + bot_h + 6)
        out.fill(QColor("#101014"))
        q = QPainter(out)
        q.drawPixmap(0, 0, full, 0, 0, SCREEN.width(), top_h)
        q.drawPixmap(0, top_h + 6, full, 0, SCREEN.height() - bot_h, SCREEN.width(), bot_h)
        q.end()
        return out

    def write_film(self, path: str, cols: int = 3, max_frames: int = 9) -> None:
        if not self.film_frames:
            return
        frames = self.film_frames
        if len(frames) > max_frames:
            idx = sorted({round(i * (len(frames) - 1) / (max_frames - 1)) for i in range(max_frames)})
            frames = [frames[i] for i in idx]
        w, h = frames[0][1].width(), frames[0][1].height()
        rows = (len(frames) + cols - 1) // cols
        sheet = QPixmap(cols * w, rows * (h + 22))
        sheet.fill(QColor("#101014"))
        p = QPainter(sheet)
        p.setPen(QColor("#d0d0d8"))
        for i, (cap, pm) in enumerate(frames):
            x, y = (i % cols) * w, (i // cols) * (h + 22)
            p.drawText(x + 6, y + 15, cap[:90])
            p.drawPixmap(x, y + 22, pm)
        p.end()
        sheet.save(path)

    # ---- the outputs the app would produce
    def say(self, text: str) -> None:
        self.spoken.append(text)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.ctl.close()


def px(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """A rectangle given in 1600x900 design space -> the real (offscreen) screen's pixels."""
    fx, fy = SCREEN.width() / DESIGN[0], SCREEN.height() / DESIGN[1]
    return (int(rect[0] * fx), int(rect[1] * fy), int(rect[2] * fx), int(rect[3] * fy))


# =============================================================================
# Timelines. Each takes a Rig and plays one realistic session; invariants are checked after every event.
# =============================================================================
ELEMENT = (1000, 300, 1180, 340)           # a button, in physical pixels
ROW = (200, 420, 760, 452)                 # a list row


def anchor(rect: tuple[int, int, int, int] = ELEMENT, eid: str = "") -> Any:
    from marks_api import Anchor

    return Anchor(rect=px(rect), element_id=eid)


def tl_push_to_talk(r: Rig) -> None:
    """Hold the key, speak, release; Claude works through three clicks, then answers aloud."""
    c = r.ctl
    r.do("press talk key", lambda: c.state("listening", {}))
    for i, cap in enumerate(["open", "open spotify", "open spotify and play", "open spotify and play my focus",
                             "open spotify and play my focus playlist"]):
        r.do(f"caption {i}", lambda cap=cap: c.caption(cap), after=0.2)
        r.do("level", lambda: c.level(0.4), after=0.05)
    r.do("release", lambda: c.state("transcribing", {}), after=0.5)
    r.do("thinking", lambda: c.state("thinking", {"model": "claude-haiku-5-5",
                                                  "command": "open spotify and play my focus playlist"}))
    for tok in ["Opening", " Spotify", " and", " searching", " for", " your", " focus", " playlist"]:
        r.do("intent token", lambda tok=tok: c.stream_text(tok), after=0.06)
    r.do("plan", lambda: c.plan(["Open Spotify", "Click Search", "Type focus"]))
    r.do("acting", lambda: c.state("acting", {"stop_condition": "search results"}))
    for i, (lab, rect) in enumerate([("Open Spotify", ELEMENT), ("Click Search", (300, 80, 700, 120)),
                                     ("Type focus", None)]):
        r.do(f"step {i} running", lambda i=i: c.step(i, "running"), after=0.05)
        if rect is not None:
            r.do(f"highlight {i}", lambda rect=rect: c.highlight(anchor(rect)), after=0.2)
        r.do(f"step {i} done", lambda i=i: c.step(i, "done"), after=0.3)
    r.do("observing", lambda: c.state("observing", {}), after=0.6)
    msg = "Playing your focus playlist on Spotify."
    r.do("done", lambda: c.state("done", {"message": msg, "command": "open spotify", "voice": True}), after=0.1)
    r.say(msg)
    r.wait(6.0, "reading the reply")
    r.settle("end of session", 15.0, rest=True)


def tl_long_reply(r: Rig) -> None:
    c = r.ctl
    c.state("thinking", {"model": "claude-haiku-5-5", "command": "what's on my calendar"})
    msg = ("You have three things today. A design review at ten, lunch with Priya at one, and a dentist "
           "appointment at four thirty. Tomorrow is clear until the afternoon, when the quarterly planning "
           "call starts at two.")
    r.do("done (long)", lambda: c.state("done", {"message": msg, "command": "calendar"}))
    r.wait(2.0, "reading 1")
    r.wait(3.0, "reading 2")
    r.settle("end", 20.0, rest=True)
    full = " ".join(r.bar_texts)
    for token in (() if r.ctl.subtitles is None else ("design", "dentist", "quarterly")):
        pass
    for token in (() if r.ctl.subtitles is None else ("design", "dentist", "quarterly")):
        if token not in full.lower():
            r.violations.append(Violation("REPLY_TRUNCATED", f"the word {token!r} was never shown in the top bar; "
                                          f"the bar showed {r.bar_texts!r}", "long reply", r.clock.now))


def tl_hands_free(r: Rig) -> None:
    """Wake word turn, answer, follow-up window, a second command inside it, barge-in."""
    c = r.ctl
    r.do("hands-free turn starts", lambda: c.state("listening", {}))
    r.do("caption", lambda: c.caption("skyfall what is the weather in pune"), after=0.4)
    r.do("transcribing", lambda: c.state("transcribing", {}), after=0.4)
    r.do("thinking", lambda: c.state("thinking", {"model": "claude-haiku-5-5", "command": "weather in pune"}))
    r.do("intent", lambda: c.stream_text("Checking the weather"), after=0.2)
    msg = "It's 24 degrees and sunny in Pune, with a light breeze from the west."
    r.do("done", lambda: c.state("done", {"message": msg, "command": "weather"}), after=0.1)
    r.say(msg)
    r.wait(0.5, "spoken")
    r.do("follow-up opens", lambda: c.followup_open(10.0), after=0.1)
    r.wait(3.0, "waiting for reply")
    r.do("reply turn starts (no wake word)", lambda: c.state("listening", {}))
    r.do("caption", lambda: c.caption("and tomorrow"), after=0.4)
    r.do("transcribing", lambda: c.state("transcribing", {}), after=0.3)
    r.do("thinking", lambda: c.state("thinking", {"model": "claude-haiku-5-5", "command": "and tomorrow"}))
    r.do("intent", lambda: c.stream_text("Looking up tomorrow"), after=0.2)
    r.do("barge-in: user talks over it", lambda: c.state("listening", {}))
    r.do("interrupted", lambda: c.state("stopped", {"message": "Stopped."}), after=0.2)
    r.do("new caption", lambda: c.caption("open notepad"), after=0.4)
    r.do("idle (turn dropped)", lambda: c.state("idle", {}), after=0.2)
    r.settle("end", 20.0, rest=True)


def tl_web_answer(r: Rig) -> None:
    c = r.ctl
    c.state("thinking", {"model": "claude-haiku-5-5", "command": "weather in pune today"})
    r.record("thinking")
    r.do("streams while searching", lambda: c.stream_text("Looking that up"), after=0.5)
    msg = "24 degrees and sunny."
    r.do("done", lambda: c.state("done", {"message": msg, "command": "weather"}))
    r.say(msg)
    r.settle("end", 15.0, rest=True)


def tl_confirm(r: Rig, allow: bool = True) -> None:
    import threading

    c = r.ctl
    c.state("thinking", {"model": "claude-haiku-5-5", "command": "delete the three old files"})
    c.plan(["Select files", "Press Shift+Delete"])
    c.state("acting", {})
    c.step(0, "done")
    c.step(1, "running")
    r.record("acting")
    box: dict[str, Any] = {}

    def ask() -> None:
        # confirm() blocks the agent thread; here the UI thread plays both roles.
        t = threading.Thread(target=lambda: box.setdefault("ok", c.confirm(
            "Permanently delete 3 files?", "Shift+Delete skips the Recycle Bin.", 5.0)), daemon=True)
        t.start()
        box["t"] = t

    r.do("confirm asked", ask, after=0.4)
    for _ in range(5):
        r.app.processEvents()
        __import__("time").sleep(0.01)
    r.record("confirm card")
    r.do("user answers", lambda: c.resolve_confirm(allow), after=0.3)
    box["t"].join(timeout=2)
    r.pump(0.1)                     # the agent thread's own queued signals land before its next call
    if allow:
        r.do("acting again", lambda: c.state("acting", {}))
        r.do("done", lambda: c.state("done", {"message": "Deleted the three old files.", "command": "delete"}))
    else:
        r.do("stopped", lambda: c.state("stopped", {"message": "Action denied. Task stopped."}))
    r.settle("end", 15.0, rest=True)


def tl_send_review(r: Rig, cancel: bool = False) -> None:
    import threading

    c = r.ctl
    c.state("thinking", {"model": "claude-haiku-5-5", "command": "send the email"})
    c.plan(["Click Send"])
    c.state("acting", {})
    c.step(0, "running")
    r.record("acting")
    box: dict[str, Any] = {}
    t = threading.Thread(target=lambda: box.setdefault("ok", c.review(anchor((1000, 800, 1100, 840)),
                                                                     "Sending in 3 s", 3.0)), daemon=True)
    r.do("review starts", t.start, after=0.3)
    for _ in range(5):
        r.app.processEvents()
        __import__("time").sleep(0.02)
    r.record("review card")
    if cancel:
        r.do("Esc cancels", lambda: c.cancel_review(), after=0.3)
        t.join(timeout=2)
        r.pump(0.1)
        r.do("stopped", lambda: c.state("stopped", {"message": "Stopped before sending."}))
    else:
        r.wait(3.5, "countdown runs out")
        t.join(timeout=3)
        r.pump(0.1)
        r.do("sent", lambda: c.step(0, "done"))
        r.do("done", lambda: c.state("done", {"message": "Sent.", "command": "send the email"}))
    r.settle("end", 15.0, rest=True)


def tl_error(r: Rig) -> None:
    c = r.ctl
    c.state("thinking", {"model": "claude-haiku-5-5", "command": "open the report"})
    r.record("thinking")
    r.do("error", lambda: c.state("error", {"message": "Network error talking to the Claude API.",
                                            "command": "open the report"}))
    r.say("Network error talking to the Claude API.")
    r.settle("end", 15.0, rest=True)


def tl_refusal(r: Rig) -> None:
    c = r.ctl
    c.state("thinking", {"model": "claude-sonnet-5-5", "command": "do something"})
    r.do("refusal", lambda: c.state("refusal", {"message": "Claude declined this request."}))
    r.settle("end", 15.0, rest=True)


def tl_paused(r: Rig) -> None:
    c = r.ctl
    c.state("thinking", {"model": "claude-haiku-5-5", "command": "open a new tab"})
    c.plan(["Press Ctrl+T", "Type github.com"])
    c.state("acting", {})
    c.step(0, "done")
    c.step(1, "running")
    r.record("acting")
    msg = "Paused because you moved the mouse. Say \u201ccontinue\u201d to pick up where I left off."
    r.do("paused", lambda: c.state("question", {"message": msg, "command": "open a new tab"}))
    r.settle("end", 15.0, rest=True)


def tl_stopped(r: Rig) -> None:
    c = r.ctl
    c.state("thinking", {"model": "claude-haiku-5-5", "command": "open a new tab"})
    c.stream_text("Opening a new tab")
    c.plan(["Press Ctrl+T"])
    c.state("acting", {})
    c.step(0, "running")
    r.record("acting")
    r.do("Esc Esc", lambda: c.state("stopped", {"message": "Stopped.", "command": "open a new tab"}))
    r.settle("end", 15.0, rest=True)


def tl_interrupted_typing(r: Rig) -> None:
    """Typing while busy: the bar opens, the task is interrupted, then the typed text runs."""
    c = r.ctl
    c.state("thinking", {"model": "claude-haiku-5-5", "command": "open youtube"})
    c.stream_text("Opening YouTube")
    c.plan(["Press Ctrl+T"])
    c.state("acting", {})
    r.record("acting")
    r.do("command bar opens", lambda: c.open_command_bar(0), after=0.3)
    r.do("task interrupted (no ui state)", lambda: None, after=0.2)
    r.do("typed command submitted", lambda: c.window.command_submitted.emit("open netflix"), after=0.1)
    r.do("new task thinking", lambda: c.state("thinking", {"model": "claude-haiku-5-5", "command": "open netflix"}))
    r.do("done", lambda: c.state("done", {"message": "Opened Netflix.", "command": "open netflix"}))
    r.settle("end", 15.0, rest=True)


def tl_guide(r: Rig) -> None:
    """'Show me where Night light is' then 'next'."""
    c = r.ctl
    c.state("thinking", {"model": "claude-haiku-5-5", "command": "show me where night light is"})
    c.stream_text("Showing you the Display setting")
    c.plan(["Point at Display"])
    c.state("acting", {})
    c.step(0, "running")
    r.record("acting")
    r.do("point 1", lambda: c.point(anchor((700, 200, 900, 240)), "Open Display", 1), after=0.4)
    c.step(0, "done")
    msg = "Open Display first."
    r.do("done", lambda: c.state("done", {"message": msg, "command": "show me where night light is"}))
    r.say(msg)
    r.wait(6.0, "guide up")
    r.do("next: thinking", lambda: c.state("thinking", {"model": "claude-haiku-5-5", "command": "next"}))
    r.do("point 2 (clears 1)", lambda: (c.clear_marks(), c.point(anchor((700, 280, 900, 320)),
                                                                 "Turn on Night light", 2)), after=0.4)
    r.do("done", lambda: c.state("done", {"message": "Now Night light.", "command": "next"}))
    r.wait(8.0, "guide up")
    r.do("clear the marks", lambda: c.clear_marks(), after=0.5)
    r.settle("end", 20.0, rest=True)


def tl_instant_command(r: Rig) -> None:
    c = r.ctl
    r.do("done (instant)", lambda: c.state("done", {"message": "Opened Spotify", "command": "open spotify",
                                                    "voice": True}))
    r.settle("end", 15.0, rest=True)


def tl_rapid(r: Rig) -> None:
    c = r.ctl
    for i, cmd in enumerate(["open notepad", "volume 30", "what's the weather", "open chrome", "close this tab"]):
        c.state("listening", {})
        r.record(f"{i} listening")
        r.do(f"{i} caption", lambda cmd=cmd: c.caption(cmd), after=0.15)
        r.do(f"{i} transcribing", lambda: c.state("transcribing", {}), after=0.1)
        r.do(f"{i} thinking", lambda cmd=cmd: c.state("thinking", {"model": "claude-haiku-5-5", "command": cmd}),
             after=0.05)
        r.do(f"{i} stream", lambda: c.stream_text("Working on it"), after=0.05)
        r.do(f"{i} done", lambda cmd=cmd: c.state("done", {"message": f"Done: {cmd}.", "command": cmd}), after=0.4)
    r.settle("end", 20.0, rest=True)


def tl_game_mode(r: Rig) -> None:
    c = r.ctl
    c.state("thinking", {"model": "claude-haiku-5-5", "command": "open the map"})
    c.stream_text("Opening the map")
    c.plan(["Press M"])
    c.state("acting", {})
    r.record("acting")
    r.do("game starts: suppressed", lambda: c.window.set_suppressed(True), after=0.3)
    r.do("highlight while suppressed", lambda: c.highlight(anchor()), after=0.2)
    r.do("done while suppressed", lambda: c.state("done", {"message": "Opened the map.", "command": "map"}))
    r.wait(2.0, "suppressed")
    r.do("game ends", lambda: c.window.set_suppressed(False), after=0.4)
    r.settle("end", 15.0, rest=True)


def tl_noisy_text(r: Rig) -> None:
    """Edge texts: very long single word, empty message, newlines, markdown, emoji, RTL."""
    c = r.ctl
    for i, msg in enumerate(["", "   ", "x" * 300, "Line one\nLine two\n\nLine four", "**Bold** and `code` [link](http://x.y)",
                             "Done \u2705 \u2014 \u0645\u0631\u062d\u0628\u0627 \u4f60\u597d", "A " * 200]):
        c.state("thinking", {"model": "claude-haiku-5-5", "command": "t"})
        r.do(f"edge {i}", lambda msg=msg: c.state("done", {"message": msg, "command": "t"}), after=0.2)
        r.wait(3.0, f"edge {i} reading")
    r.settle("end", 70.0, rest=True)


TIMELINES: dict[str, Callable[[Rig], None]] = {
    "push_to_talk": tl_push_to_talk,
    "long_reply": tl_long_reply,
    "hands_free": tl_hands_free,
    "web_answer": tl_web_answer,
    "confirm_allow": lambda r: tl_confirm(r, True),
    "confirm_deny": lambda r: tl_confirm(r, False),
    "review_send": lambda r: tl_send_review(r, False),
    "review_cancel": lambda r: tl_send_review(r, True),
    "error": tl_error,
    "refusal": tl_refusal,
    "paused": tl_paused,
    "stopped": tl_stopped,
    "interrupted_typing": tl_interrupted_typing,
    "guide": tl_guide,
    "instant": tl_instant_command,
    "rapid": tl_rapid,
    "game_mode": tl_game_mode,
    "noisy_text": tl_noisy_text,
}

LAYOUTS = [
    {"position": "bottom_center", "text_surfaces": "split", "marks_mode": "smart", "scale": 1.0},
    {"position": "top_center", "text_surfaces": "split", "marks_mode": "smart", "scale": 1.0},
    {"position": "bottom_right", "text_surfaces": "split", "marks_mode": "smart", "scale": 1.0},
    {"position": "bottom_center", "text_surfaces": "capsule", "marks_mode": "smart", "scale": 1.0},
    {"position": "bottom_center", "text_surfaces": "split", "marks_mode": "asked", "scale": 1.0},
    {"position": "bottom_center", "text_surfaces": "split", "marks_mode": "off", "scale": 1.0},
    {"position": "bottom_center", "text_surfaces": "split", "marks_mode": "smart", "scale": 1.5},
    {"position": "top_center", "text_surfaces": "split", "marks_mode": "smart", "scale": 1.5},
]


def layout_id(lay: dict[str, Any]) -> str:
    return f"{lay['position']}-{lay['text_surfaces']}-{lay['marks_mode']}-x{lay['scale']}"


def run_timeline(name: str, layout: dict[str, Any], film: bool = False) -> Rig:
    with fake_time() as clock:
        rig = Rig(clock, film=film, name=name, **layout)
        try:
            TIMELINES[name](rig)
        finally:
            rig.close()
    return rig


def run_transition(a: str, b: str, layout: dict[str, Any] | None = None) -> Rig:
    """Reach state ``a``, then ``b`` right after, then let everything settle: must end at rest."""
    layout = layout or LAYOUTS[0]
    with fake_time() as clock:
        rig = Rig(clock, name=f"{a}->{b}", **layout)
        try:
            for st in (a, b):
                info = STATE_INFO.get(st, {})
                if st == "acting":
                    rig.ctl.plan(["Click Save", "Type name"])
                rig.do(st, lambda st=st, info=info: rig.ctl.state(st, dict(info)), after=0.15)
            if b in ("thinking", "acting", "observing", "listening", "transcribing"):
                # Not resting states: in a real session the agent or the voice code always ends them with a
                # result or an idle. (A task that never does is its own bug, but not this check.)
                rig.do("end of turn", lambda: rig.ctl.state("idle", {}), after=0.15)
            rig.settle(f"{a}->{b} settled", 25.0, rest=True)
        finally:
            rig.close()
    return rig


STATE_INFO: dict[str, dict[str, Any]] = {
    "thinking": {"model": "claude-haiku-5-5", "command": "save the file"},
    "acting": {"stop_condition": "x"},
    "observing": {},
    "done": {"message": "Saved the file.", "command": "save"},
    "question": {"message": "Which folder should I use?"},
    "error": {"message": "Couldn't find a Save button."},
    "stopped": {"message": "Stopped."},
    "refusal": {"message": "Claude declined this request."},
    "impossible": {"message": "That isn't possible here."},
    "listening": {},
    "transcribing": {},
    "idle": {},
    "ready": {"message": "Skyfall ready · push to talk"},
}


def main(argv: list[str]) -> int:
    only = argv[argv.index("--only") + 1] if "--only" in argv else None
    film = "--film" in argv
    out_dir = "/tmp/claude-0/s/921284558523/scratchpad/bug"
    total = 0
    by_rule: dict[str, list[str]] = {}
    for name in TIMELINES:
        if only and only != name:
            continue
        for lay in LAYOUTS:
            rig = run_timeline(name, lay, film=(film and lay is LAYOUTS[0]) or (film and lay is LAYOUTS[1]))
            seen: set[tuple[str, str]] = set()
            for vio in rig.violations:
                key = (vio.rule, vio.detail)
                if key in seen:
                    continue
                seen.add(key)
                total += 1
                by_rule.setdefault(vio.rule, []).append(f"{name} / {layout_id(lay)}: {vio}")
            if film and rig.film_frames:
                rig.write_film(f"{out_dir}/film_{name}_{lay['position']}_{lay['text_surfaces']}.png")
    print(f"\n{total} distinct violations")
    for rule, items in sorted(by_rule.items(), key=lambda kv: -len(kv[1])):
        print(f"\n== {rule}  ({len(items)})")
        for it in items[:6]:
            print("  ", it)
        if len(items) > 6:
            print(f"   ... and {len(items) - 6} more")
    return 1 if total else 0


if __name__ == "__main__":
    qapp()
    raise SystemExit(main(sys.argv[1:]))


# =============================================================================
# Fuzzing: random event sequences, then the strict "everything is back at rest" check
# =============================================================================
FUZZ_WORDS = "open the file and save it then close window now please search spotify weather today".split()


def _fuzz_events(r: Rig, rnd: Any) -> list[tuple[str, Callable[[], Any]]]:
    c = r.ctl

    def words(n: int) -> str:
        return " ".join(rnd.choice(FUZZ_WORDS) for _ in range(n))

    msg_pool = ["Done.", "Opened Spotify", words(6) + ".", words(30) + ".", "Which folder should I use?",
                "Couldn't find a Save button.", "Stopped.", "x" * 120]
    ev: list[tuple[str, Callable[[], Any]]] = [
        ("listening", lambda: c.state("listening", {})),
        ("transcribing", lambda: c.state("transcribing", {})),
        ("caption", lambda: c.caption(words(rnd.randint(1, 12)))),
        ("level", lambda: c.level(rnd.random())),
        ("thinking", lambda: c.state("thinking", {"model": "claude-haiku-5-5", "command": words(4)})),
        ("stream", lambda: c.stream_text(words(2) + " ")),
        ("plan", lambda: c.plan([words(2) for _ in range(rnd.randint(1, 4))])),
        ("plan_add", lambda: c.plan_add(words(2))),
        ("step", lambda: c.step(rnd.randint(0, 3), rnd.choice(["running", "done", "error"]))),
        ("acting", lambda: c.state("acting", {})),
        ("observing", lambda: c.state("observing", {})),
        ("done", lambda: c.state("done", {"message": rnd.choice(msg_pool), "command": "x"})),
        ("question", lambda: c.state("question", {"message": rnd.choice(msg_pool)})),
        ("error", lambda: c.state("error", {"message": rnd.choice(msg_pool)})),
        ("stopped", lambda: c.state("stopped", {"message": "Stopped."})),
        ("idle", lambda: c.state("idle", {})),
        ("idle msg", lambda: c.state("idle", {"message": "Didn't catch that"})),
        ("followup", lambda: c.followup_open(rnd.choice([2.0, 10.0]))),
        ("highlight", lambda: c.highlight(anchor(rnd.choice([ELEMENT, ROW])))),
        ("note", lambda: c.note(anchor(rnd.choice([ELEMENT, ROW])), words(3), 2.5)),
        ("point", lambda: c.point(anchor(rnd.choice([ELEMENT, ROW])), words(3), rnd.choice([None, 1, 2]))),
        ("clear marks", lambda: c.clear_marks()),
        ("suppress", lambda: c.window.set_suppressed(rnd.random() < 0.5)),
        ("input active", lambda: c.input_active(rnd.random() < 0.5)),
        ("command bar", lambda: c.open_command_bar(0)),
        ("escape", lambda: c.escape_pressed(busy=rnd.random() < 0.5)),
    ]
    return ev


def fuzz_once(seed: int, layout: dict[str, Any], n_events: int = 25, film: bool = False) -> Rig:
    import random

    rnd = random.Random(seed)
    with fake_time() as clock:
        rig = Rig(clock, film=film, name=f"fuzz{seed}", **layout)
        errors: list[str] = []
        old_hook = sys.excepthook
        sys.excepthook = lambda t, v, tb: errors.append(f"{t.__name__}: {v}")  # type: ignore[assignment]
        try:
            events = _fuzz_events(rig, rnd)
            log: list[str] = []
            for _ in range(n_events):
                label, fn = rnd.choice(events)
                log.append(label)
                try:
                    rig.do(label, fn, after=rnd.choice([0.0, 0.02, 0.1, 0.3, 1.0, 3.0]))
                except Exception as exc:  # noqa: BLE001 - an exception from the overlay itself is a finding
                    rig.violations.append(Violation("EXCEPTION", f"{type(exc).__name__}: {exc}", label, clock.now))
            rig.ctl.window.set_suppressed(False)
            rig.ctl.clear_marks()
            rig.ctl.state("idle", {})
            rig.pump(0.5)
            rig.settle("fuzz end", 90.0, rest=True)
            for e in errors:
                rig.violations.append(Violation("SLOT_EXCEPTION", e, "fuzz", clock.now))
            rig.fuzz_log = log                        # type: ignore[attr-defined]
        finally:
            sys.excepthook = old_hook
            rig.close()
    return rig
