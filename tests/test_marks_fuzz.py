"""Stress the on-screen marks with random, realistic sequences and check what must always hold:
nothing stays on screen with nothing to show, no fade gets stuck, windows go back to the pool,
timers and the hook stop when nothing is pinned, the click ring never repeats a highlight, the send
review always resolves, and no thread ever raises."""

from __future__ import annotations

import os
import random
import sys
import threading
import time
import zlib
from collections.abc import Iterator

import pytest
from PySide6.QtCore import QPoint, QRect, QRectF, Qt
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cursor_label as cl
import marks as mk
import os_control as osc
import overlay as ov
from marks_api import RECT_UNKNOWN, Anchor

SCALE = 0.12          # animations run at this fraction of their real length


class Scr:
    def __init__(self, x: int = 0, w: int = 1600, h: int = 900, dpr: float = 1.0) -> None:
        self.x, self.w, self.h, self.dpr = x, w, h, dpr

    def geometry(self) -> QRect:
        return QRect(self.x, 0, self.w, self.h)

    def availableGeometry(self) -> QRect:  # noqa: N802 - Qt name
        return QRect(self.x, 0, self.w, self.h - 40)

    def devicePixelRatio(self) -> float:  # noqa: N802 - Qt name
        return self.dpr


SCREEN_SETS = {
    "one": [Scr()],
    "two": [Scr(0), Scr(1600, 1920, 1080)],
    "mixed": [Scr(0, 1536, 864, 1.25), Scr(1920, 1920, 1080, 1.0)],      # Qt keeps each origin physical
}


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _fast_animations(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[object]]:
    real = mk._MarkWindow._animate

    def quick(self: mk._MarkWindow, to: float, ms: int) -> None:
        real(self, to, max(8, int(ms * SCALE)))

    monkeypatch.setattr(mk._MarkWindow, "_animate", quick)
    monkeypatch.setattr(mk, "HIGHLIGHT_S", 0.08)
    crashes: list[object] = []
    old_hook, old_thread_hook = sys.excepthook, threading.excepthook
    sys.excepthook = lambda *a: crashes.append(a[1])
    threading.excepthook = lambda a: crashes.append(a.exc_value)
    yield crashes
    sys.excepthook, threading.excepthook = old_hook, old_thread_hook
    assert not crashes, f"exceptions: {crashes[:3]}"


def pump(qapp: QApplication, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.004)


def rand_rect(rng: random.Random, screens: list[Scr]) -> tuple[int, int, int, int]:
    scr = rng.choice(screens)
    kind = rng.random()
    if kind < 0.08:                                   # huge
        w, h = int(scr.w * scr.dpr * 0.9), int(scr.h * scr.dpr * 0.9)
    elif kind < 0.2:                                  # a wide row
        w, h = rng.randint(300, 900), rng.randint(20, 44)
    elif kind < 0.25:                                 # 1 pixel
        w, h = 1, 1
    else:
        w, h = rng.randint(30, 260), rng.randint(20, 90)
    if rng.random() < 0.07:                           # off every screen
        return (-3000, -3000, -3000 + w, -3000 + h)
    x = scr.x + rng.randint(0, max(1, int(scr.w * scr.dpr) - w))
    y = rng.randint(0, max(1, int(scr.h * scr.dpr) - h))
    return (x, y, x + w, y + h)


def rand_anchor(rng: random.Random, screens: list[Scr]) -> Anchor:
    hwnd = rng.choice([0, 101, 102, 103])
    if rng.random() < 0.2:
        x, y, *_ = rand_rect(rng, screens)
        return Anchor(x=x, y=y, hwnd=hwnd, pid=hwnd * 10)
    r = rand_rect(rng, screens)
    return Anchor(rect=r, element_id=f"e{rng.randint(1, 30)}#{rng.randint(1, 9)}", hwnd=hwnd, pid=hwnd * 10,
                  nearby=tuple(rand_rect(rng, screens) for _ in range(rng.randint(0, 4))))


class World:
    """The fakes behind a layer: control rectangles, window frames and visibility."""

    def __init__(self, rng: random.Random, screens: list[Scr]) -> None:
        self.rng, self.screens = rng, screens
        self.visible = True
        self.frame_shift = 0
        self.chaos = True            # random answers; off at the end so the layer can come to rest

    def rect_source(self, anchor: Anchor) -> object:
        if not self.chaos:
            return anchor.rect
        roll = self.rng.random()
        if roll < 0.2:
            return None
        if roll < 0.4:
            return RECT_UNKNOWN
        if roll < 0.7 and anchor.rect:
            return tuple(v + self.rng.randint(-40, 40) for v in anchor.rect)
        return anchor.rect

    def window_frame(self, hwnd: int) -> tuple[int, int, int, int] | None:
        if not hwnd:
            return None
        s = self.frame_shift
        return (100 + s, 100, 1500 + s, 800)

    def window_visible(self, hwnd: int) -> bool:
        return self.visible or not hwnd


def make_layer(world: World, **kw: object) -> mk.MarksLayer:
    layer = mk.MarksLayer("#FF8A4C", screens=lambda: world.screens, pointer=lambda: None,
                          async_refresh=False, window_frame=world.window_frame,
                          window_visible=world.window_visible, rect_source=world.rect_source,
                          avoid=lambda: [QRectF(700, 820, 200, 60), QRectF(600, 10, 400, 60)], **kw)  # type: ignore[arg-type]
    layer.motion = True
    return layer


def settle_checks(qapp: QApplication, layer: mk.MarksLayer, *, expect_pins: bool = False) -> None:
    pump(qapp, 0.35)
    wins = layer._all_windows()
    assert len({id(w) for w in wins}) == len(wins), "a mark window is in two places at once"
    assert len(layer.pinned) <= mk.MAX_PINNED
    spare = {id(w) for pair in layer._spare for w in pair}
    for pin in layer.pinned:
        assert id(pin.highlight) not in spare and id(pin.note) not in spare
    for w in wins:
        assert w._anim.state() == w._anim.State.Stopped, (
            f"a fade is stuck on {type(w).__name__} (reveal {w.reveal:.2f}, visible {w.isVisible()}, "
            f"state {w._anim.state()}, at {w._anim.currentTime()} of {w._anim.duration()} ms, "
            f"end {w._anim.endValue()}, pinned {any(w in (p.highlight, p.note) for p in layer.pinned)}, "
            f"spare {any(w in pair for pair in layer._spare)}, hl {w is layer.hl})")
        if w.isVisible():
            assert w.reveal > 0.99, f"{type(w).__name__} is on screen but faded ({w.reveal:.2f})"
        else:
            assert w.reveal <= 0.01, f"{type(w).__name__} is hidden but half shown ({w.reveal:.2f})"
    for h, n in layer._spare:
        assert not h.isVisible() and not n.isVisible(), "a pooled window is still on screen"
    assert not layer.hl.isVisible(), "a highlight outlived its time"
    assert not layer.note_win.isVisible(), "a note outlived its time"
    if not layer.pinned:
        assert not layer._track.isActive() and not layer._follow.isActive()
        assert not layer.hook._hooks
    geoms = [QRectF(s.geometry()) for s in layer.screens()]
    for w in wins:                                    # nothing may sit off every screen (the (0,0) corner bug)
        if w.isVisible() and w is not layer.review and w is not layer.review_hl:
            body = QRectF(getattr(w, "box", None) or getattr(w, "target", QRectF()))
            assert any(not body.intersected(g).isEmpty() for g in geoms), (
                f"{type(w).__name__} is shown at {body} on no screen")
    for w in wins:                                    # nothing but a pinned note ever takes clicks
        passes = bool(w.windowFlags() & Qt.WindowType.WindowTransparentForInput)
        assert passes or w.clickable, f"{type(w).__name__} would catch clicks"


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("screens", sorted(SCREEN_SETS))
def test_random_sequences_leave_nothing_behind(qapp: QApplication, seed: int, screens: str) -> None:
    rng = random.Random(seed * 7919 + zlib.crc32(screens.encode()) % 997)
    world = World(rng, SCREEN_SETS[screens])
    layer = make_layer(world)
    reviewing = False
    trail: list[str] = []
    try:
        for _ in range(100):
            op = rng.random()
            trail.append(f"{op:.3f}")
            a = rand_anchor(rng, world.screens)
            if op < 0.22:
                layer.highlight(a, ttl_s=rng.choice([0.03, 0.08, 0.2]))
            elif op < 0.32:
                layer.note(a, rng.choice(["Cheapest: $42", "Open Display", "", "a much longer note " * 6]),
                           ttl_s=rng.choice([0.04, 0.1]))
            elif op < 0.44:
                layer.pin(a, rng.choice(["Open Display", "Night light", ""]), rng.choice([None, 1, 2, 3]))
            elif op < 0.48 and layer.pinned:
                layer.unpin(rng.choice(layer.pinned).id)
            elif op < 0.5:
                layer.clear()
            elif op < 0.54:
                layer.hide_transient()
            elif op < 0.6:
                layer.set_busy(rng.random() < 0.5)
            elif op < 0.64:
                layer.set_suppressed(rng.random() < 0.5)
            elif op < 0.68:
                layer.set_mode(rng.choice(mk.MODES))
            elif op < 0.7:
                layer.set_scale(rng.choice([0.75, 1.0, 1.5, 2.0]))
            elif op < 0.73:
                layer.set_input_active(rng.random() < 0.5)
            elif op < 0.82:
                layer._on_win_event(rng.choice([osc.EVENT_SYSTEM_MOVESIZESTART, osc.EVENT_SYSTEM_MOVESIZEEND,
                                                osc.EVENT_SYSTEM_MINIMIZESTART, osc.EVENT_OBJECT_CLOAKED,
                                                osc.EVENT_SYSTEM_FOREGROUND]), 101)
                world.visible = rng.random() < 0.8
                world.frame_shift = rng.randint(-30, 60)
            elif op < 0.88:
                layer._tick()
            elif op < 0.92:
                reviewing = True
                layer.show_review(a, "Sending", rng.choice([0.1, 0.3]))
            elif op < 0.95 and reviewing:
                reviewing = False
                layer.hide_review()
            pump(qapp, rng.choice([0, 0.004, 0.01, 0.03]))
            assert len(layer.pinned) <= mk.MAX_PINNED
        # ---- wind down: everything off, then nothing may remain
        world.visible = True
        world.chaos = False
        layer.set_mode("smart")
        layer.set_suppressed(False)
        layer.set_busy(False)
        layer.set_input_active(False)
        if reviewing:
            layer.hide_review()
        settle_checks(qapp, layer, expect_pins=True)
        layer.clear()
        settle_checks(qapp, layer)
        assert not layer.review.isVisible() and not layer.review_hl.isVisible()
        assert not layer.review._tick.isActive()
    except AssertionError as exc:
        raise AssertionError(f"{exc} (last ops {trail[-6:]})") from None
    finally:
        layer.close()


def test_close_while_fading_hides_everything(qapp: QApplication) -> None:
    world = World(random.Random(3), SCREEN_SETS["one"])
    layer = make_layer(world)
    a = Anchor(rect=(300, 300, 420, 340), hwnd=101, pid=1010, element_id="e1#1")
    layer.highlight(a)
    layer.note(a, "hello", 1.0)
    layer.pin(a, "Open", 1)
    layer.show_review(a, "Sending", 1.0)
    pump(qapp, 0.01)
    layer.close()
    pump(qapp, 0.1)
    assert not any(w.isVisible() for w in layer._all_windows())
    assert not layer._track.isActive()


def test_a_highlight_that_reappears_during_its_fade_stays(qapp: QApplication) -> None:
    layer = make_layer(World(random.Random(1), SCREEN_SETS["one"]))
    a = Anchor(rect=(300, 300, 420, 340))
    layer.highlight(a, ttl_s=0.02)
    pump(qapp, 0.05)                                   # now fading out
    layer.highlight(a, ttl_s=0.3)
    pump(qapp, 0.2)
    assert layer.hl.isVisible() and layer.hl.reveal > 0.99
    pump(qapp, 0.6)
    assert not layer.hl.isVisible()
    layer.close()


def test_many_highlights_in_a_burst_end_clean(qapp: QApplication) -> None:
    layer = make_layer(World(random.Random(2), SCREEN_SETS["one"]))
    for i in range(40):
        layer.highlight(Anchor(rect=(100 + i * 9, 200, 200 + i * 9, 240)), ttl_s=0.05)
        pump(qapp, 0.003)
    pump(qapp, 0.5)
    assert not layer.hl.isVisible()
    layer.close()


# ------------------------------------------------------------------ the click ring
def test_ring_stays_clear_of_a_highlight_on_the_same_spot(qapp: QApplication) -> None:
    ctl = _controller()
    try:
        a = Anchor(rect=(400, 300, 520, 340), element_id="e1")
        ctl.highlight(a)
        pump(qapp, 0.02)
        ctl.clicked(460, 320)
        pump(qapp, 0.05)
        assert not ctl.click_ring.isVisible(), "the ring repeats the outline"
        ctl.clicked(1200, 700)                          # a bare point elsewhere does get one
        pump(qapp, 0.05)
        assert ctl.click_ring.isVisible()
    finally:
        ctl.close()


def test_ring_stays_clear_when_the_highlight_leads_the_click(qapp: QApplication) -> None:
    """Deliberate speed: the outline appears ~0.4 s before the click; the ring must still not repeat it."""
    ctl = _controller()
    try:
        ctl.highlight(Anchor(rect=(400, 300, 520, 340), element_id="e1"))
        pump(qapp, 0.02)
        t, rect = ctl.marks.last_highlight
        ctl.marks.last_highlight = (t - 0.45, rect)       # the outline came up 0.45 s ago
        ctl.clicked(460, 320)
        pump(qapp, 0.05)
        assert not ctl.click_ring.isVisible()
    finally:
        ctl.close()


def test_ring_restarts_cleanly_when_clicks_come_fast(qapp: QApplication) -> None:
    ring = cl.ClickRing()
    for i in range(12):
        ring.flash_at(QPoint(300 + i * 20, 400))
        pump(qapp, 0.02)
    assert ring.isVisible(), "a restarted ring was hidden by the old animation finishing"
    pump(qapp, cl.RING_MS / 1000 + 0.3)
    assert not ring.isVisible()


def _controller() -> ov.OverlayController:
    return ov.OverlayController(accent="#FF8A4C", position="bottom_center", autohide_s=4,
                                on_command=lambda _t: None, on_stop=lambda: None, on_quit=lambda: None,
                                on_open_logs=lambda: None, idle_handle=False)


# --------------------------------------------------------------------- the send review
def test_review_always_resolves(qapp: QApplication) -> None:
    ctl = _controller()
    rng = random.Random(11)
    a = Anchor(rect=(700, 500, 780, 530))
    try:
        for end in ["timeout", "cancel", "enter", "esc", "abort", "takeover", "zero"] * 2:
            result: list[bool] = []
            seconds = 0.0 if end == "zero" else 0.35
            t = threading.Thread(target=lambda r=result, s=seconds: r.append(ctl.review(a, "Sending", s)),
                                 daemon=True)
            t0 = time.monotonic()
            t.start()
            pump(qapp, rng.choice([0.02, 0.08, 0.15]))
            if end == "cancel":
                ctl.cancel_review()
            elif end == "enter":
                ctl.resolve_confirm(True)
            elif end == "esc":
                ctl.resolve_confirm(False)
            elif end == "abort":
                osc.ABORT_EVENT.set()
            elif end == "takeover":
                osc.TAKEOVER_EVENT.set()
            deadline = time.monotonic() + 1.5
            while t.is_alive() and time.monotonic() < deadline:
                pump(qapp, 0.01)
            osc.ABORT_EVENT.clear()
            osc.TAKEOVER_EVENT.clear()
            assert not t.is_alive(), f"review never resolved ({end})"
            assert time.monotonic() - t0 < 1.2
            assert result == [{"timeout": True, "cancel": False, "enter": True, "esc": False, "abort": False,
                               "takeover": False, "zero": True}[end]], end
            pump(qapp, 0.3)
            assert not ctl.marks.review.isVisible() and not ctl.marks.review_hl.isVisible(), end
            assert not ctl.marks.review._tick.isActive(), end
            assert not ctl.review_pending and (ctl.confirm_flag is None or not ctl.confirm_flag.is_set())
    finally:
        ctl.close()


def test_threads_hammering_the_controller_never_raise(qapp: QApplication, _fast_animations) -> None:  # noqa: ANN001
    ctl = _controller()
    stop = threading.Event()
    screens = SCREEN_SETS["one"]

    def agent(seed: int) -> None:
        rng = random.Random(seed)
        while not stop.is_set():
            a = rand_anchor(rng, screens)
            op = rng.random()
            if op < 0.3:
                ctl.highlight(a)
            elif op < 0.4:
                ctl.note(a, "A few words", 0.1)
            elif op < 0.5:
                ctl.point(a, "Open Display", rng.choice([None, 1, 2]))
            elif op < 0.58:
                ctl.clear_marks()
            elif op < 0.7:
                ctl.clicked(a.point[0], a.point[1])
            elif op < 0.78:
                ctl.marks_shown()
            elif op < 0.84:
                ctl.set_marks_mode(rng.choice(mk.MODES))
            elif op < 0.88:
                ctl.set_text_scale(rng.choice([1.0, 1.5]))
            elif op < 0.92:
                ctl.escape_pressed(rng.random() < 0.5)
            else:
                ctl.state(rng.choice(["thinking", "acting", "observing", "done", "idle"]), {"message": "ok"})
            time.sleep(0.002)

    threads = [threading.Thread(target=agent, args=(s,), daemon=True) for s in range(3)]
    for t in threads:
        t.start()
    pump(qapp, 1.2)
    stop.set()
    for t in threads:
        t.join(2)
    ctl.set_marks_mode("smart")
    ctl.clear_marks()
    pump(qapp, 0.6)
    assert len(ctl.marks_shown()) == 0
    assert not ctl.marks.pinned
    ctl.close()
