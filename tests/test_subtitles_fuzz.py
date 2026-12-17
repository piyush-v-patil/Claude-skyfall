"""The top bar under stress: any order of calls from every producer, on a fake clock.

The bar runs on one timer and explicit deadlines, so these tests can model that timer exactly:
after every call they read what the bar armed and wake it at that moment. After each step they
check the things the user would see as "glitches, freezes, hidden midway": text that is stale or
wrong, a bar left half-faded or stuck forever, windows that resize or wander, timers running at
idle, and a paint that changes state.
"""

from __future__ import annotations

import os
import random
import sys
import time as _time
import types
from typing import Any

import pytest
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import subtitles as sb

SCREEN = QRect(0, 0, 1920, 1080)
SMALL = QRect(0, 0, 640, 360)
WORDS = [
    "open", "spotify", "and", "play", "my", "focus", "playlist", "please", "then", "search", "for", "cheap",
    "flights", "to", "goa", "close", "the", "other", "tabs", "write", "an", "email", "to", "rahul", "about",
    "tomorrow's", "meeting", "turn", "the", "volume", "down", "what", "is", "the", "weather",
]
ODD = [
    "x" * 400, "日本語のテキストをここに入力します", "emoji 🎧🎶 time", "مرحبا بالعالم", "line one\nline two\n\n",
    "  \t ", "", "a", "Done.", "!" * 30,
]
STATUSES = ["Listening", "Thinking", "Working", "Done", "Question", "Problem", "Stopped", "Needs you", ""]
KINDS = {"you", "intent", "reply", "waiting"}


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class Rig:
    """A bar on a fake clock. ``run(dt)`` lets the single timer fire exactly when the bar asked for it."""

    def __init__(self, clock: Clock, area: QRect = SCREEN, monkeypatch: pytest.MonkeyPatch | None = None,
                 dynamic: bool = False) -> None:
        self.clock = clock
        self.screens: list[Any] = []
        self.cursor: Any = None
        if dynamic:
            assert monkeypatch is not None
            for geo in (QRect(0, 0, 1920, 1080), QRect(1920, 0, 1280, 720)):
                self.add_screen(geo)
            self.cursor = self.screens[0]
            monkeypatch.setattr(sb, "screen_for_cursor", lambda: self.cursor)
            monkeypatch.setattr(sb, "QGuiApplication", types.SimpleNamespace(
                screens=lambda: list(self.screens), instance=lambda: None))
        self.bar = sb.SubtitleBar()
        if not dynamic:
            self.bar.screen_rect = area
        self.dynamic = dynamic
        self.area = area
        self.wake: float | None = None
        self.arm()

    def add_screen(self, geo: QRect) -> Any:
        scr = types.SimpleNamespace(geo=geo)
        scr.availableGeometry = lambda scr=scr: scr.geo
        self.screens.append(scr)
        return scr

    def arm(self) -> None:
        t = self.bar._timer
        self.wake = self.clock.t + t.interval() / 1000.0 if t.isActive() else None

    def call(self, name: str, *a: Any, **k: Any) -> None:
        getattr(self.bar, name)(*a, **k)
        self.arm()

    def run(self, dt: float) -> None:
        end = self.clock.t + dt
        guard = 0
        while True:
            guard += 1
            assert guard < 200_000, "the timer keeps firing forever"
            if self.wake is None or self.wake > end:
                self.clock.t = end
                return
            self.clock.t = max(self.clock.t, self.wake)
            self.bar._timer.stop()
            self.bar._service()
            self.arm()


def snapshot(bar: sb.SubtitleBar) -> tuple:
    return (bar.kind, bar.text, bar._box, bar.size().width(), bar.size().height(), bar.x(), bar.y(), bar._reveal,
            bar._target, bar._chunk_at, bar._fade_at, bar._life_at, bar._timer.isActive(), bar.status)


def check(rig: Rig, geom: dict[str, Any]) -> None:
    bar, area = rig.bar, rig.area
    assert bar.isVisible() == bar._live, "window visibility and the bar's own state disagree"
    if not bar._live:
        assert not bar._timer.isActive(), "a timer is running while nothing is shown"
        assert bar._chunk_at is None and bar._fade_at is None and bar._life_at is None
        assert bar.kind == "" and bar.text == "" and not bar._chunks and bar._reveal == 0.0
        geom.clear()
        return
    assert bar.kind in KINDS and bar.text, "showing nothing"
    assert bar._target in (0.0, 1.0) and 0.0 <= bar._reveal <= 1.0
    animating = bar._reveal != bar._target
    due = [x for x in (bar._chunk_at, bar._fade_at, bar._life_at) if x is not None]
    assert animating or due, "frozen: showing, but nothing will ever change it"
    assert bar._timer.isActive(), "something is due but no timer is armed"
    if not animating:
        assert bar._reveal in (0.0, 1.0), "stuck half-faded"
    assert bar._life_at is not None or bar._target == 0.0, "no fail-safe on something shown"
    # the window itself never resizes or moves while one appearance lasts (unless told to)
    key = (bar.scale, bar._offset(), bar._area)
    if geom.get("key") != key:
        geom.clear()
        geom["key"] = key
    size = (bar.width(), bar.height())
    pos = (bar.x(), bar.y())
    if "size" in geom:
        assert geom["size"] == size, "the window was resized while shown"
        assert geom["pos"] == pos, "the window moved while shown"
    geom["size"], geom["pos"] = size, pos
    inner = QRect(bar.x() + sb.MARGIN, bar.y() + sb.MARGIN, bar.width() - 2 * sb.MARGIN, bar.height() - 2 * sb.MARGIN)
    if bar.screen_rect is None:
        assert bar._area is not None, "shown without a screen"
        area = bar._area
        if rig.screens:
            assert any(s.availableGeometry() == bar._area for s in rig.screens) or not rig.screens, \
                "the bar is on a screen that no longer exists"
    clamp = area.adjusted(-1, -1, 1, 1)
    assert clamp.contains(inner) or inner.width() > area.width() or inner.height() > area.height(), \
        f"the bar is off its screen: {inner} not in {area}"
    # the drawn box only grows while the kind of text stays the same
    box = bar._box
    if box is not None:
        cap = bar._max_text_w() + 2 * sb.PAD_X + 18
        assert box[0] <= cap + 1 and box[1] <= bar.height()
        prev = geom.get("box")
        if prev is not None and prev[2] == bar._box_kind and prev[3] == key:
            assert box[0] >= prev[0] and box[1] >= prev[1], "the box shrank while shown"
        geom["box"] = (box[0], box[1], bar._box_kind, key)
    assert bar._chunks == [] or bar.kind == "reply", "queued reply pieces behind text that isn't a reply"
    if bar.kind == "intent":
        layout, tops, _ = bar._lines()
        assert len(tops) == 1, "the one-line intent wrapped, which would hide its beginning"
        assert box is None or max(layout.lineAt(0).naturalTextWidth(), 0) <= box[0] - 2 * sb.PAD_X - 18 + 0.5, \
            "the intent is wider than its box"
        shown = layout.text()
        if shown.startswith("\u2026"):
            words = shown[1:].split()
            assert words and bar.text.split()[-len(words):] == words, "the elision cut through a word"


class Producer:
    """Everything that talks to the bar, with the content it should be showing."""

    def __init__(self, rig: Rig, rng: random.Random) -> None:
        self.rig, self.rng = rig, rng
        self.caption: list[str] = []
        self.intent = ""
        self.expect: tuple[str, str] | None = None     # (kind, text) the bar must show right after a content call
        self.reply_pieces: list[str] = []

    def content_ok(self) -> None:
        bar = self.rig.bar
        if self.expect is None or not bar._live or bar._target == 0.0:
            return
        kind, text = self.expect
        if kind == "reply":
            assert bar.kind == "reply" and bar.text in self.reply_pieces, f"stale or foreign reply text {bar.text!r}"
            assert self.reply_pieces.index(bar.text) >= self.last_piece, "reply pieces went backwards"
            self.last_piece = self.reply_pieces.index(bar.text)
        else:
            assert (bar.kind, bar.text) == (kind, text), f"stale text: {(bar.kind, bar.text)!r} != {(kind, text)!r}"

    last_piece = 0

    def text(self, n: int) -> str:
        return " ".join(self.rng.choice(WORDS) for _ in range(n))

    def step(self) -> str:
        rng, bar = self.rng, self.rig.bar
        op = rng.choices(
            ["caption", "caption_clear", "intent", "reply", "odd", "waiting", "fade", "clear", "status",
             "suppress", "offset", "scale", "screens", "idle"],
            weights=[18, 2, 18, 8, 5, 4, 5, 3, 12, 2, 2, 1, 2, 12])[0]
        r = self.rig
        if op == "caption":
            if not self.caption or rng.random() < 0.15:
                self.caption = []
            if self.caption and rng.random() < 0.25:
                self.caption[-1] = rng.choice(WORDS)                       # the newest word is re-heard
            for _ in range(rng.randint(0, 3)):
                self.caption.append(rng.choice(WORDS))
            text = " ".join(self.caption)
            r.call("show_user", text)
            self.expect = ("you", " ".join(text.split())) if text.split() and not bar._suppressed else None
        elif op == "caption_clear":
            r.call("show_user", "")
            self.expect = None
        elif op == "intent":
            if rng.random() < 0.3:
                self.intent = ""
            delta = self.text(rng.randint(1, 3)) + " "
            r.call("append_intent", delta) if rng.random() < 0.8 else r.call("show_intent", self.intent + delta)
            self.intent = (self.intent + delta)[-240:]
            line = " ".join(bar._intent_raw.split())
            self.expect = ("intent", line) if line and not bar._suppressed else None
        elif op in ("reply", "odd"):
            msg = rng.choice(ODD) if op == "odd" else self.text(rng.choice([3, 8, 20, 45, 120]))
            if rng.random() < 0.4:
                msg += ". " + self.text(rng.randint(3, 40)) + "."
            hold = rng.random() < 0.1
            r.call("show_reply", msg, hold=hold)
            pieces = sb.reply_chunks(msg, bar._fits) if msg.strip() else []
            if pieces and not bar._suppressed:
                self.reply_pieces, self.last_piece = pieces, 0
                self.expect = ("reply", "")
            else:
                self.expect = None
        elif op == "waiting":
            r.call("show_waiting", rng.choice([0, 0.5, 3, 10]))
            self.expect = None if bar._suppressed or bar.kind == "reply" else (bar.kind, bar.text)
        elif op == "fade":
            r.call("fade_out", rng.choice([0, 0, 50, 400, 3000]))
            self.expect = None
        elif op == "clear":
            r.call("clear")
            self.expect = None
        elif op == "status":
            r.call("set_status", rng.choice(STATUSES))
        elif op == "suppress":
            r.call("set_suppressed", rng.random() < 0.5)
            self.expect = None
        elif op == "offset":
            val = rng.choice([0, 78, 140, 400, lambda: 90])
            r.call("set_top_offset", val)
        elif op == "scale":
            bar.scale = rng.choice([1.0, 1.25, 1.5, 2.0, 0.75])
            r.arm()
        elif op == "screens":
            if r.dynamic:
                how = rng.choice(["cursor", "remove", "add", "resize"])
                if how == "cursor":
                    r.cursor = rng.choice(r.screens)               # only matters for the next appearance
                elif how == "remove" and len(r.screens) > 1:
                    gone = rng.choice(r.screens)
                    r.screens.remove(gone)
                    if r.cursor is gone:
                        r.cursor = r.screens[0]
                    bar._screens_changed()
                elif how == "add" and len(r.screens) < 3:
                    r.add_screen(QRect(3200, 0, 1600, 900))
                    bar._screens_changed()
                elif how == "resize":
                    scr = rng.choice(r.screens)
                    scr.geo = QRect(scr.geo.x(), scr.geo.y(), rng.choice([1280, 1920, 800]), rng.choice([720, 1080]))
                    bar._screens_changed()
                r.arm()
        elif op == "idle":
            dt = rng.choice([0.001, 0.016, 0.05, 0.2, 0.6, 1.5, 3.0, 8.0])
            r.run(dt)
        self.content_ok()
        return op


SEEDS = int(os.environ.get("SUBTITLE_FUZZ_SEEDS", "40"))
STEPS = int(os.environ.get("SUBTITLE_FUZZ_STEPS", "160"))


@pytest.mark.parametrize("seed", range(SEEDS))
def test_random_sequences_never_break_the_bar(qapp: QApplication, monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rng = random.Random(seed)
    area = rng.choice([SCREEN, SCREEN, SMALL])
    rig = Rig(clock, area, monkeypatch, dynamic=seed % 3 == 0)
    prod = Producer(rig, rng)
    geom: dict[str, Any] = {}
    for i in range(STEPS):
        op = prod.step()
        check(rig, geom)
        if i % 9 == 0 and rig.bar._live:
            before = snapshot(rig.bar)
            rig.bar.grab()                                              # painting must change nothing
            assert snapshot(rig.bar) == before, f"painting changed the bar's state (after {op})"
    # whatever happened, it all ends: nothing stays on screen or keeps a timer running
    rig.run(600.0)
    check(rig, geom)
    assert not rig.bar._live, "still on screen ten minutes later"
    assert not rig.bar._timer.isActive()


def test_every_kind_of_text_goes_away_by_itself(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    for call, args, limit in [("show_user", ("hello there",), 40.0), ("show_intent", ("opening spotify",), 200.0),
                              ("show_reply", ("Done. It took two minutes.",), 10.0),
                              ("show_reply", (" ".join(["A reasonably long sentence goes here."] * 30),), 120.0),
                              ("show_waiting", (10,), 20.0)]:
        rig = Rig(clock)
        rig.call(call, *args)
        assert rig.bar.isVisible()
        rig.run(limit)
        assert not rig.bar.isVisible() and not rig.bar._timer.isActive(), f"{call} never went away"
    held = Rig(clock)
    held.call("show_reply", "Stay until cleared.", hold=True)
    held.run(100.0)
    assert held.bar.isVisible()                       # held replies stay... for a while
    held.run(30.0)
    assert not held.bar.isVisible() and held.bar.expired == 1       # ...but never forever


def test_a_normal_reply_is_read_piece_by_piece_and_never_needs_the_fail_safe(
        qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    text = " ".join(f"Sentence number {i} says something worth reading out loud." for i in range(6))
    rig.call("show_reply", text)
    seen = [rig.bar.text]
    for _ in range(4000):
        rig.run(0.05)
        if rig.bar._live and rig.bar.text != seen[-1] and rig.bar._target == 1.0:
            seen.append(rig.bar.text)
        if not rig.bar._live:
            break
    assert not rig.bar._live and rig.bar.expired == 0
    pieces = sb.reply_chunks(text, rig.bar._fits)
    assert len(pieces) >= 2 and seen == pieces                         # every piece once, in order
    assert pieces[-1] != sb.TRUNCATED_NOTE                             # a normal reply is not cut


# ---------------------------------------------------------------- the specific freezes found by probing
def test_an_empty_caption_in_the_middle_of_a_reply_changes_nothing(
        qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    rig.call("show_reply", " ".join(["This is a fairly long sentence that needs a few lines to read."] * 6))
    first = rig.bar.text
    rig.run(0.3)
    rig.call("show_user", "")                          # used to cancel the pacing and strand the first piece
    rig.call("show_user", "   ")
    assert rig.bar.kind == "reply" and rig.bar.text == first and rig.bar._chunks
    rig.run(120.0)
    assert not rig.bar.isVisible()


def test_waiting_cue_goes_when_skyfall_gets_busy_again(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    rig.call("show_waiting", 10)
    rig.run(0.5)
    rig.call("set_status", "Listening")
    assert rig.bar.kind == "waiting"                   # still the same state: stays
    rig.call("set_status", "Working")                  # it used to sit under "WORKING" and vanish mid-task
    rig.run(0.5)
    assert not rig.bar.isVisible()


def test_new_text_during_a_fade_out_brings_the_bar_back_cleanly(
        qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    for into in (0.0, 0.05, 0.13, 0.2, 0.2599, 0.26, 0.2601):
        rig = Rig(clock)
        rig.call("show_intent", "Opening Spotify")
        rig.run(1.0)
        rig.call("fade_out")
        rig.run(into)
        rig.call("show_user", "play my focus playlist")
        assert rig.bar.isVisible() and rig.bar.text == "play my focus playlist", f"lost the new text ({into})"
        rig.run(1.0)
        assert rig.bar.isVisible() and rig.bar._reveal == 1.0 and rig.bar.text == "play my focus playlist"


def test_late_fade_timers_of_an_old_message_do_not_hide_a_new_one(
        qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    rig.call("show_reply", "First answer.")
    rig.run(1.0)                                       # its linger-fade is armed
    rig.call("show_user", "and now I am talking again")
    rig.run(1.0)
    assert rig.bar.isVisible() and rig.bar.kind == "you" and rig.bar._reveal == 1.0
    rig.call("fade_out", 3000)
    rig.call("show_intent", "Working on it")
    rig.run(5.0)
    assert rig.bar.isVisible() and rig.bar.kind == "intent"


def test_status_changes_do_not_resize_or_replace_the_window(
        qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    rig.call("show_intent", "hi")
    calls: list[Any] = []
    real_resize, real_move = rig.bar.resize, rig.bar.move
    rig.bar.resize = lambda *a: (calls.append(("resize", a)), real_resize(*a))[1]       # type: ignore[method-assign]
    rig.bar.move = lambda *a: (calls.append(("move", a)), real_move(*a))[1]             # type: ignore[method-assign]
    for s in ["Thinking", "Working", "Done", "", "Working"]:
        rig.call("set_status", s)
    assert calls == []


def test_suppressed_bar_stays_hidden_and_recovers(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    rig.call("show_intent", "Working")
    rig.call("set_suppressed", True)
    assert not rig.bar.isVisible() and not rig.bar._timer.isActive()
    for call, arg in [("show_user", "hi there"), ("show_intent", "x"), ("show_reply", "Done."), ("show_waiting", 5)]:
        rig.call(call, arg)
        assert not rig.bar.isVisible()
    rig.call("set_suppressed", False)
    rig.call("show_reply", "Back again.")
    assert rig.bar.isVisible() and rig.bar.text == "Back again."


def test_a_hide_from_outside_does_not_leave_it_running(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    rig.call("show_reply", " ".join(["A sentence that needs pacing across pieces."] * 20))
    rig.bar.hide()                                     # e.g. the window system took it away
    rig.arm()
    assert not rig.bar._live and not rig.bar._timer.isActive() and rig.bar.text == ""
    rig.call("show_user", "fresh start")
    assert rig.bar.isVisible() and rig.bar.text == "fresh start"


# ---------------------------------------------------------------- screens and the capsule
def test_bar_follows_a_monitor_that_goes_away(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    left = types.SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 1600, 900))
    right = types.SimpleNamespace(availableGeometry=lambda: QRect(1600, 0, 1920, 1080))
    screens = [left, right]
    monkeypatch.setattr(sb, "screen_for_cursor", lambda: right)
    monkeypatch.setattr(sb, "QGuiApplication", types.SimpleNamespace(screens=lambda: list(screens),
                                                                     instance=lambda: None))
    bar = sb.SubtitleBar()
    bar.show_intent("Opening Spotify")
    assert bar.x() >= 1600 - sb.MARGIN
    screens.remove(right)                              # the monitor is unplugged while the bar is up
    bar._screens_changed()
    assert bar.isVisible() and bar.x() + sb.MARGIN >= 0 and bar.x() + bar.width() <= 1600 + sb.MARGIN
    bar.show_intent("Opening Spotify and then some more words")
    assert bar.x() + bar.width() <= 1600 + sb.MARGIN


def test_bar_sits_below_the_capsule_wherever_it_is(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    capsule = {"h": 78}
    rig.call("set_top_offset", lambda: capsule["h"])
    rig.call("show_intent", "Working")
    y1 = rig.bar.y()
    capsule["h"] = 190                                 # the capsule grew (its step list)
    rig.call("reposition")
    assert rig.bar.y() == y1 + 112
    rig.call("set_top_offset", lambda: 1 / 0)          # a broken callback can't take the bar down
    rig.call("show_intent", "Still fine")
    assert rig.bar.isVisible()


def test_bar_stays_inside_a_small_screen(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    for area in (QRect(0, 0, 320, 200), QRect(0, 0, 800, 600), QRect(-1920, 0, 1920, 1080)):
        rig = Rig(clock, area)
        rig.call("set_top_offset", 500)
        rig.call("show_reply", "word " * 80)
        inner = QRect(rig.bar.x() + sb.MARGIN, rig.bar.y() + sb.MARGIN, rig.bar.width() - 2 * sb.MARGIN,
                      rig.bar.height() - 2 * sb.MARGIN)
        assert area.adjusted(-1, -1, 1, 1).contains(inner) or inner.width() > area.width() or \
            inner.height() > area.height(), (area, inner)


# ---------------------------------------------------------------- the real timer, in real time
def test_real_timers_reach_the_same_end(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sb, "FADE_IN_MS", 20)
    monkeypatch.setattr(sb, "FADE_OUT_MS", 20)
    monkeypatch.setattr(sb, "MIN_CHUNK_S", 0.04)
    monkeypatch.setattr(sb, "LINGER_S", 0.05)
    monkeypatch.setattr(sb, "READ_CPS", 5000.0)
    bar = sb.SubtitleBar()
    bar.screen_rect = SCREEN
    bar.show_reply(" ".join(["Piece of a long reply that needs three lines or more to fit here."] * 6))
    shown = {bar.text}
    end = _time.time() + 4
    while bar.isVisible() and _time.time() < end:
        qapp.processEvents()
        shown.add(bar.text)
        _time.sleep(0.002)
    assert not bar.isVisible() and not bar._timer.isActive()
    assert len(shown - {""}) >= 2


def test_intent_is_elided_between_words_and_stays_on_one_line(qapp: QApplication) -> None:
    rng = random.Random(7)
    for scale in (0.75, 1.0, 1.25, 1.5, 2.0):
        bar = sb.SubtitleBar()
        bar.screen_rect = QRect(0, 0, rng.choice([1920, 1366, 800]), 1080)
        bar.scale = scale
        for _ in range(120):
            text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 50)))
            bar.show_intent(text)
            layout, tops, _ = bar._lines()
            assert len(tops) == 1
            shown = layout.text()
            if shown.startswith("\u2026"):
                kept = shown[1:].split()
                assert kept and " ".join(text.split()).endswith(" ".join(kept))
                assert text.split()[-len(kept):] == kept
            assert layout.lineAt(0).naturalTextWidth() <= bar.box_size()[0] - 2 * sb.PAD_X - 18 + 0.5


def test_one_enormous_word_still_fits_one_line(qapp: QApplication) -> None:
    bar = sb.SubtitleBar()
    bar.screen_rect = SCREEN
    bar.show_intent("see " + "x" * 400)
    layout, tops, _ = bar._lines()
    assert len(tops) == 1 and layout.text().strip()


def test_set_top_offset_follows_the_capsule_without_resizing(
        qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    rig.call("show_intent", "Working on it")
    size, y0 = rig.bar.size(), rig.bar.y()
    calls: list[Any] = []
    real_resize, real_move = rig.bar.resize, rig.bar.move
    rig.bar.resize = lambda *a: (calls.append("resize"), real_resize(*a))[1]    # type: ignore[method-assign]
    rig.bar.move = lambda *a: (calls.append("move"), real_move(*a))[1]          # type: ignore[method-assign]
    for px in (78, 90, 104, 120, 120, 120, 150):                  # the capsule animating its height
        rig.call("set_top_offset", px)
    assert rig.bar.size() == size and "resize" not in calls
    assert rig.bar.y() == y0 + (150 - 0) and calls.count("move") == 5   # unchanged values don't move it again
    assert rig.bar.top_offset == 150                              # the attribute still reads back
    rig.bar.top_offset = 78                                       # ...and still assigns
    assert rig.bar.y() == y0 + 78


def test_a_service_tick_right_after_showing_never_hides_the_bar(
        qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    rig.call("show_user", "hello")
    for dt in (0.0, 0.001, 0.002, 0.003):               # the fade-in has barely started: reveal is ~0
        clock.t += dt
        rig.bar._service()
        assert rig.bar.isVisible() and rig.bar.text == "hello", f"hidden {dt * 1000:.0f} ms into its own fade-in"
    rig.bar._after_anim()                                # even a stray call for "faded out" must not hide a fade-in
    assert rig.bar.isVisible()


def test_a_long_reply_is_cut_to_a_reading_budget_and_points_to_the_tray(
        qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    text = " ".join(f"Sentence number {i} says something worth reading out loud." for i in range(80))
    pieces = sb.reply_chunks(text, rig.bar._fits)
    assert pieces[-1] == sb.TRUNCATED_NOTE and pieces[-2].endswith("\u2026")
    assert sum(sb.piece_seconds(p) for p in pieces[:-1]) <= sb.MAX_READ_S + 1e-6
    rig.call("show_reply", text)
    rig.run(sb.MAX_READ_S + 12.0)
    assert not rig.bar.isVisible()                        # gone well within a minute, with nothing to click
    short = "Done. Opened Notepad."
    assert sb.reply_chunks(short, rig.bar._fits) == [short]   # a short reply is untouched


def test_the_bar_shows_the_same_cleaned_text_the_voice_reads(
        qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sb, "_now", clock)
    rig = Rig(clock)
    rig.call("show_reply", "**Bold** and `code`, see [docs](http://x.y/z) or https://a.b/c\n- one\n- two")
    shown = rig.bar.text
    assert not any(tok in shown for tok in ("**", "`", "](", "http", "- "))
    assert "Bold and code" in shown and "docs" in shown
    assert sb.display_text("## Title\nbody") == "Title. body."
