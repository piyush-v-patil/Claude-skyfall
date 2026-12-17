"""Settling, no-effect judgement and the stuck tracker, plus a measurement of the adaptive wait against the
fixed one (perception.Perception.wait_for_settle with its constant settings)."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import perception
import settle as st
from config import SkyfallConfig
from perception import CapturedFrame, CpuOps, Perception


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds * 1000.0


class Screen:
    """A screen whose frames change at the given times (ms after the action): each event is a new picture."""

    def __init__(self, clock: Clock, events: list[float]) -> None:
        self.clock, self.events = clock, events

    def seq(self) -> int:
        return sum(1 for e in self.events if e <= self.clock.t)

    def frame(self) -> np.ndarray:
        return np.full((8, 8, 3), (self.seq() * 90) % 256, np.uint8)

    def latest(self) -> tuple[int, np.ndarray]:
        return self.seq(), self.frame()


def _new(events: list[float], profile: st.SettleProfile) -> tuple[st.Settled, Screen, Clock]:
    clock = Clock()
    screen = Screen(clock, events)
    ops = CpuOps(1)
    done = st.wait_until_still(screen, profile, diff=ops.diff, clock=clock.now, sleep=clock.sleep,
                               baseline=screen.latest())
    return done, screen, clock


def _old(events: list[float], monkeypatch: pytest.MonkeyPatch) -> tuple[float, bool, Screen]:
    clock = Clock()
    screen = Screen(clock, events)
    p = Perception.__new__(Perception)
    p.cfg = SkyfallConfig(USE_GPU=False)
    p.ops = CpuOps(1)
    mon = SimpleNamespace(rect=None)
    p.grabber = SimpleNamespace(
        latest_for=lambda _m, _t: CapturedFrame(screen.seq(), clock.t, screen.frame(), mon, "x"))
    monkeypatch.setattr(perception.time, "sleep", clock.sleep)
    monkeypatch.setattr(perception, "now_ms", clock.now)
    base = CapturedFrame(0, 0.0, screen.frame(), mon, "x")
    frame, _ = p.wait_for_settle(mon, 0.0, base, lambda: False)
    assert frame is not None
    return clock.t, frame.seq == len(events), screen


# ------------------------------------------------------------------ measurement
SCENARIOS: list[tuple[str, str, list[float]]] = [
    ("click: a menu opens at once", "click", [30.0]),
    ("click: nothing happens", "click", []),
    ("click: a 120 ms animation", "click", [40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0]),
    ("type: text appears", "type", [15.0]),
    ("Enter: a page that pauses while loading", "type_submit", [100.0, 300.0]),
    ("open app: content paints in three steps", "open_app", [150.0, 330.0, 450.0]),
]


def test_adaptive_waits_see_the_end_of_slow_actions_and_cost_little_on_quick_ones(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    rows = []
    for name, kind, events in SCENARIOS:
        old_ms, old_complete, _ = _old(events, monkeypatch)
        done, _screen, _clock = _new(events, st.PROFILES[kind])
        complete = (done.frame[0] if done.frame else -1) == len(events)
        rows.append((name, old_ms, old_complete, done.elapsed_ms, complete))
    with capsys.disabled():
        print("\n  scenario                                  fixed ms  complete   adaptive ms  complete")
        for name, o, oc, n, nc in rows:
            print(f"  {name:42s} {o:8.0f}  {oc!s:8s} {n:11.0f}  {nc}")
    by = {r[0]: r for r in rows}
    assert all(r[4] for r in rows)                                          # adaptive always sees the end
    quick = by["click: a menu opens at once"]
    assert quick[3] <= quick[1] + 40                                        # a quick click costs no more
    assert by["click: nothing happens"][3] < by["click: nothing happens"][1]  # and nothing waits less
    assert by["type: text appears"][3] <= by["type: text appears"][1] + 5
    slow = by["Enter: a page that pauses while loading"]
    assert not slow[2] and slow[4]                                           # fixed waits miss the 2nd paint
    assert not by["open app: content paints in three steps"][2]             # ... and the app's content


# ------------------------------------------------------------------ settle details
def test_a_spinner_or_caret_below_the_threshold_is_not_waited_for() -> None:
    clock = Clock()

    class Blinker(Screen):
        def frame(self) -> np.ndarray:
            f = np.zeros((100, 100, 3), np.uint8)
            f[0:2, 0:2] = 255 if self.seq() % 2 else 0       # a 2x2 caret: mean change far under the threshold
            return f

    screen = Blinker(clock, [float(t) for t in range(10, 2000, 20)])
    done = st.wait_until_still(screen, st.PROFILES["click"], diff=CpuOps(1).diff, clock=clock.now,
                               sleep=clock.sleep, baseline=screen.latest())
    assert done.settled and done.elapsed_ms < 300


def test_the_cap_ends_a_screen_that_never_stops() -> None:
    done, _s, _c = _new([float(t) for t in range(10, 5000, 20)], st.PROFILES["click"])
    assert not done.settled and done.moved and done.elapsed_ms <= st.PROFILES["click"].cap_ms + 40


def test_abort_returns_at_once() -> None:
    clock = Clock()
    screen = Screen(clock, [])
    done = st.wait_until_still(screen, st.PROFILES["open_app"], diff=CpuOps(1).diff, clock=clock.now,
                               sleep=clock.sleep, should_abort=lambda: True)
    assert not done.settled and done.elapsed_ms == 0


def test_profiles_by_kind() -> None:
    assert st.profile_for("click") == st.PROFILES["click"]
    assert st.profile_for("type", text="hello") == st.PROFILES["type"]
    assert st.profile_for("type", text="hello\n") == st.PROFILES["type_submit"]
    assert st.profile_for("hotkey", ["ctrl", "l"]) == st.PROFILES["hotkey"]
    assert st.profile_for("hotkey", ["Enter"]) == st.PROFILES["hotkey_enter"]
    assert st.profile_for("hotkey", ["alt", "tab"]) == st.PROFILES["hotkey_switch"]
    assert st.profile_for("nonsense") == st.DEFAULT_PROFILE
    slow = st.slower(st.PROFILES["click"], st.PROFILES["open_app"])
    assert slow == st.PROFILES["open_app"]


# ------------------------------------------------------------ no-effect judgement
def _screen(w: int = 640, h: int = 360) -> np.ndarray:
    rng = np.random.default_rng(3)
    base = np.full((h, w, 3), 235, np.uint8)
    base[::7] = 200                                   # some texture
    return base + rng.integers(0, 2, (h, w, 3), dtype=np.uint8)


def test_identical_frames_are_no_effect_and_any_real_change_is_an_effect() -> None:
    a = _screen()
    assert not st.step_effect(a, a.copy(), roi=(100, 100, 160, 124)).changed
    menu = a.copy()
    menu[120:260, 100:260] = 30                       # a menu opens under the click
    assert st.step_effect(a, menu, roi=(100, 100, 160, 124)).changed


def test_a_small_checkbox_toggle_counts_even_though_the_screen_average_barely_moves() -> None:
    a = _screen(1920, 1080)
    b = a.copy()
    b[505:519, 905:919] = 20                          # a 14x14 box filled in (inside one screen tile)
    eff = st.step_effect(a, b, roi=(905, 505, 919, 519))
    assert eff.changed and eff.roi_share > st.ROI_MIN_SHARE
    assert not st.step_effect(a, a.copy(), roi=(905, 505, 919, 519)).changed
    # Without the box (a click we know nothing about) the same tiny change is below the global bar.
    assert not st.step_effect(a, b).changed


def test_a_clock_tick_in_a_corner_is_not_an_effect_but_a_video_is() -> None:
    a = _screen()
    tick = a.copy()
    tick[345:355, 600:630] = 0                        # the taskbar clock: about one tile
    assert not st.step_effect(a, tick, roi=(100, 100, 160, 124)).changed
    video = a.copy()
    video[40:200, 40:300] = 90
    assert st.step_effect(a, video, roi=(100, 100, 160, 124)).changed


def test_a_foreground_change_or_a_different_resolution_is_an_effect() -> None:
    a = _screen()
    assert st.step_effect(a, a.copy(), foreground_changed=True).changed
    assert st.step_effect(a, _screen(320, 180)).changed


def test_what_is_judged() -> None:
    assert st.judged_kind("click", None, None, "Button") == "click"
    assert st.judged_kind("click", None, None, "Edit") is None            # focus-only: caret may be off
    assert st.judged_kind("double_click", None, None, "") == "click"
    assert st.judged_kind("hotkey", ["Enter"], None) == "submit"
    assert st.judged_kind("hotkey", ["ctrl", "c"], None) is None
    assert st.judged_kind("type", None, "hello") == "type"
    assert st.judged_kind("type", None, "  ") is None
    assert st.judged_kind("scroll", None, None) == "scroll"
    assert st.judged_kind("move", None, None) is None and st.judged_kind("wait", None, None) is None


def test_action_keys_ignore_element_ids_but_not_names() -> None:
    assert st.action_key("click", "Send", (10, 10), None) == st.action_key("click", " send ", (900, 9), None)
    assert st.action_key("click", "", (10, 10), None) == st.action_key("click", "", (20, 20), None)
    assert st.action_key("click", "", (10, 10), None) != st.action_key("click", "", (400, 10), None)
    assert st.action_key("type", "", None, "Hello  world") == st.action_key("type", "", None, "hello world")


def test_stuck_tracker_warns_escalates_then_stops_and_resets_on_progress() -> None:
    t = st.StuckTracker()
    k = ("click", "send")
    assert [t.record(k, False).level for _ in range(4)] == [0, 1, 2, 3]
    assert t.record(("click", "other"), False).level == 0                 # a different action starts over
    assert t.record(("click", "other"), False).level == 1
    assert t.record(("click", "other"), True).level == 0                  # progress clears everything
    assert t.record(("click", "other"), False).count == 1


def test_notes_read_naturally() -> None:
    assert st.describe("click", "Send") == "click on “Send”"
    assert st.describe("submit", "") == "Enter"
    assert "end" in st.describe("scroll", "")
