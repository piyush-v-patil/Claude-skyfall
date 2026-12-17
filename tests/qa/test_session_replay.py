"""Whole-session QA for the overlay.

Two kinds of test live here:

* **Guards** (plain tests): they pass today and keep passing: every timeline ends back at rest, nothing is left
  half-faded or animating, no exception escapes a slot, the fake clock matches real Qt animation behaviour.
* **Known bugs** (``xfail``): each one reproduces a real defect found by replaying whole sessions. They are
  not strict, so fixing a bug turns its test into an XPASS (remove the marker then).

Run only these with ``QT_QPA_PLATFORM=offscreen python -m pytest tests/qa -q`` and see the module
docstring of ``session_replay.py`` for the command-line report.
"""

from __future__ import annotations

import itertools
import os
import sys
import types
from typing import Any

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import agent_flow as af
import session_replay as sr

pytestmark = pytest.mark.skipif(os.environ.get("QT_QPA_PLATFORM") != "offscreen" and sys.platform != "win32",
                                reason="the overlay replay runs on Qt's offscreen platform")

DEFAULT = sr.LAYOUTS[0]                 # bottom_center, split, smart marks
TOP = sr.LAYOUTS[1]                     # top_center
CAPSULE = sr.LAYOUTS[3]                 # everything in the capsule (no top bar)

# Rules that must hold for every timeline in every layout, today.
STRICT = {"NOT_BACK_TO_REST", "TIMERS_AT_REST", "ANIMS_AT_REST", "STUCK_HALF_FADED", "INVISIBLE_BUT_SHOWN",
          "BAR_OFF_SCREEN", "BAR_STILL_VISIBLE", "MARK_STILL_VISIBLE", "REPLY_TRUNCATED", "EXCEPTION",
          "SLOT_EXCEPTION"}


@pytest.fixture(scope="module", autouse=True)
def _qapp() -> None:
    sr.qapp()


def _bad(rig: sr.Rig, rules: set[str]) -> list[str]:
    return sorted({str(v) for v in rig.violations if v.rule in rules})


# =============================================================================
# Guards
# =============================================================================
def test_fake_animation_matches_real_qt() -> None:
    """The harness is only worth anything if its fake animation behaves like QVariantAnimation did when measured."""
    from PySide6.QtCore import QEasingCurve, QVariantAnimation

    with sr.fake_time() as clock:
        a = sr.FakeAnim()
        events: list[Any] = []
        a.valueChanged.connect(lambda v: events.append(round(float(v), 2)))
        a.finished.connect(lambda: events.append("fin"))
        a.setDuration(200)
        a.setEasingCurve(QEasingCurve.Type.Linear)
        a.setStartValue(0.0)
        a.setEndValue(1.0)
        a.start()
        assert events == [0.0] and a.state() == QVariantAnimation.State.Running      # start emits the start value
        clock.advance(0.1)
        a.stop()
        n = len(events)
        clock.advance(0.5)
        assert len(events) == n and "fin" not in events                              # stop() emits nothing
        a.setStartValue(0.4)
        a.setEndValue(0.0)
        a.start()
        a.start()                                                                    # start() while running: no-op
        clock.advance(0.5)
        assert events[-2:] == [0.0, "fin"]                                           # final value, then finished


def test_clock_is_deterministic_and_timers_fire_in_order() -> None:
    with sr.fake_time() as clock:
        t1, t2 = sr.FakeTimer(), sr.FakeTimer()
        fired: list[str] = []
        t1.setSingleShot(True)
        t2.setSingleShot(True)
        t1.timeout.connect(lambda: fired.append("t1"))
        t2.timeout.connect(lambda: fired.append("t2"))
        t2.start(200)
        t1.start(100)
        clock.advance(0.25)
        assert fired == ["t1", "t2"] and not t1.isActive() and not t2.isActive()


@pytest.mark.parametrize("name", list(sr.TIMELINES))
@pytest.mark.parametrize("layout", sr.LAYOUTS, ids=sr.layout_id)
def test_timelines_end_at_rest_with_nothing_stuck(name: str, layout: dict[str, Any]) -> None:
    rig = sr.run_timeline(name, layout)
    assert _bad(rig, STRICT) == []
    assert rig.snaps, "the timeline recorded nothing"


@pytest.mark.parametrize("name", list(af.AGENT_SESSIONS))
@pytest.mark.parametrize("layout", [DEFAULT, TOP], ids=sr.layout_id)
def test_real_agent_sessions_end_at_rest(name: str, layout: dict[str, Any]) -> None:
    rig = af.run_agent_session(name, layout)
    assert _bad(rig, STRICT) == []


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("layout", [sr.LAYOUTS[0], sr.LAYOUTS[1], sr.LAYOUTS[6]], ids=sr.layout_id)
def test_random_event_sequences_always_return_to_rest(seed: int, layout: dict[str, Any]) -> None:
    rig = sr.fuzz_once(seed, layout)
    assert _bad(rig, STRICT) == [], f"events: {rig.fuzz_log}"          # type: ignore[attr-defined]


STATES = ["thinking", "acting", "observing", "done", "question", "error", "stopped", "refusal", "impossible",
          "listening", "transcribing", "idle", "ready"]


@pytest.mark.parametrize("a", STATES)
def test_every_state_reaches_every_other_and_settles(a: str) -> None:
    for b in STATES:
        if b == "ready":
            continue                       # the startup pill never leaves: BUG-13 below
        rig = sr.run_transition(a, b)
        bad = [str(v) for v in rig.violations if v.rule in STRICT - {"BAR_STILL_VISIBLE"}]
        assert bad == [], f"{a} -> {b}: {bad}"


def test_the_whole_reply_reaches_the_top_bar_in_order() -> None:
    rig = sr.run_timeline("long_reply", DEFAULT)
    shown = " ".join(rig.bar_texts)
    positions = [shown.find(w) for w in ("design review", "dentist", "quarterly")]
    assert all(p >= 0 for p in positions) and positions == sorted(positions)


# =============================================================================
# Known bugs
# =============================================================================
def _dup_rules(rig: sr.Rig) -> list[str]:
    return sorted({str(v) for v in rig.violations if v.rule == "DUPLICATE_TEXT"})


@pytest.mark.xfail(strict=False, reason="BUG-1: in split mode the capsule repeats the top bar: the streamed intent "
                   "(append_text), the quoted command while thinking, and the result toast (compact_line)")
@pytest.mark.parametrize("name", ["push_to_talk", "hands_free", "instant", "web_answer", "error", "paused"])
def test_bug1_text_is_on_one_surface_only(name: str) -> None:
    assert _dup_rules(sr.run_timeline(name, DEFAULT)) == []


@pytest.mark.xfail(strict=False, reason="BUG-1: same duplicate with the real agent loop driving the UI")
@pytest.mark.parametrize("name", ["agent_two_turns", "agent_needs_user"])
def test_bug1_real_agent_text_is_on_one_surface_only(name: str) -> None:
    assert _dup_rules(af.run_agent_session(name, DEFAULT)) == []


@pytest.mark.xfail(strict=False, reason="BUG-1b: a guide's reply repeats the mark it just pinned ('Open Display' / "
                   "'Open Display first.')")
def test_bug1b_guide_reply_does_not_repeat_the_pinned_note() -> None:
    assert _dup_rules(af.run_agent_session("agent_guide", DEFAULT)) == []


@pytest.mark.xfail(strict=False, reason="BUG-2: with the capsule at the top, the bar sits at a fixed 78 px offset "
                   "and the capsule's step list (up to ~130 px) grows over it")
def test_bug2_top_center_bar_never_overlaps_the_capsule() -> None:
    rig = sr.run_timeline("push_to_talk", TOP)
    assert [str(v) for v in rig.violations if v.rule == "BAR_OVERLAPS_CAPSULE"] == []


@pytest.mark.xfail(strict=False, reason="BUG-3: closing the typed-redirect bar (or any path that calls "
                   "window.set_state directly) never reaches the top bar: 'Working: Opening YouTube' stays forever")
def test_bug3_cancelling_the_typed_redirect_clears_the_top_bar() -> None:
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        c = r.ctl
        c.state("thinking", {"model": "m", "command": "open youtube"})
        c.stream_text("Opening YouTube")
        c.plan(["Press Ctrl+T"])
        c.state("acting", {})
        r.pump(0.5)
        c.window.bar_cancel_state = ("question", {"message": "Stopped so you can type."})
        c.open_command_bar(0)
        r.pump(0.3)
        c.window.input.clear()
        c.window._submit()
        r.pump(90.0)
        bar = r.ctl.subtitles
        stale = bar.isVisible() and bar.kind == "intent"
        r.close()
    assert not stale, "the top bar still says 'Working' 90 s after the task was stopped"


@pytest.mark.xfail(strict=False, reason="BUG-3b: dismissing the capsule's result (Close / right-click / auto-hide) "
                   "leaves the same result on the top bar")
def test_bug3b_closing_the_capsule_result_dismisses_the_top_bar() -> None:
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        r.ctl.state("done", {"message": "Saved the file.", "command": "x"})
        r.pump(0.6)
        r.ctl.window.set_state("idle", {})                  # what Close and a right-click do
        r.pump(1.0)
        left = r.ctl.subtitles.isVisible() and r.ctl.subtitles.text
        r.close()
    assert not left


@pytest.mark.xfail(strict=False, reason="BUG-4: state('idle', {'message': ...}) is how voice and the app report "
                   "'Didn't catch that', 'Hold the key while you speak', 'Listening - go ahead', 'Conversation on', "
                   "'Text size 125%', 'Cleared': the overlay throws every one of them away")
@pytest.mark.parametrize("msg", ["Didn't catch that", "Hold the key while you speak", "Listening - go ahead",
                                 "Conversation on - just talk", "Text size 125%"])
def test_bug4_idle_messages_are_shown_somewhere(msg: str) -> None:
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        r.ctl.state("idle", {"message": msg})
        r.pump(0.4)
        snap = sr.snapshot(r, "idle message")
        shown = [s.text for s in snap.surfaces.values() if s.shown and s.text] + snap.toasts
        r.close()
    assert any(msg.lower().split()[0] in t.lower() for t in shown), f"nothing on screen says {msg!r}"


@pytest.mark.xfail(strict=False, reason="BUG-5: the top bar's status word flips Thinking -> Working -> Working on "
                   "every turn of a multi-turn task")
def test_bug5_status_word_does_not_flicker_between_turns() -> None:
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        c, seen = r.ctl, []
        for turn in range(3):
            c.state("thinking", {"model": "m", "command": "x" if turn == 0 else ""})
            c.stream_text(f"Step {turn}")
            seen.append(c.subtitles.status)
            c.plan(["a"])
            c.state("acting", {})
            seen.append(c.subtitles.status)
            c.state("observing", {})
            seen.append(c.subtitles.status)
        r.close()
    changes = sum(1 for a, b in itertools.pairwise(seen) if a != b)
    assert changes <= 1, f"status word over a 3-turn task: {seen}"


@pytest.mark.xfail(strict=False, reason="BUG-6: a state event arriving while a reply is being read (next command "
                   "starting, a stray observing) swaps the status word under the old reply text ('WORKING' over 'Done' text)")
def test_bug6_status_word_matches_the_text_under_it() -> None:
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        r.ctl.state("done", {"message": "You have three things today. " * 8, "command": "x"})
        r.pump(1.0)
        r.ctl.state("observing", {})
        r.pump(0.3)
        bar = r.ctl.subtitles
        mismatch = bar.kind == "reply" and bar.status not in ("Done", "Question", "Problem", "Stopped",
                                                               "Declined", "Can't do that", "Listening for a reply")
        r.close()
    assert not mismatch


@pytest.mark.xfail(strict=False, reason="BUG-7: any state() mid-task (the 'Busy - press Esc twice' error from "
                   "start_task, a stray done) replaces the progress card; its auto-hide then blanks the capsule while the "
                   "task is still running, until the agent next calls state()")
def test_bug7_a_stray_error_does_not_blank_the_progress_card() -> None:
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        c = r.ctl
        c.state("thinking", {"model": "m", "command": "open youtube"})
        c.plan(["Press Ctrl+T", "Type youtube.com", "Press Enter"])
        c.state("acting", {})
        c.step(0, "running")
        r.pump(0.5)
        c.state("error", {"message": "Busy - press Esc twice to stop the current task"})
        r.pump(8.0)
        c.step(0, "done")
        c.step(1, "running")
        r.pump(0.3)
        state = c.window.state
        r.close()
    assert state in ("acting", "observing"), f"the task is running but the capsule says {state!r}"


@pytest.mark.xfail(strict=False, reason="BUG-8: the bar shows the reply's raw markdown (**bold**, `code`, "
                   "[text](url), bare URLs) while the voice reads speakable() of it")
def test_bug8_markdown_is_not_shown_raw() -> None:
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        r.ctl.state("done", {"message": "**Bold** and `code` see [docs](http://x.y/z) or https://a.b/c",
                             "command": "x"})
        r.pump(0.6)
        shown = r.ctl.subtitles.text
        r.close()
    assert not any(tok in shown for tok in ("**", "`", "](", "http"))


@pytest.mark.xfail(strict=False, reason="BUG-9: a caption that arrives after the task has started (late caption "
                   "thread) replaces the live intent with the user's old words, and nothing ever clears it")
def test_bug9_late_caption_does_not_replace_the_working_intent() -> None:
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        c = r.ctl
        c.state("transcribing", {})
        c.state("thinking", {"model": "m", "command": "open spotify"})
        c.stream_text("Opening Spotify")
        r.pump(0.3)
        c.caption("open spotify")
        r.pump(20.0)
        kind = c.subtitles.kind
        r.close()
    assert kind != "you"


@pytest.mark.xfail(strict=False, reason="BUG-10: the Windows notification repeats the reply as a third copy "
                   "(capsule + top bar + toast), on by default (NOTIFY_TOASTS)")
def test_bug10_the_toast_is_not_a_third_copy_of_the_reply() -> None:
    import main

    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        msg = "Playing your focus playlist on Spotify."
        spoken: list[str] = []
        app = types.SimpleNamespace(
            cfg=types.SimpleNamespace(NOTIFY_TOASTS=True), ui=r.ctl,
            speaker=types.SimpleNamespace(say=lambda text, sound=None: spoken.append(text)))
        r.ctl.state("done", {"message": msg, "command": "x"})
        main.SkyfallApp._announce_outcome(app, "done", msg, "open spotify")
        r.pump(0.5)
        snap = sr.snapshot(r, "done")
        on_screen = [s.text for s in snap.surfaces.values() if s.shown and s.text] + snap.toasts
        copies = [t for t in on_screen if sr.same_message(t, msg)]
        r.close()
    assert len(copies) <= 1, f"{len(copies)} copies of the reply on screen: {copies}"


@pytest.mark.xfail(strict=False, reason="BUG-11: clear() (a new command starts while a reply shows) blanks the bar "
                   "at once: the window stays visible with no text for the whole fade instead of fading the text")
def test_bug11_clearing_the_bar_fades_the_text_out() -> None:
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        r.ctl.state("done", {"message": "Saved the file.", "command": "x"})
        r.pump(0.5)
        r.ctl.state("listening", {})
        r.pump(0.05)
        bar = r.ctl.subtitles
        blank = bar.isVisible() and bar._reveal > 0.2 and not bar.text
        r.close()
    assert not blank


@pytest.mark.xfail(strict=False, reason="BUG-12: a long reply is paged on the bar at reading speed for as long as "
                   "it takes (3000 chars = minutes), long after the 420-char spoken version ends; it can't be dismissed "
                   "(the bar is click-through) except by starting a new command")
def test_bug12_a_long_reply_does_not_sit_on_screen_for_minutes() -> None:
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        r.ctl.state("done", {"message": ("The quick brown fox jumps over the lazy dog. " * 70), "command": "x"})
        r.pump(60.0)
        still = r.ctl.subtitles.isVisible()
        r.close()
    assert not still, "the reply is still paging on screen a minute after it finished"


@pytest.mark.xfail(strict=False, reason="BUG-13: the startup pill 'Skyfall ready \u00b7 push to talk' (state 'ready') has "
                   "no hide timer: it stays on screen, in the middle of the bottom (or top) edge, until the first command")
def test_bug13_the_startup_ready_pill_goes_away() -> None:
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        r.ctl.state("ready", {"message": "Skyfall ready \u00b7 push to talk"})
        r.pump(60.0)
        state = r.ctl.window.state
        r.close()
    assert state == "idle", f"60 s after startup the capsule still says {state!r}"


@pytest.mark.xfail(strict=False, reason="BUG-14: the agent passes the title 'Sending in 3 s' to ui.review and the "
                   "review card appends ' in N s' itself: the countdown card reads 'Sending in 3 s in 3 s'")
def test_bug14_send_countdown_card_does_not_say_the_seconds_twice() -> None:
    import re

    import agent as agent_mod
    from config import SkyfallConfig
    from marks_api import Anchor

    captured: list[str] = []

    class UI(agent_mod.NullUI):
        def review(self, anchor: Any, title: str, seconds: float) -> bool:
            captured.append(title)
            return True

    ex = agent_mod.ActionExecutor(SkyfallConfig(USE_GPU=False, REVIEW_SENDS_S=3.0), types.SimpleNamespace(uia=None),
                                  UI())
    step = agent_mod.ActionStep(type="click", element_id="e1")
    assert ex._review_send(step, Anchor(rect=(10, 10, 60, 30)), "Send", (30, 20))
    assert captured, "the agent did not ask for a review of a Send click"
    with sr.fake_time() as clock:
        r = sr.Rig(clock, **DEFAULT)
        card = r.ctl.marks.review
        card.title, card.seconds, card.started = captured[0], 3.0, 0.0
        label = card._headline()
        r.close()
        assert clock is not None
    assert len(re.findall(r"\bin \d+ s\b", label)) <= 1, f"the card reads {label!r}"
