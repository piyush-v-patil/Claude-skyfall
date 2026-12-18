"""Stale-control re-check, UIA patterns, no-effect / stuck judging, escalation and batch pruning."""

from __future__ import annotations

import types
from typing import Any

import numpy as np
import pytest

import advanced_settings
import agent as agent_mod
import config
from config import SkyfallConfig
from marks_api import RECT_UNKNOWN
from perception import ElementState, HitInfo, Observation, PatternResult, UIElement
from tests.test_reliability import FakeInput, FakeUia, _batch, _obs


class FakePerception:
    def __init__(self, state: Any = RECT_UNKNOWN, pattern: PatternResult | None = None,
                 setter: PatternResult | None = None) -> None:
        self.uia = FakeUia(HitInfo("Edit", "Search", value=""))
        self.state, self.pattern, self.setter = state, pattern, setter
        self.calls: list[tuple[str, Any]] = []

    def element_state(self, eid: str) -> Any:
        return self.state

    def act_pattern(self, eid: str, kind: str) -> PatternResult:
        self.calls.append(("pattern", kind))
        assert self.pattern is not None
        return self.pattern

    def set_focused_value(self, text: str) -> PatternResult:
        self.calls.append(("value", text))
        assert self.setter is not None
        return self.setter


def _ex(perc: FakePerception, **cfg: Any) -> tuple[agent_mod.ActionExecutor, FakeInput]:
    ex = agent_mod.ActionExecutor(SkyfallConfig(USE_GPU=False, CONFIRM_DESTRUCTIVE=False, **cfg), perc,
                                  agent_mod.NullUI())
    ex.input = FakeInput()  # type: ignore[assignment]
    return ex, ex.input  # type: ignore[return-value]


@pytest.fixture(autouse=True)
def _reset_live() -> Any:
    config.OVERRIDES.clear()
    yield
    config.OVERRIDES.clear()


# --- the control is checked again just before acting (required, no switch) ---------------------------

def test_a_control_that_vanished_is_not_clicked() -> None:
    ex, inp = _ex(FakePerception(state=None))
    res = ex.run(_batch({"type": "click", "element_id": "e2"}), _obs())
    assert not res[0].ok and "no longer on screen" in res[0].detail and inp.log == []


def test_a_renamed_control_is_not_clicked() -> None:
    state = ElementState((400, 100, 460, 130), "Delete all", True)
    ex, inp = _ex(FakePerception(state=state))
    res = ex.run(_batch({"type": "click", "element_id": "e2"}), _obs())
    assert not res[0].ok and "now “Delete all”" in res[0].detail and inp.log == []


def test_a_control_that_moved_is_clicked_where_it_is_now() -> None:
    state = ElementState((400, 300, 460, 330), "Send", True)
    ex, inp = _ex(FakePerception(state=state))
    res = ex.run(_batch({"type": "click", "element_id": "e2"}), _obs())
    assert res[0].ok and inp.log == [("click", (430, 315))] and "+moved" in res[0].log_record["target"]


def test_an_unknown_or_unchanged_control_is_clicked_as_before() -> None:
    for state in (RECT_UNKNOWN, ElementState((401, 101, 461, 131), "Send", True)):
        ex, inp = _ex(FakePerception(state=state))
        assert ex.run(_batch({"type": "click", "element_id": "e2"}), _obs())[0].ok
        assert inp.log[0][0] == "click" and inp.log[0][1] in ((430, 115), (431, 116))


def test_a_failed_step_stops_the_batch() -> None:
    ex, inp = _ex(FakePerception(state=None))
    res = ex.run(_batch({"type": "click", "element_id": "e2"}, {"type": "type", "text": "x"}), _obs())
    assert len(res) == 1 and not res[0].ok and inp.log == []


# --- UIA patterns (experimental, off by default) ------------------------------------------------------

def test_patterns_are_off_by_default_and_follow_the_live_switch() -> None:
    perc = FakePerception(pattern=PatternResult(True, "", False))
    ex, inp = _ex(perc)
    ex.run(_batch({"type": "click", "element_id": "e2"}), _obs())
    assert perc.calls == [] and inp.log == [("click", (430, 115))]
    config.set_live("UIA_PATTERNS", True)
    ex, inp = _ex(perc)
    res = ex.run(_batch({"type": "click", "element_id": "e2"}), _obs())
    assert perc.calls == [("pattern", "invoke")] and inp.log == [] and "pressed through Windows" in res[0].detail


def test_an_uncertain_pattern_is_never_followed_by_a_click() -> None:
    config.set_live("UIA_PATTERNS", True)
    perc = FakePerception(pattern=PatternResult(False, "timed out", True))
    ex, inp = _ex(perc)
    res = ex.run(_batch({"type": "click", "element_id": "e2"}), _obs())
    assert res[0].ok and inp.log == []


def test_a_refused_pattern_falls_back_to_a_click() -> None:
    config.set_live("UIA_PATTERNS", True)
    ex, inp = _ex(FakePerception(pattern=PatternResult(False, "no such pattern", False)))
    ex.run(_batch({"type": "click", "element_id": "e2"}), _obs())
    assert inp.log == [("click", (430, 115))]


def _filled(focus: HitInfo, perc: FakePerception, process: str = "notepad.exe") -> list[tuple[str, Any]]:
    config.set_live("UIA_PATTERNS", True)
    perc.uia = FakeUia(focus)
    ex, inp = _ex(perc)
    obs = _obs()
    obs.process = process
    ex.run(_batch({"type": "type", "text": "hello"}), obs)
    return inp.log


def test_set_value_only_for_an_empty_plain_native_text_box() -> None:
    ok = PatternResult(True, "", False)
    assert _filled(HitInfo("Edit", "Name", value=""), FakePerception(setter=ok)) == []
    assert _filled(HitInfo("Edit", "Name", value="abc"), FakePerception(setter=ok)) == [("type", "hello")]
    assert _filled(HitInfo("Edit", "Name", value="", is_password=True), FakePerception(setter=ok)) \
        == [("type", "hello")]
    assert _filled(HitInfo("Edit", "Name", value=""), FakePerception(setter=ok), "msedge.exe") \
        == [("type", "hello")]
    assert _filled(HitInfo("Edit", "Name", value=""), FakePerception(setter=PatternResult(False, "x", False))) \
        == [("type", "hello")]


# --- no effect, stuck ---------------------------------------------------------------------------------

def _judged(ex: agent_mod.ActionExecutor, same: bool = True) -> agent_mod.TurnJudgement:
    frame = np.zeros((200, 200, 3), np.uint8)
    run = ex.start_batch(_obs())
    after = frame if same else np.full_like(frame, 255)
    run.watches.append(agent_mod.StepWatch(0, "click", "Send", ("click", "send"), types.SimpleNamespace(rgb=frame),
                                           None, 7, after, 7, True))
    obs = _obs()
    obs.frame = after
    return ex.judge_turn(obs)


def test_an_action_that_changed_nothing_is_reported() -> None:
    ex, _ = _ex(FakePerception())
    j = _judged(ex)
    assert "Send" in j.extra["no_effect"] and j.level == 0
    assert _judged(ex, same=False).extra == {}


def test_repeating_a_dead_action_warns_then_escalates_then_stops() -> None:
    ex, _ = _ex(FakePerception())
    levels = [_judged(ex).level for _ in range(4)]
    assert levels[0] == 0 and levels[-1] == 3 and levels == sorted(levels)
    assert "do not repeat" in _judged(ex).extra["stuck"]
    finish = agent_mod.SkyfallAgent._stuck_finish(agent_mod.TurnJudgement(level=3, label="Send"))
    assert finish is not None and finish.status == "needs_user" and "Send" in finish.message
    assert agent_mod.SkyfallAgent._stuck_finish(agent_mod.TurnJudgement(level=2)) is None


def test_no_effect_detection_can_be_switched_off_live() -> None:
    ex, _ = _ex(FakePerception())
    config.set_live("NOOP_DETECTION", False)
    assert _judged(ex).extra == {}


def test_the_router_switches_model_on_request() -> None:
    router = agent_mod.ModelRouter(SkyfallConfig(USE_GPU=False))
    router.escalate("stuck")
    assert router._escalate_next == "stuck"


# --- pruning in batches -------------------------------------------------------------------------------

def _history(turns: int) -> list[dict[str, Any]]:
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": "x"}}
    return [{"role": "user", "content": [dict(img), {"type": "text", "text": f"t{n}"}]} for n in range(turns)]


def test_pruning_waits_for_the_slack_then_prunes_back_to_the_limit() -> None:
    msgs = _history(4)
    assert agent_mod.prune_history(msgs, 2, slack=2) == 0                 # 4 <= 2 + 2
    msgs = _history(5)
    assert agent_mod.prune_history(msgs, 2, slack=2) == 3                 # 5 > 4: back to 2
    assert agent_mod.count_screenshots(msgs) == 2
    assert agent_mod.prune_history(_history(3), 2) == 1                   # no slack: every turn


def test_pruning_follows_the_live_switches() -> None:
    cfg = SkyfallConfig(USE_GPU=False)
    ag = types.SimpleNamespace(cfg=cfg)
    msgs = _history(4)
    agent_mod.SkyfallAgent._prune(ag, msgs)                                      # type: ignore[arg-type]
    assert agent_mod.count_screenshots(msgs) == 4
    config.set_live("PRUNE_BATCHING", False)
    agent_mod.SkyfallAgent._prune(ag, msgs)                                      # type: ignore[arg-type]
    assert agent_mod.count_screenshots(msgs) == 2
    config.set_live("MAX_HISTORY_IMAGES", 3)
    msgs = _history(4)
    agent_mod.SkyfallAgent._prune(ag, msgs)                                      # type: ignore[arg-type]
    assert agent_mod.count_screenshots(msgs) == 3


def test_the_new_options_are_all_in_settings() -> None:
    fields = {o.field for o in advanced_settings.all_options()}
    assert {"SETTLE_MODE", "NOOP_DETECTION", "UIA_PATTERNS", "PRUNE_BATCHING", "MAX_HISTORY_IMAGES"} <= fields
    assert isinstance(_obs(), Observation) and UIElement
