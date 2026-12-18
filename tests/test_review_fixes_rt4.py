"""Fixes from the rt4 review: OCR rows and the stale re-check, cleaned names, same-turn zoom pictures,
the send countdown on a skipped retype, the always-on floor rule, drag end points, halting after a failed
batch, and the control server starting each remote act clean."""

from __future__ import annotations

import os
import sys
import types
from typing import Any

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness import batch, click, finish, run_scenario, world
from test_control_server import _app_bridge
from test_exec_features import FakePerception
from test_reliability import FakeInput, FakeUia, _batch, _obs

import agent as agent_mod
import config
import os_control as osc
import zoom as zoom_mod
from config import SkyfallConfig
from marks_api import RECT_UNKNOWN
from perception import ElementState, HitInfo, UiaWalker, UIElement, is_ocr_row_id


@pytest.fixture(autouse=True)
def _reset_live() -> Any:
    config.OVERRIDES.clear()
    yield
    config.OVERRIDES.clear()


class DragInput(FakeInput):
    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self.log.append(("drag", (x1, y1, x2, y2)))


class AskUI(agent_mod.NullUI):
    def __init__(self, allow: bool = True, review: bool = True) -> None:
        self.allow, self.ok_review = allow, review
        self.asked: list[tuple[str, str]] = []
        self.reviews = 0

    def confirm(self, title: str, detail: str, timeout_s: float) -> bool:
        self.asked.append((title, detail))
        return self.allow

    def review(self, anchor: Any, title: str, seconds: float) -> bool:
        self.reviews += 1
        return self.ok_review


class HitUia(FakeUia):
    """element_at answers with a fixed control, as UI Automation would for a point on screen."""

    def __init__(self, hit: HitInfo | None, *focus: HitInfo | None) -> None:
        super().__init__(*(focus or (HitInfo("Edit", "Search", value=""),)))
        self.hit = hit

    def element_at(self, x: int, y: int) -> HitInfo | None:
        return self.hit


def _ex(perc: Any, *, confirm: bool = False, allow: bool = True, review: bool = True,
        **cfg: Any) -> tuple[agent_mod.ActionExecutor, DragInput, AskUI]:
    ui = AskUI(allow, review)
    ex = agent_mod.ActionExecutor(SkyfallConfig(USE_GPU=False, CONFIRM_DESTRUCTIVE=confirm, **cfg), perc, ui)
    ex.input = DragInput()  # type: ignore[assignment]
    return ex, ex.input, ui  # type: ignore[return-value]


# ------------------------------------------------ 1. OCR rows have no UIA element to re-read
def test_an_ocr_row_is_clicked_not_refused_as_gone() -> None:
    obs = _obs()
    obs.elements.append(UIElement("t1", "Text", "Total 42", osc.Rect(500, 300, 600, 330)))
    ex, inp, _ui = _ex(FakePerception(state=None))                 # the walker knows no "t1": None
    res = ex.run(_batch({"type": "click", "element_id": "t1"}), obs)
    assert res[0].ok and inp.log == [("click", (550, 315))]
    res = ex.run(_batch({"type": "click", "element_id": "e2"}), obs)      # a real, vanished control still refuses
    assert not res[0].ok and "no longer on screen" in res[0].detail


def test_the_walker_cannot_say_an_ocr_row_is_gone() -> None:
    assert is_ocr_row_id("t3") and not is_ocr_row_id("e3") and not is_ocr_row_id("t3#2") and not is_ocr_row_id("")
    walker = UiaWalker(SkyfallConfig(USE_GPU=False))
    try:
        walker._walk_map = {}
        assert walker.element_state("t3") == RECT_UNKNOWN
        assert walker.element_state("e3") is None
    finally:
        walker.shutdown()


# ------------------------------------------------ 2. cleaned names on both sides, none leaked
def test_a_control_named_by_an_email_is_not_refused_as_renamed() -> None:
    obs = _obs()
    obs.elements[1] = UIElement("e2", "Button", "[email]", osc.Rect(400, 100, 460, 130))   # as Claude saw it
    state = ElementState((400, 100, 460, 130), "dana@example.com", True)                   # as UIA says it
    ex, inp, _ui = _ex(FakePerception(state=state))
    assert ex.run(_batch({"type": "click", "element_id": "e2"}), obs)[0].ok and inp.log


def test_the_refusal_never_shows_claude_the_raw_name() -> None:
    state = ElementState((400, 100, 460, 130), "Call 555-123-4567 or mail dana@example.com", True)
    ex, inp, _ui = _ex(FakePerception(state=state))
    res = ex.run(_batch({"type": "click", "element_id": "e2"}), _obs())
    assert not res[0].ok and "now “" in res[0].detail and inp.log == []
    assert "dana@example.com" not in res[0].detail and "555-123" not in res[0].detail


def test_the_focus_error_never_shows_the_raw_name() -> None:
    perc = FakePerception()
    perc.uia = FakeUia(HitInfo("Button", "Reply to dana@example.com"))
    ex, inp, _ui = _ex(perc)
    res = ex.run(_batch({"type": "type", "text": "hello"}), _obs())
    assert not res[0].ok and "not a text field" in res[0].detail and "dana@example.com" not in res[0].detail
    assert inp.log == []


# ------------------------------------------------ 3. zoom pictures of this turn survive pruning
def _zoom_img(tag: str) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": zoom_mod.ZOOM_MEDIA_TYPE, "data": tag}}


def test_all_of_this_turns_zoom_pictures_are_kept_and_older_ones_pruned() -> None:
    old = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": [
        _zoom_img("old1"), _zoom_img("old2")]}]}
    new = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b", "content": []},
                                       _zoom_img("n1"), _zoom_img("n2"), _zoom_img("n3")]}
    msgs = [old, {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}, new]
    agent_mod.prune_history(msgs, 2)
    assert [b["source"]["data"] for b in new["content"][1:]] == ["n1", "n2", "n3"]      # all three reach Claude
    assert [b["type"] for b in old["content"][0]["content"]] == ["text", "text"]
    # the next turn, with one picture: only the newest is kept (ZOOM_KEEP)
    msgs += [{"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
             {"role": "user", "content": [_zoom_img("m1")]}]
    agent_mod.prune_history(msgs, 2)
    kept = [b["source"]["data"] for _c, _i, b in agent_mod._iter_blocks(msgs) if b.get("type") == "image"]
    assert kept == ["m1"]


# ------------------------------------------------ 4. Enter on a skipped retype still gets the countdown
def _chat_obs() -> Any:
    obs = _obs()
    obs.process, obs.window_title = "slack.exe", "general - Slack"
    return obs


def test_enter_after_a_skipped_retype_gets_the_send_countdown() -> None:
    field = HitInfo("Edit", "Message", value="hello there world")
    perc = FakePerception()
    perc.uia = FakeUia(field)
    ex, inp, ui = _ex(perc, review=False)
    res = ex.run(_batch({"type": "type", "text": "hello there world\n"}), _chat_obs())
    assert ui.reviews == 1 and not res[0].ok and inp.log == []                  # cancelled: no Enter pressed
    perc2 = FakePerception()
    perc2.uia = FakeUia(field)
    ex, inp, ui = _ex(perc2, review=True)
    res = ex.run(_batch({"type": "type", "text": "hello there world\n"}), _chat_obs())
    assert ui.reviews == 1 and res[0].ok and inp.log == [("type", "\n")]        # counted down, then Enter only


def test_a_skipped_retype_with_no_enter_needs_no_gate() -> None:
    perc = FakePerception()
    perc.uia = FakeUia(HitInfo("Edit", "Message", value="hello there world"))
    ex, inp, ui = _ex(perc)
    res = ex.run(_batch({"type": "type", "text": "hello there world"}), _chat_obs())
    assert res[0].ok and ui.reviews == 0 and inp.log == []


# ------------------------------------------------ 5. the floor rule does not depend on the toggle
def test_a_pay_button_asks_even_with_risky_action_prompts_off() -> None:
    perc = FakePerception()
    perc.uia = HitUia(HitInfo("Button", "Pay now"))
    ex, inp, ui = _ex(perc, confirm=False, allow=False)
    res = ex.run(_batch({"type": "click", "x": 500, "y": 300}), _obs())          # a vision click: name from UIA
    assert ui.asked and ui.asked[0][0] == "Pay or buy?" and not res[0].ok and inp.log == []


def test_the_toggle_still_governs_the_softer_prompts() -> None:
    perc = FakePerception()
    perc.uia = HitUia(HitInfo("Button", "Delete"))
    ex, _inp, ui = _ex(perc, confirm=False)
    assert ex.run(_batch({"type": "click", "x": 500, "y": 300}), _obs())[0].ok and ui.asked == []
    ex, _inp, ui = _ex(perc, confirm=True, allow=False)
    assert not ex.run(_batch({"type": "click", "x": 500, "y": 300}), _obs())[0].ok and ui.asked


def test_a_zoom_click_gets_its_target_name_with_the_toggle_off() -> None:
    perc = FakePerception()
    perc.uia = HitUia(HitInfo("Button", "Sign out"))
    ex, _inp, ui = _ex(perc, confirm=False, allow=False)
    ex._last_zoom = types.SimpleNamespace(width=100, height=100, to_native=lambda x, y: (int(x), int(y)))
    res = ex.run(_batch({"type": "click", "x": 50, "y": 50, "source": "zoom"}), _obs())
    assert ui.asked and ui.asked[0][0] == "Sign out or cancel?" and not res[0].ok


def test_a_control_renamed_into_a_risky_one_is_caught_by_its_live_name() -> None:
    obs = _obs()
    obs.elements[1] = UIElement("e2", "Button", "Subscription", osc.Rect(400, 100, 460, 130))
    state = ElementState((400, 100, 460, 130), "Cancel subscription", True)       # shares a word: not "gone"
    ex, inp, ui = _ex(FakePerception(state=state), confirm=False, allow=False)
    res = ex.run(_batch({"type": "click", "element_id": "e2"}), obs)
    assert ui.asked and ui.asked[0][0] == "Sign out or cancel?" and not res[0].ok and inp.log == []
    obs.elements[1] = UIElement("e2", "Button", "Archive", osc.Rect(400, 100, 460, 130))
    state = ElementState((400, 100, 460, 130), "Delete archive", True)
    ex, inp, ui = _ex(FakePerception(state=state), confirm=True, allow=False)
    assert not ex.run(_batch({"type": "click", "element_id": "e2"}), obs)[0].ok and ui.asked and inp.log == []


# ------------------------------------------------ 6. a drag's end point is checked like a click target
def test_a_drag_to_a_vanished_control_goes_nowhere() -> None:
    ex, inp, _ui = _ex(FakePerception(state=None))
    res = ex.run(_batch({"type": "drag", "x": 150, "y": 115, "to_element_id": "e2"}), _obs())
    assert not res[0].ok and "no longer on screen" in res[0].detail and inp.log == []


def test_a_drag_to_a_control_that_moved_drops_where_it_is_now() -> None:
    state = ElementState((400, 300, 460, 330), "Send", True)
    ex, inp, _ui = _ex(FakePerception(state=state))
    res = ex.run(_batch({"type": "drag", "x": 150, "y": 115, "to_element_id": "e2"}), _obs())
    assert res[0].ok and inp.log == [("drag", (150, 115, 430, 315))]


def test_a_drag_onto_a_risky_drop_target_asks_first() -> None:
    obs = _obs()
    obs.elements[1] = UIElement("e2", "Button", "Pay now", osc.Rect(400, 100, 460, 130))
    ex, inp, ui = _ex(FakePerception(), confirm=False, allow=False)
    res = ex.run(_batch({"type": "drag", "x": 150, "y": 115, "to_element_id": "e2"}), obs)
    assert ui.asked and not res[0].ok and inp.log == []


# ------------------------------------------------ 7. a failed batch halts the rest of the reply
def _two_batches() -> list[Any]:
    return [lambda ctx: [batch(click("e99"), tool_id="toolu_a"),
                         batch(click(ctx.element("Night light")), tool_id="toolu_b")],
            [finish("done", "ok")]]


@pytest.mark.parametrize("stream", [True, False])
def test_later_batches_do_not_run_after_one_failed(stream: bool) -> None:
    d = world("settings")
    r = run_scenario(d, _two_batches(), "turn on night light", config={"STREAM_ACTIONS": stream})
    assert r.status == "done", (r.outcome, r.model.errors)
    assert not r.model.errors                                    # both tool_uses still got a result
    assert r.clicks("Night light") == [] and d.windows[0].control("Night light").checked is False
    assert "Not run: an earlier batch failed" in r.model.tool_results_text()


def test_later_batches_still_run_when_the_first_succeeded() -> None:
    d = world("settings")
    script = [lambda ctx: [batch(click(ctx.element("HDR")), tool_id="toolu_a"),
                           batch(click(ctx.element("Night light")), tool_id="toolu_b")], [finish("done", "ok")]]
    r = run_scenario(d, script, "turn both on")
    assert r.status == "done" and d.windows[0].control("Night light").checked is True
    assert d.windows[0].control("HDR").checked is True


# ------------------------------------------------ 8. each remote act starts clean
def test_a_remote_act_starts_clean_and_keeps_no_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge, agent, _hold, _pressed, _busy = _app_bridge(monkeypatch, allow=True)
    ex = agent.executor
    ex.guard.tail = "rm -rf /"
    ex.guard.approved.add("x")
    ex._last_zoom = object()
    ex._stuck.record(("k",), False)
    out = bridge.act(_batch({"type": "hotkey", "keys": ["ctrl", "l"]}), False)
    assert out["status"] == "ok"
    assert ex.guard.tail == "" and not ex.guard.approved and ex._last_zoom is None
    assert ex._runs == []                                         # drained: no frames kept per call
    for _ in range(3):
        bridge.act(_batch({"type": "hotkey", "keys": ["ctrl", "l"]}), False)
    assert ex._runs == []
