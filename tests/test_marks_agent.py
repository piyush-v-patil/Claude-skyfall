"""On-screen marks, the agent side: smart highlights, notes, pointing (guide mode), the send review,
marks in Claude's context, action speed and handing a password field back to the user."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import anthropic
import httpx2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_agent_loop import FakeSession, _check_api_rules, _message

import agent as agent_mod
import os_control as osc
from config import SkyfallConfig
from marks_api import Anchor, MarkInfo
from perception import HitInfo, Observation, UiaWalker, UIElement, encode_webp

MON = osc.Monitor(0, r"\\.\DISPLAY1", osc.Rect(0, 0, 1920, 1080), osc.Rect(0, 0, 1920, 1040), True)
ELEMENTS = [UIElement("e1", "Button", "Send", osc.Rect(100, 100, 160, 130)),
            UIElement("e2", "Edit", "Search", osc.Rect(300, 100, 700, 130)),
            UIElement("e3", "Button", "Delete", osc.Rect(800, 100, 860, 130)),
            UIElement("e4", "Pane", "Page", osc.Rect(0, 0, 1900, 1000)),
            UIElement("e5", "Button", "Send feedback", osc.Rect(900, 100, 1000, 130))]


def _obs() -> Observation:
    return Observation(seq=1, captured_ms=0.0, monitor=MON, frame=np.zeros((4, 4, 3), np.uint8),
                       image=encode_webp(np.full((36, 64, 3), 40, np.uint8), 75, 0), img_w=1920, img_h=1080,
                       fg_hwnd=0, window_title="Mail", process="olk.exe", elements=list(ELEMENTS))


class MarksUI(agent_mod.NullUI):
    """Records every mark call; point() keeps the mark so marks_shown() reports it."""

    def __init__(self, review_answer: bool = True) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.review_answer = review_answer
        self.shown: list[MarkInfo] = []

    def highlight(self, anchor: Anchor) -> None:
        self.calls.append(("highlight", anchor.rect))

    def note(self, anchor: Anchor, text: str, ttl_s: float) -> None:
        self.calls.append(("note", text))

    def point(self, anchor: Anchor, text: str, number: int | None) -> str:
        mid = f"m{len(self.shown) + 1}"
        self.shown.append(MarkInfo(mid, "point", text, number, anchor.element_id))
        self.calls.append(("point", (text, number, anchor.rect)))
        return mid

    def clear_marks(self) -> None:
        self.shown.clear()
        self.calls.append(("clear", None))

    def review(self, anchor: Anchor, title: str, seconds: float) -> bool:
        self.calls.append(("review", (title, seconds, anchor.rect)))
        return self.review_answer

    def marks_shown(self) -> list[MarkInfo]:
        return list(self.shown)

    def clicked(self, x: int, y: int) -> None:
        self.calls.append(("ring", (x, y)))

    def kinds(self) -> list[str]:
        return [k for k, _ in self.calls]


class FakeInput:
    def __init__(self) -> None:
        self.log: list[tuple[str, Any]] = []
        self.sleeps: list[float] = []
        self.moved_at = 0.0
        self.expected_pos = None

    def wait_for_physical_modifiers_released(self, *a: Any) -> bool:
        return True

    def check_abort(self) -> None: ...
    def release_all(self) -> None: ...

    def held_modifiers(self) -> set[str]:
        return set()

    def _sleep(self, ms: float) -> None:
        self.sleeps.append(ms)

    def click(self, x: int, y: int, **kw: Any) -> None:
        self.log.append(("click", (x, y)))

    def move(self, x: int, y: int) -> None:
        self.log.append(("move", (x, y)))

    def type_text(self, text: str) -> None:
        self.log.append(("type", text))

    def hotkey(self, keys: list[str]) -> None:
        self.log.append(("hotkey", tuple(keys)))

    def scroll(self, *a: Any) -> None:
        self.log.append(("scroll", a))


class FakeUia:
    def __init__(self, focus: HitInfo | None = None) -> None:
        self.focus = focus or HitInfo("Edit", "Search")

    def focused(self) -> HitInfo | None:
        return self.focus

    def element_at(self, x: int, y: int) -> None:
        return None


class FakePerception:
    """Enough of Perception for the executor and the agent loop."""

    def __init__(self, focus: HitInfo | None = None) -> None:
        self.uia = FakeUia(focus)
        self.grabber = type("G", (), {"acquire_active": lambda s: None, "release_active": lambda s: None})()
        self.pinned: list[str] = []

    def pin_element(self, element_id: str) -> str:
        self.pinned.append(element_id)
        return f"{element_id}#1"

    def observe(self, **kwargs: Any) -> Observation:
        obs = _obs()
        obs.changed = True if kwargs.get("baseline") is not None else None
        return obs

    def is_stale(self, obs: Observation) -> bool:
        return False


def _executor(monkeypatch: pytest.MonkeyPatch, ui: MarksUI | None = None, **cfg: Any) -> agent_mod.ActionExecutor:
    monkeypatch.setattr(agent_mod, "MARK_GAP_S", 0.0)          # steps run instantly in these tests
    ex = agent_mod.ActionExecutor(SkyfallConfig(USE_GPU=False, CONFIRM_DESTRUCTIVE=False, **cfg),
                                  FakePerception(), ui or MarksUI())
    ex.input = FakeInput()  # type: ignore[assignment]
    return ex


def _batch(*actions: dict[str, Any]) -> agent_mod.ActionBatch:
    return agent_mod.ActionBatch.model_validate({"actions": list(actions), "stop_condition": "x"})


# ---------------------------------------------------------------- the action schema
def test_point_and_clear_marks_are_actions_with_their_own_rules() -> None:
    step = agent_mod.ActionStep.model_validate({"type": "point", "element_id": "e2", "text": "Type here",
                                                "number": 1})
    assert agent_mod.step_label(step, None) == "Point: Type here"
    for bad in ({"type": "point", "text": "x"}, {"type": "point", "element_id": "e1"},
                {"type": "point", "element_id": "e1", "text": "x" * 61}):
        with pytest.raises(ValueError):
            agent_mod.ActionStep.model_validate(bad)
    props = agent_mod.TOOLS[0]["input_schema"]["properties"]["actions"]["items"]["properties"]
    assert {"point", "clear_marks"} <= set(props["type"]["enum"]) and "note" in props and "number" in props
    prompt = agent_mod.system_prompt()
    assert "marks_shown" in prompt and "point at the control instead of clicking" in prompt


@pytest.mark.parametrize(("name", "send"), [
    ("Send", True), ("Send (Ctrl+Enter)", True), ("Reply all - Alt+R", True), ("Post", True),
    ("Submit", True), ("send now", True), ("Send feedback", False), ("Sender", False), ("Delete", False),
    ("", False)])
def test_send_controls_are_recognised(name: str, send: bool) -> None:
    assert agent_mod.is_send_control(name) is send


# ---------------------------------------------------------------- smart marks
def test_clicked_elements_are_highlighted_and_routine_steps_get_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    ex = _executor(monkeypatch, ui, REVIEW_SENDS_S=0)
    ex.run(_batch({"type": "click", "element_id": "e2"}, {"type": "type", "text": "hello"},
                  {"type": "hotkey", "keys": ["ctrl", "a"]}, {"type": "scroll", "direction": "down"},
                  {"type": "wait", "ms": 10}), _obs())
    assert ui.calls == [("highlight", (300, 100, 700, 130))]       # no text for typing, keys, scrolls, waits


def test_smart_rules_skip_huge_targets_repeats_and_flicker(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    ex = _executor(monkeypatch, ui, REVIEW_SENDS_S=0)
    ex.run(_batch({"type": "click", "element_id": "e4"},             # a whole pane: not worth outlining
                  {"type": "click", "element_id": "e2"},
                  {"type": "double_click", "element_id": "e2"}), _obs())    # same element again at once
    assert ui.kinds() == ["highlight"]
    monkeypatch.setattr(agent_mod, "MARK_GAP_S", 10.0)               # clicks in quick succession: one only
    ui2 = MarksUI()
    ex2 = _executor(monkeypatch, ui2, REVIEW_SENDS_S=0)
    monkeypatch.setattr(agent_mod, "MARK_GAP_S", 10.0)
    ex2.run(_batch({"type": "click", "element_id": "e2"}, {"type": "click", "element_id": "e3"}), _obs())
    assert ui2.kinds() == ["highlight"]


def test_a_spot_with_no_element_gets_the_small_ring(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    _executor(monkeypatch, ui).run(_batch({"type": "click", "x": 960, "y": 540, "source": "vision"}), _obs())
    assert ui.calls == [("ring", (960, 540))]


def test_notes_only_where_claude_gives_one_and_never_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    ex = _executor(monkeypatch, ui, REVIEW_SENDS_S=0)
    ex.run(_batch({"type": "click", "element_id": "e2", "note": "The cheapest one at 4,210 rupees today, really"},
                  {"type": "type", "text": "hi", "note": "ignored on typing"}), _obs())
    assert ("note", "The cheapest one at 4,210 rupees") in ui.calls     # at most six words
    assert all(t != "ignored on typing" for k, t in ui.calls if k == "note")
    ex.run(_batch({"type": "click", "element_id": "e2", "note": "The cheapest one at 4,210 rupees"}), _obs())
    assert [k for k in ui.kinds() if k == "note"] == ["note"]          # the same note is not shown again


def test_asked_and_off_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    ex = _executor(monkeypatch, ui, MARKS_MODE="asked", REVIEW_SENDS_S=0)
    res = ex.run(_batch({"type": "click", "element_id": "e2", "note": "This box"},
                        {"type": "point", "element_id": "e1", "text": "Send is here"}), _obs())
    assert all(r.ok for r in res) and ui.kinds() == ["point"]          # only what you asked for
    ui2 = MarksUI()
    res = _executor(monkeypatch, ui2, MARKS_MODE="off").run(
        _batch({"type": "point", "element_id": "e1", "text": "Send is here"}), _obs())
    assert not res[0].ok and "turned off" in res[0].detail and ui2.calls == []


def test_point_pins_the_element_and_sends_no_input(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    ex = _executor(monkeypatch, ui)
    active: list[bool] = []
    monkeypatch.setattr(ui, "input_active", active.append, raising=False)
    res = ex.run(_batch({"type": "point", "element_id": "e2", "text": "Type your search here", "number": 1},
                        {"type": "point", "x": 960, "y": 540, "source": "vision", "text": "Then this"},
                        {"type": "clear_marks"}), _obs())
    assert all(r.ok for r in res) and res[0].detail == "pointed (m1)"
    assert ui.calls[0] == ("point", ("Type your search here", 1, (300, 100, 700, 130)))
    assert ui.shown == [] and ui.kinds()[-1] == "clear"
    assert ex.perception.pinned == ["e2"] and ex.input.log == [] and active == []   # nothing clicked or toggled


# ---------------------------------------------------------------- reviews and confirmations
def test_sending_waits_for_the_countdown_and_can_be_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI(review_answer=True)
    ex = _executor(monkeypatch, ui)
    res = ex.run(_batch({"type": "click", "element_id": "e1"}), _obs())
    assert res[0].ok and ("review", ("Sending in 3 s", 3.0, (100, 100, 160, 130))) in ui.calls
    assert ex.input.log == [("click", (130, 115))]
    ui2 = MarksUI(review_answer=False)
    ex2 = _executor(monkeypatch, ui2)
    paused: list[str] = []
    ex2.cursor_watch = type("W", (), {"pause": lambda s: paused.append("p"),
                                      "resume": lambda s: paused.append("r")})()
    res = ex2.run(_batch({"type": "click", "element_id": "e1"}, {"type": "hotkey", "keys": ["ctrl", "w"]}), _obs())
    assert len(res) == 1 and not res[0].ok and res[0].log_record["review_cancelled"]
    assert ex2.input.log == [] and paused == []   # nothing clicked; the mouse watch keeps running (a move cancels)


def test_no_review_for_other_buttons_or_when_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI(review_answer=False)
    ex = _executor(monkeypatch, ui, REVIEW_SENDS_S=0)
    assert ex.run(_batch({"type": "click", "element_id": "e1"}), _obs())[0].ok
    ui2 = MarksUI(review_answer=False)
    assert _executor(monkeypatch, ui2).run(_batch({"type": "click", "element_id": "e5"}), _obs())[0].ok
    assert "review" not in ui.kinds() + ui2.kinds()


def test_a_pending_confirmation_is_noted_at_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    monkeypatch.setattr(agent_mod, "MARK_GAP_S", 0.0)
    ex = agent_mod.ActionExecutor(SkyfallConfig(USE_GPU=False), FakePerception(), ui)
    ex.input = FakeInput()  # type: ignore[assignment]
    monkeypatch.setattr(ui, "confirm", lambda *a: True)
    ex.run(_batch({"type": "click", "element_id": "e3"}), _obs())
    notes = [t for k, t in ui.calls if k == "note"]
    assert notes[:2] == ["Needs your OK · Enter / Esc", ""]           # shown, then taken down


# ---------------------------------------------------------------- action speed
@pytest.mark.parametrize(("speed", "gap", "lead"), [("fast", 17.5, False), ("balanced", 35.0, False),
                                                    ("deliberate", 285.0, True)])
def test_action_speed(monkeypatch: pytest.MonkeyPatch, speed: str, gap: float, lead: bool) -> None:
    ui = MarksUI()
    ex = _executor(monkeypatch, ui, ACTION_SPEED=speed, REVIEW_SENDS_S=0)
    ex.run(_batch({"type": "hotkey", "keys": ["ctrl", "l"]}, {"type": "click", "element_id": "e2"}), _obs())
    assert ex.input.sleeps[0] == gap
    assert (agent_mod.DELIBERATE_LEAD_MS in ex.input.sleeps) is lead
    if lead:
        assert ("note", "Click “Search”") in ui.calls                 # the slow pace says which one


# ---------------------------------------------------------------- the agent loop
def _agent(monkeypatch: pytest.MonkeyPatch, replies: list[list[dict[str, Any]]], ui: MarksUI,
           focus: HitInfo | None = None, **cfg: Any) -> tuple[agent_mod.SkyfallAgent, list[dict[str, Any]]]:
    monkeypatch.setattr(agent_mod, "MARK_GAP_S", 0.0)
    config = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, CONFIRM_DESTRUCTIVE=False, MOUSE_TAKEOVER=False,
                           **cfg)
    ag = agent_mod.SkyfallAgent(config, FakePerception(focus), ui, FakeSession())
    ag.executor.input = FakeInput()  # type: ignore[assignment]
    bodies: list[dict[str, Any]] = []
    queue = list(replies)

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        blocks = queue.pop(0)
        stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=_message(config.FAST_MODEL, blocks, stop))

    ag.client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    return ag, bodies


def _tool(i: int, name: str, inp: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": inp}


def _context(body: dict[str, Any]) -> str:
    return json.dumps(body["messages"][-1]["content"])


def test_show_me_points_instead_of_clicking_and_next_continues(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    replies = [
        [_tool(1, "execute_actions", {"actions": [{"type": "point", "element_id": "e2",
                                                   "text": "Type your search here", "number": 1}],
                                      "stop_condition": "mark shown", "expect_change": False})],
        [_tool(2, "finish", {"status": "done", "message": "Type your search in the box I marked."})],
        [_tool(3, "execute_actions", {"actions": [{"type": "clear_marks"},
                                                  {"type": "point", "element_id": "e1", "text": "Then press Send"}],
                                      "stop_condition": "next mark", "expect_change": False})],
        [_tool(4, "finish", {"status": "done", "message": "Now press Send."})],
    ]
    ag, bodies = _agent(monkeypatch, replies, ui)
    out = ag.run_task("show me where to search")
    assert out.status == "done" and ag.executor.input.log == []          # pointed, clicked nothing
    assert "marks_shown" in _context(bodies[1]) and "Type your search here" in _context(bodies[1])
    out = ag.run_task("next")                                            # marks still up: same conversation
    assert out.status == "done"
    assert len(bodies[2]["messages"]) > 1 and "User follow-up" in json.dumps(bodies[2]["messages"][-1])
    assert "marks_shown" in json.dumps(bodies[2]["messages"][-1])
    assert [m.text for m in ui.shown] == ["Then press Send"]
    for body in bodies:
        _check_api_rules(body)


def test_a_new_command_starts_with_the_marks_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    ui.shown.append(MarkInfo("m1", "point", "Old mark"))
    ag, bodies = _agent(monkeypatch, [[{"type": "text", "text": "Done."}]], ui)
    ag.run_task("open settings")
    assert ui.kinds()[0] == "clear" and "marks_shown" not in json.dumps(bodies[0]["messages"])


def test_cancelling_the_send_countdown_stops_the_task_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI(review_answer=False)
    replies = [[_tool(1, "execute_actions", {"actions": [{"type": "click", "element_id": "e1"},
                                                         {"type": "hotkey", "keys": ["ctrl", "w"]}],
                                             "stop_condition": "sent"})]]
    ag, _bodies = _agent(monkeypatch, replies, ui)
    out = ag.run_task("send the email")
    assert out.status == "stopped" and out.message == "Stopped before sending."
    assert ag.executor.input.log == []


def test_streamed_send_countdown_cancel_runs_nothing_after_it(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI(review_answer=False)
    replies = [[_tool(1, "execute_actions", {"actions": [{"type": "click", "element_id": "e1"},
                                                         {"type": "hotkey", "keys": ["ctrl", "w"]}],
                                             "stop_condition": "sent"}),
                _tool(2, "execute_actions", {"actions": [{"type": "hotkey", "keys": ["ctrl", "n"]}],
                                             "stop_condition": "x"})]]
    ag, _bodies = _agent(monkeypatch, replies, ui, STREAM_ACTIONS=True)
    out = ag.run_task("send it")
    assert out.message == "Stopped before sending." and ag.executor.input.log == []


def test_asking_for_a_password_points_at_the_field(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = MarksUI()
    pw = HitInfo("Edit", "Password", is_password=True, rect=(300, 200, 600, 230))
    replies = [[_tool(1, "finish", {"status": "needs_user", "message": "Please type your password."})]]
    ag, _bodies = _agent(monkeypatch, replies, ui, focus=pw)
    assert ag.run_task("log in to my bank").status == "needs_user"
    assert ("note", "Your turn: password") in ui.calls
    ui2 = MarksUI()
    ag2, _ = _agent(monkeypatch, [[_tool(1, "finish", {"status": "needs_user", "message": "Which file?"})]], ui2,
                    focus=HitInfo("Edit", "Search", rect=(1, 1, 50, 20)))
    ag2.run_task("open the report")
    assert "note" not in ui2.kinds()                                    # only for password / code fields


# ---------------------------------------------------------------- following an element (perception)
class FakeComElement:
    def __init__(self, rect: tuple[int, int, int, int], offscreen: bool = False) -> None:
        self.CurrentIsOffscreen = offscreen
        left, top, right, bottom = rect
        self.CurrentBoundingRectangle = type("R", (), {"left": left, "top": top, "right": right,
                                                       "bottom": bottom})()


def test_a_pinned_element_can_be_followed_after_later_looks() -> None:
    walker = UiaWalker(SkyfallConfig(USE_GPU=False))
    try:
        moving = FakeComElement((10, 20, 110, 50))
        walker._walk_map = {"e1": moving, "e2": FakeComElement((0, 0, 5, 5), offscreen=True)}
        key = walker.pin_element("e1")
        assert key == "e1#1" and walker.pin_element("e9") == ""
        walker._walk_map = {}                                         # the next look has other elements
        moving.CurrentBoundingRectangle.top = 120                    # the app scrolled it down
        moving.CurrentBoundingRectangle.bottom = 150
        assert walker.element_rect(key, timeout_s=2) == (10, 120, 110, 150)
        assert walker.element_rect("e1", timeout_s=2) is None        # plain ids are the latest look only
        walker._walk_map = {"e2": FakeComElement((0, 0, 5, 5), offscreen=True)}
        assert walker.element_rect("e2", timeout_s=2) is None        # offscreen: hide the mark
        for _ in range(walker.MAX_PINS + 2):
            walker._walk_map = {"e3": FakeComElement((0, 0, 9, 9))}
            walker.pin_element("e3")
        assert len(walker._pins) == walker.MAX_PINS and key not in walker._pins
    finally:
        walker.shutdown()
