"""Real-time behaviour: acting while Claude is still writing, the mouse taking over, hands-free talk,
and the two text surfaces."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import anthropic
import httpx2
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_agent_loop import FakePerception, FakeSession, RecordingUI, _sse

import agent as agent_mod
import os_control as osc
from config import SkyfallConfig


# ------------------------------------------------------------ streamed actions
def test_action_stream_yields_each_action_as_soon_as_it_is_complete() -> None:
    doc = json.dumps({"stop_condition": "a {tricky} \"one\" ]", "actions": [
        {"type": "hotkey", "keys": ["ctrl", "l"]},
        {"type": "type", "text": "say \"hi\" {not json} [x]\n"},
        {"type": "click", "element_id": "e4"}], "expect_change": True})
    parser = agent_mod.ActionStream()
    seen: list[tuple[int, dict[str, Any]]] = []
    for i, ch in enumerate(doc):                       # the worst case: one character per delta
        for item in parser.feed(ch):
            seen.append((i, item))
    assert [item["type"] for _i, item in seen] == ["hotkey", "type", "click"]
    assert seen[1][1]["text"] == "say \"hi\" {not json} [x]\n"
    assert seen[0][0] < doc.index("say")                # out before the next one was even written


def _streamed_message(model: str, actions: list[dict[str, Any]], pieces: int = 7) -> bytes:
    raw = json.dumps({"actions": actions, "stop_condition": "done"})
    step = max(1, len(raw) // pieces)
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": {
            "id": "msg_x", "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {
            "type": "tool_use", "id": "toolu_1", "name": "execute_actions", "input": {}}}]
    events += [{"type": "content_block_delta", "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": raw[i:i + step]}}
               for i in range(0, len(raw), step)]
    events += [{"type": "content_block_stop", "index": 0},
               {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 30}},
               {"type": "message_stop"}]
    return _sse(events)


class LiveUI(RecordingUI):
    def __init__(self) -> None:
        super().__init__()
        self.added: list[str] = []

    def plan_add(self, label: str) -> None:
        self.added.append(label)


def _live_agent(monkeypatch: pytest.MonkeyPatch, actions: list[dict[str, Any]]) -> tuple[Any, LiveUI, list[Any]]:
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, CONFIRM_DESTRUCTIVE=False, MAX_TURNS=1)
    ui = LiveUI()
    ag = agent_mod.SkyfallAgent(cfg, FakePerception(), ui, FakeSession())
    pressed: list[Any] = []
    inp = ag.executor.input
    monkeypatch.setattr(inp, "wait_for_physical_modifiers_released", lambda *a: True)
    monkeypatch.setattr(inp, "hotkey", lambda keys: pressed.append(("hotkey", tuple(keys))))
    monkeypatch.setattr(inp, "type_text", lambda text: pressed.append(("type", text)))
    monkeypatch.setattr(inp, "_sleep", lambda ms: None)
    monkeypatch.setattr(ag.perception, "uia", type("U", (), {"focused": lambda self: None})(), raising=False)

    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=_streamed_message(cfg.FAST_MODEL, actions))

    ag.client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    return ag, ui, pressed


def test_actions_run_while_streaming_and_are_not_repeated(monkeypatch: pytest.MonkeyPatch) -> None:
    actions = [{"type": "hotkey", "keys": ["ctrl", "l"]}, {"type": "type", "text": "github.com\n"},
               {"type": "hotkey", "keys": ["ctrl", "t"]}]
    ag, ui, pressed = _live_agent(monkeypatch, actions)
    ag.run_task("open github")
    assert pressed == [("hotkey", ("ctrl", "l")), ("type", "github.com\n"), ("hotkey", ("ctrl", "t"))]
    assert ui.added == ["Press Ctrl+L", "Type “github.com⏎”", "Press Ctrl+T"]


def test_a_bad_action_mid_stream_stops_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    actions = [{"type": "hotkey", "keys": ["ctrl", "l"]}, {"type": "click"},          # click without a target
               {"type": "hotkey", "keys": ["ctrl", "t"]}]
    ag, _ui, pressed = _live_agent(monkeypatch, actions)
    ag.run_task("do it")
    assert pressed == [("hotkey", ("ctrl", "l"))]


def test_streaming_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    actions = [{"type": "hotkey", "keys": ["ctrl", "l"]}]
    ag, ui, pressed = _live_agent(monkeypatch, actions)
    object.__setattr__(ag, "cfg", SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, STREAM_ACTIONS=False,
                                                 CONFIRM_DESTRUCTIVE=False, MAX_TURNS=1))
    ag.run_task("x")
    assert pressed == [("hotkey", ("ctrl", "l"))] and ui.added == []
    assert osc.ABORT_EVENT.is_set() is False
