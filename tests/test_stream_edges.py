"""Streamed actions at the edges: a reply cut off by max_tokens, a server-side fallback that takes over
mid-reply, and a batch longer than the limit. Each must report exactly what ran, never run anything
twice, and leave the next request valid."""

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

from test_agent_loop import FakePerception, FakeSession, RecordingUI, _check_api_rules, _sse

import agent as agent_mod
from config import SkyfallConfig

MODEL = "claude-haiku-5-5"


def _start(msg_id: str = "m1") -> dict[str, Any]:
    return {"type": "message_start", "message": {
        "id": msg_id, "type": "message", "role": "assistant", "model": MODEL, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 1}}}


def _end(stop: str) -> list[dict[str, Any]]:
    return [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
             "usage": {"output_tokens": 30}}, {"type": "message_stop"}]


def _tool(index: int, tool_id: str, raw: str, chunk: int = 9) -> list[dict[str, Any]]:
    ev: list[dict[str, Any]] = [{"type": "content_block_start", "index": index, "content_block": {
        "type": "tool_use", "id": tool_id, "name": "execute_actions", "input": {}}}]
    ev += [{"type": "content_block_delta", "index": index,
            "delta": {"type": "input_json_delta", "partial_json": raw[i:i + chunk]}}
           for i in range(0, len(raw), chunk)]
    ev.append({"type": "content_block_stop", "index": index})
    return ev


def _fallback(index: int) -> list[dict[str, Any]]:
    return [{"type": "content_block_start", "index": index, "content_block": {
        "type": "fallback", "from": {"model": MODEL}, "to": {"model": "claude-sonnet-5"}}},
        {"type": "content_block_stop", "index": index}]


def _text_reply() -> bytes:
    return _sse([_start("m2"),
                 {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                 {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Done."}},
                 {"type": "content_block_stop", "index": 0}, *_end("end_turn")])


class UI(RecordingUI):
    def __init__(self, log: list[Any]) -> None:
        super().__init__()
        self.log = log

    def input_active(self, on: bool) -> None:
        self.log.append(("input_active", on))

    def plan_add(self, label: str) -> None:
        pass


def _agent(monkeypatch: pytest.MonkeyPatch, replies: list[bytes]) -> tuple[Any, list[Any], list[dict[str, Any]]]:
    log: list[Any] = []
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, CONFIRM_DESTRUCTIVE=False, MAX_TURNS=len(replies))
    ag = agent_mod.SkyfallAgent(cfg, FakePerception(), UI(log), FakeSession())
    inp = ag.executor.input
    monkeypatch.setattr(inp, "wait_for_physical_modifiers_released", lambda *a: True)
    monkeypatch.setattr(inp, "hotkey", lambda keys: log.append(("hotkey", tuple(keys))))
    monkeypatch.setattr(inp, "type_text", lambda text: log.append(("type", text)))
    monkeypatch.setattr(inp, "_sleep", lambda ms: None)
    monkeypatch.setattr(inp, "release_all", lambda: log.append(("release_all",)))
    monkeypatch.setattr(ag.perception, "uia", type("U", (), {"focused": lambda self: None})(), raising=False)
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        log.append(("request", len(bodies)))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=replies[min(len(bodies), len(replies)) - 1])

    ag.client = anthropic.Anthropic(api_key="t", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    return ag, log, bodies


def _results(body: dict[str, Any]) -> dict[str, str]:
    """tool_use_id -> the text Skyfall sent back, for the last user message; checks pairing too."""
    assistant = body["messages"][-2]
    uses = [b["id"] for b in assistant["content"] if b["type"] == "tool_use"]
    results = {b["tool_use_id"]: " ".join(c["text"] for c in b["content"] if c["type"] == "text")
               for b in body["messages"][-1]["content"] if b["type"] == "tool_result"}
    assert sorted(uses) == sorted(results), (uses, list(results))      # exactly one result per tool_use
    return results


# ------------------------------------------------------------------ max_tokens
def test_cut_off_reply_reports_what_ran_and_releases_input(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = json.dumps({"actions": [{"type": "hotkey", "keys": ["ctrl", "l"]},
                                  {"type": "type", "text": "github.com\n"},
                                  {"type": "type", "text": "and more text that never finishes"}],
                      "stop_condition": "done"})
    raw = raw[:raw.index("and more")]                        # cut off in the middle of the third action
    first = _sse([_start(), *_tool(0, "toolu_A", raw), *_end("max_tokens")])
    ag, log, bodies = _agent(monkeypatch, [first, _text_reply()])
    out = ag.run_task("open github")
    assert out.status == "done"
    assert [e for e in log if e[0] in ("hotkey", "type")] == [("hotkey", ("ctrl", "l")), ("type", "github.com\n")]
    text = _results(bodies[1])["toolu_A"]
    assert "2 action(s) already ran" in text and "Don't repeat" in text
    # The run was closed before Claude was asked again: keys released, capsule clickable.
    before_second = log[:log.index(("request", 2))]
    assert ("release_all",) in before_second and ("input_active", False) in before_second
    assert ag._live == {}
    _check_api_rules(bodies[1])


# ------------------------------------------------------------------ fallback
def _fallback_reply(declined_raw: str) -> bytes:
    served = json.dumps({"actions": [{"type": "hotkey", "keys": ["ctrl", "t"]}], "stop_condition": "x"})
    return _sse([_start(), *_tool(0, "toolu_old", declined_raw), *_fallback(1), *_tool(2, "toolu_new", served),
                 *_end("tool_use")])


def test_fallback_after_a_declined_action_ran_does_not_act_on_a_stale_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    declined = json.dumps({"actions": [{"type": "hotkey", "keys": ["ctrl", "l"]}, {"type": "type", "text": "x"}]})
    declined = declined[:declined.index('{"type": "type"')]          # one finished action, then the decline
    ag, log, bodies = _agent(monkeypatch, [_fallback_reply(declined), _text_reply()])
    ag.run_task("x")
    assert [e for e in log if e[0] in ("hotkey", "type")] == [("hotkey", ("ctrl", "l"))]
    assistant = bodies[1]["messages"][-2]
    assert [b["type"] for b in assistant["content"]] == ["fallback", "tool_use"]   # declined tool_use left out
    results = _results(bodies[1])
    assert list(results) == ["toolu_new"]
    assert "Not run" in results["toolu_new"] and "1 action(s) already ran" in results["toolu_new"]
    _check_api_rules(bodies[1])


def test_fallback_before_any_action_ran_streams_the_new_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    declined = json.dumps({"actions": [{"type": "hotkey", "keys": ["ctrl", "l"]}]})[:15]   # nothing finished
    ag, log, bodies = _agent(monkeypatch, [_fallback_reply(declined), _text_reply()])
    ag.run_task("x")
    assert [e for e in log if e[0] in ("hotkey", "type")] == [("hotkey", ("ctrl", "t"))]
    results = _results(bodies[1])
    assert list(results) == ["toolu_new"] and "Not run" not in results["toolu_new"]
    _check_api_rules(bodies[1])


def test_split_at_fallback_follows_the_echo_rules() -> None:
    content = [
        {"type": "thinking", "thinking": "", "signature": "s"},
        {"type": "text", "text": "Opening"},
        {"type": "server_tool_use", "id": "srv1", "name": "web_search", "input": {}},
        {"type": "web_search_tool_result", "tool_use_id": "srv1", "content": []},
        {"type": "server_tool_use", "id": "srv2", "name": "web_search", "input": {}},      # unpaired
        {"type": "tool_use", "id": "t1", "name": "execute_actions", "input": {}},
        {"type": "mystery_internal"},
        {"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}},
        {"type": "thinking", "thinking": "", "signature": "s2"},
        {"type": "tool_use", "id": "t2", "name": "execute_actions", "input": {}},
    ]
    echo, boundary = agent_mod.split_at_fallback(content)
    assert boundary == 7
    assert [b["type"] for b in echo] == ["text", "server_tool_use", "web_search_tool_result", "fallback",
                                         "thinking", "tool_use"]
    assert echo[1]["id"] == "srv1" and echo[-1]["id"] == "t2"
    plain = [{"type": "text", "text": "hi"}, {"type": "tool_use", "id": "t", "name": "x", "input": {}}]
    assert agent_mod.split_at_fallback(plain) == (plain, -1)


# ------------------------------------------------------------------ batch limit
def test_streaming_stops_at_the_batch_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = json.dumps({"actions": [{"type": "hotkey", "keys": ["f5"]}] * 18, "stop_condition": "x"})
    first = _sse([_start(), *_tool(0, "toolu_A", raw), *_end("tool_use")])
    ag, log, bodies = _agent(monkeypatch, [first, _text_reply()])
    ag.run_task("refresh a lot")
    assert len([e for e in log if e[0] == "hotkey"]) == agent_mod.MAX_BATCH_ACTIONS
    text = _results(bodies[1])["toolu_A"]
    assert "Invalid action batch" in text and f"{agent_mod.MAX_BATCH_ACTIONS} action(s) already ran" in text
    _check_api_rules(bodies[1])
