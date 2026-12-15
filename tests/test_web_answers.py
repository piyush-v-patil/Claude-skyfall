"""Questions answered directly with Claude's web search, instead of driving the browser."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from typing import Any

import anthropic
import httpx2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent as agent_mod
from config import SkyfallConfig
from tests.test_agent_loop import FakeExecutor, FakePerception, FakeSession, RecordingUI, _sse


def _reply(model: str, blocks: list[dict[str, Any]], stop: str, container: str | None = None) -> bytes:
    msg: dict[str, Any] = {"id": "msg_x", "type": "message", "role": "assistant", "model": model, "content": [],
                           "stop_reason": None, "stop_sequence": None,
                           "usage": {"input_tokens": 900, "output_tokens": 1, "cache_read_input_tokens": 2400,
                                     "cache_creation_input_tokens": 0}}
    if container:
        msg["container"] = {"id": container, "expires_at": "2026-12-15T12:00:00Z"}
    events: list[dict[str, Any]] = [{"type": "message_start", "message": msg}]
    for i, b in enumerate(blocks):
        if b["type"] == "text":
            events += [{"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
                       {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": b["text"]}}]
        elif b["type"] in ("tool_use", "server_tool_use"):
            events += [{"type": "content_block_start", "index": i, "content_block": {
                           "type": b["type"], "id": b["id"], "name": b["name"], "input": {}}},
                       {"type": "content_block_delta", "index": i,
                        "delta": {"type": "input_json_delta", "partial_json": json.dumps(b["input"])}}]
        else:                                               # web_search_tool_result arrives whole
            events.append({"type": "content_block_start", "index": i, "content_block": b})
        events.append({"type": "content_block_stop", "index": i})
    events += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                "usage": {"output_tokens": 30}}, {"type": "message_stop"}]
    return _sse(events)


SEARCH = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "weather Pune today"}}
RESULT = {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
    {"type": "web_search_result", "url": "https://weather.example/pune", "title": "Pune weather",
     "encrypted_content": "enc", "page_age": None}]}
ANSWER = {"type": "tool_use", "id": "toolu_9", "name": "finish",
          "input": {"status": "done", "message": "Pune today: sunny, 31 °C, low of 19 °C."}}


def _run(responses: list[Any], **cfg_over: Any) -> tuple[Any, list[dict[str, Any]], FakeExecutor]:
    cfg = dataclasses.replace(SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False), **cfg_over)
    requests: list[dict[str, Any]] = []
    queue = list(responses)

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        item = queue.pop(0)
        if isinstance(item, httpx2.Response):
            return item
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=item)

    ag = agent_mod.SkyfallAgent(cfg, FakePerception(), RecordingUI(), FakeSession())  # type: ignore[arg-type]
    ag.client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
                                    max_retries=0)
    ex = FakeExecutor()
    ag.executor = ex  # type: ignore[assignment]
    return ag.run_task("what's the weather today"), requests, ex


def test_weather_is_answered_in_one_request_without_touching_the_pc() -> None:
    model = SkyfallConfig().FAST_MODEL
    outcome, requests, ex = _run([_reply(model, [SEARCH, RESULT, ANSWER], "tool_use")], USER_LOCATION="Pune, IN")
    assert outcome.status == "done" and outcome.message.startswith("Pune today: sunny")
    assert len(requests) == 1 and ex.batches == []                     # no browser, no extra steps
    web = next(t for t in requests[0]["tools"] if t.get("type", "").startswith("web_search"))
    assert web == {"type": "web_search_20260318", "name": "web_search", "max_uses": 2,
                   "user_location": {"type": "approximate", "country": "IN", "city": "Pune"}}
    intro = requests[0]["messages"][0]["content"][1]["text"]
    assert "Local time:" in intro and "user's location: Pune, IN" in intro
    assert "Never open a browser just to look something up" in requests[0]["system"][0]["text"]


def test_a_paused_search_is_resumed_and_its_container_kept() -> None:
    model = SkyfallConfig().FAST_MODEL
    outcome, requests, _ex = _run([_reply(model, [SEARCH], "pause_turn", container="cntr_1"),
                                   _reply(model, [RESULT, ANSWER], "tool_use")])
    assert outcome.status == "done"
    assert len(requests) == 2
    second = requests[1]
    assert second["messages"][-1]["role"] == "assistant"                # resumed as-is, no new user turn
    assert second["messages"][-1]["content"][0]["type"] == "server_tool_use"
    assert second["container"] == "cntr_1"


def test_if_the_api_rejects_web_search_the_task_still_works() -> None:
    model = SkyfallConfig().FAST_MODEL
    error = httpx2.Response(400, json={"type": "error", "error": {
        "type": "invalid_request_error", "message": "tools.4.web_search: not available for this organization"}})
    answer = _reply(model, [{"type": "tool_use", "id": "toolu_1", "name": "finish",
                             "input": {"status": "done", "message": "Mount Everest is 8,849 m tall."}}], "tool_use")
    outcome, requests, _ex = _run([error, answer])
    assert outcome.status == "done" and "8,849" in outcome.message
    assert any(t.get("name") == "web_search" for t in requests[0]["tools"])
    assert not any(t.get("name") == "web_search" for t in requests[1]["tools"])


def test_web_answers_can_be_turned_off_and_locations_parse() -> None:
    model = SkyfallConfig().FAST_MODEL
    answer = _reply(model, [{"type": "tool_use", "id": "toolu_1", "name": "finish",
                             "input": {"status": "done", "message": "Done."}}], "tool_use")
    _outcome, requests, _ex = _run([answer], WEB_ANSWERS=False)
    assert not any(t.get("name") == "web_search" for t in requests[0]["tools"])
    assert agent_mod.parse_location("Pune, Maharashtra, in") == {
        "country": "IN", "city": "Pune", "region": "Maharashtra"}
    assert agent_mod.parse_location("  ") == {}
    assert "user_location" not in agent_mod.web_search_tool("")
