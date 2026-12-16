"""Offline end-to-end test of SkyfallAgent.run_task.

A mock HTTP transport replays real Messages-API SSE streams, so the whole loop
runs (request building, streaming parse, batch validation, execution hand-off,
re-observation, pruning, finish) without network access or an API key.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import anthropic
import httpx2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent as agent_mod
import os_control as osc
from config import SkyfallConfig
from perception import Observation, UIElement, encode_webp


def _sse(events: list[dict[str, Any]]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def _message(model: str, blocks: list[dict[str, Any]], stop: str) -> bytes:
    events: list[dict[str, Any]] = [{"type": "message_start", "message": {
        "id": "msg_x", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 1, "cache_read_input_tokens": 2400,
                  "cache_creation_input_tokens": 0}}}]
    for i, b in enumerate(blocks):
        if b["type"] == "text":
            events.append({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            events.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "text_delta", "text": b["text"]}})
        else:
            events.append({"type": "content_block_start", "index": i, "content_block": {
                "type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}})
            events.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "input_json_delta", "partial_json": json.dumps(b["input"])}})
        events.append({"type": "content_block_stop", "index": i})
    events.append({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                   "usage": {"output_tokens": 42}})
    events.append({"type": "message_stop"})
    return _sse(events)


class FakeGrabber:
    def acquire_active(self) -> None: ...
    def release_active(self) -> None: ...


class FakePerception:
    def __init__(self) -> None:
        self.grabber = FakeGrabber()
        self.calls = 0
        self.image = encode_webp(np.full((36, 64, 3), 40, np.uint8), 75, 0)

    def observe(self, **kwargs: Any) -> Observation:
        self.calls += 1
        mon = osc.Monitor(0, r"\\.\DISPLAY1", osc.Rect(0, 0, 3840, 2160), osc.Rect(0, 0, 3840, 2100), True)
        return Observation(seq=self.calls, captured_ms=0.0, monitor=mon, frame=np.zeros((4, 4, 3), np.uint8),
                           image=self.image, img_w=1568, img_h=882, fg_hwnd=7, window_title="New Tab - Edge",
                           process="msedge.exe",
                           elements=[UIElement("e1", "Edit", "Address and search bar",
                                               osc.Rect(400, 60, 1600, 100))],
                           settle_ms=85.0, changed=True if kwargs.get("baseline") is not None else None)


class FakeExecutor:
    def __init__(self) -> None:
        self.batches: list[agent_mod.ActionBatch] = []

    def run(self, batch: agent_mod.ActionBatch, obs: Observation) -> list[agent_mod.StepResult]:
        self.batches.append(batch)
        return [agent_mod.StepResult(i, s.type, True, "ok", (1000, 80), obs.native_to_image(1000, 80))
                for i, s in enumerate(batch.actions)]


class RecordingUI(agent_mod.NullUI):
    def __init__(self) -> None:
        self.states: list[str] = []
        self.text = ""
        self.plans: list[list[str]] = []

    def state(self, name: str, info: dict[str, Any]) -> None:
        self.states.append(name)

    def stream_text(self, delta: str) -> None:
        self.text += delta

    def plan(self, labels: list[str]) -> None:
        self.plans.append(labels)


class FakeSession:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def event(self, kind: str, **data: Any) -> None:
        self.records.append({"event": kind, **data})

    def turn(self, m: Any) -> None:
        self.records.append({"event": "turn", **m.to_record()})

    def save_annotated_frame(self, *a: Any, **k: Any) -> None: ...


def test_run_task_end_to_end(monkeypatch: Any) -> None:
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, MAX_HISTORY_IMAGES=2)
    requests: list[dict[str, Any]] = []
    headers: list[dict[str, str]] = []
    turn1 = _message(cfg.FAST_MODEL, [
        {"type": "text", "text": "Searching the weather"},
        {"type": "tool_use", "id": "toolu_1", "name": "execute_actions", "input": {
            "actions": [{"type": "click", "element_id": "e1"},
                        {"type": "type", "text": "weather in Pune"},
                        {"type": "hotkey", "keys": ["enter"]}],
            "stop_condition": "search results visible"}}], "tool_use")
    turn2 = _message(cfg.FAST_MODEL, [
        {"type": "tool_use", "id": "toolu_2", "name": "finish",
         "input": {"status": "done", "message": "Pune is 24 °C and sunny."}}], "tool_use")
    responses = [turn1, turn2]

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        headers.append(dict(request.headers))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=responses.pop(0))

    session = FakeSession()
    ui = RecordingUI()
    perception = FakePerception()
    ag = agent_mod.SkyfallAgent(cfg, perception, ui, session)  # type: ignore[arg-type]
    ag.client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
                                    max_retries=0)
    fake_exec = FakeExecutor()
    ag.executor = fake_exec  # type: ignore[assignment]

    outcome = ag.run_task("what's the weather in Pune")

    assert outcome.status == "done", outcome
    assert outcome.message == "Pune is 24 °C and sunny."
    assert len(fake_exec.batches) == 1 and len(fake_exec.batches[0].actions) == 3
    assert ui.text.startswith("Searching the weather")
    assert ui.plans == [["Click “Address and search bar”", "Type “weather in Pune”", "Press Enter"]]
    assert "done" in ui.states

    # Request shape: cached static prefix, drop_block binding, betas, webp image, auto-caching.
    first = requests[0]
    assert first["model"] == cfg.FAST_MODEL
    assert first["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert first["cache_control"] == {"type": "ephemeral"}
    assert first["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}
    assert first["output_config"] == {"effort": "low"}
    assert first["stream"] is True
    assert "thinking-binding-controls-2026-08-01" in headers[0].get("anthropic-beta", "")
    assert "fallbacks" not in first  # Haiku: no server-side fallback
    img = first["messages"][0]["content"][0]
    assert img["type"] == "image" and img["source"]["media_type"] == "image/webp"
    assert any(t.get("eager_input_streaming") for t in first["tools"])

    # Second request carries the tool_result with the new observation attached.
    second = requests[1]
    tr = second["messages"][-1]["content"][0]
    assert tr["type"] == "tool_result" and tr["tool_use_id"] == "toolu_1"
    kinds = [b["type"] for b in tr["content"]]
    assert kinds == ["text", "image", "text"]
    # The fake UI table is identical to turn 0's, so it is referenced instead of sent again.
    assert tr["content"][2]["text"].startswith(("<screen_context", "[UI context unchanged since turn 0"))

    turns = [r for r in session.records if r["event"] == "turn"]
    assert len(turns) == 2 and turns[0]["cache_hit_pct"] > 90


def test_reasoning_route_sends_fallbacks(monkeypatch: Any) -> None:
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False)
    seen: list[dict[str, Any]] = []
    hdrs: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        hdrs.append(request.headers.get("anthropic-beta", ""))
        body = _message(cfg.REASONING_MODEL, [{"type": "text", "text": "Which file should I use?"}], "end_turn")
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    ag = agent_mod.SkyfallAgent(cfg, FakePerception(), RecordingUI(), FakeSession())  # type: ignore[arg-type]
    ag.client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
                                    max_retries=0)
    out = ag.run_task("copy the totals from excel then paste them into the report")
    assert out.status == "needs_user"
    assert seen[0]["model"] == cfg.REASONING_MODEL
    assert seen[0]["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in hdrs[0]
    assert seen[0]["output_config"] == {"effort": "medium"}


def _check_api_rules(body: dict[str, Any]) -> None:
    """Rules the Messages API enforces on user turns that carry tool results."""
    for n, msg in enumerate(body["messages"]):
        if msg["role"] != "user" or not isinstance(msg["content"], list):
            continue
        kinds = [b["type"] for b in msg["content"]]
        if "tool_result" in kinds:
            first_other = next((i for i, k in enumerate(kinds) if k != "tool_result"), len(kinds))
            assert all(k != "tool_result" for k in kinds[first_other:]), \
                f"messages.{n}: tool_result after other content"
        for b in msg["content"]:
            if b["type"] == "tool_result" and b.get("is_error"):
                assert all(c["type"] == "text" for c in b["content"]), \
                    f"messages.{n}: is_error tool_result must hold text only, got {[c['type'] for c in b['content']]}"


class FailingExecutor(FakeExecutor):
    def run(self, batch: agent_mod.ActionBatch, obs: Observation) -> list[agent_mod.StepResult]:
        self.batches.append(batch)
        return [agent_mod.StepResult(0, batch.actions[0].type, False, "element not found", None, None)]


def test_failed_batch_keeps_the_screenshot_out_of_the_error_result(monkeypatch: Any) -> None:
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, MAX_HISTORY_IMAGES=2)
    requests: list[dict[str, Any]] = []
    turn1 = _message(cfg.FAST_MODEL, [{"type": "tool_use", "id": "toolu_1", "name": "execute_actions", "input": {
        "actions": [{"type": "click", "element_id": "e1"}], "stop_condition": "menu open"}}], "tool_use")
    turn2 = _message(cfg.FAST_MODEL, [{"type": "tool_use", "id": "toolu_2", "name": "finish",
                                       "input": {"status": "done", "message": "Done."}}], "tool_use")
    responses = [turn1, turn2]

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        requests.append(body)
        _check_api_rules(body)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=responses.pop(0))

    ag = agent_mod.SkyfallAgent(cfg, FakePerception(), RecordingUI(), FakeSession())  # type: ignore[arg-type]
    ag.client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
                                    max_retries=0)
    ag.executor = FailingExecutor()  # type: ignore[assignment]

    outcome = ag.run_task("open the menu")

    assert outcome.status == "done", outcome
    last = requests[1]["messages"][-1]["content"]
    assert last[0]["type"] == "tool_result" and last[0]["is_error"] is True
    assert [c["type"] for c in last[0]["content"]] == ["text", "text"]           # result + screen context
    assert [b["type"] for b in last[1:]] == ["image"]                            # the screenshot still goes


def _final_batch_task(executor: FakeExecutor, changed: bool = True) -> tuple[Any, list[dict[str, Any]]]:
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, MAX_HISTORY_IMAGES=2)
    requests: list[dict[str, Any]] = []
    turn1 = _message(cfg.FAST_MODEL, [{"type": "tool_use", "id": "toolu_1", "name": "execute_actions", "input": {
        "actions": [{"type": "hotkey", "keys": ["win"]}, {"type": "type", "text": "notepad"},
                    {"type": "hotkey", "keys": ["enter"]}],
        "stop_condition": "Notepad open", "final": True, "final_message": "Done."}}], "tool_use")
    turn2 = _message(cfg.FAST_MODEL, [{"type": "tool_use", "id": "toolu_2", "name": "finish",
                                       "input": {"status": "done", "message": "Done after a look."}}], "tool_use")
    responses = [turn1, turn2]

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        requests.append(body)
        _check_api_rules(body)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=responses.pop(0))

    perception = FakePerception()
    if not changed:
        original = perception.observe

        def unchanged(**kwargs: Any) -> Observation:
            obs = original(**kwargs)
            return obs.__class__(**{**obs.__dict__, "changed": False}) if kwargs.get("baseline") else obs

        perception.observe = unchanged  # type: ignore[method-assign]
    ag = agent_mod.SkyfallAgent(cfg, perception, RecordingUI(), FakeSession())  # type: ignore[arg-type]
    ag.client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
                                    max_retries=0)
    ag.executor = executor  # type: ignore[assignment]
    return ag.run_task("open notepad"), requests


def test_final_batch_finishes_without_another_model_call() -> None:
    outcome, requests = _final_batch_task(FakeExecutor())
    assert outcome.status == "done" and outcome.message == "Done."
    assert len(requests) == 1                                   # the round trip that used to say "Done" is gone


def test_final_batch_that_fails_or_changes_nothing_goes_back_to_the_model() -> None:
    outcome, requests = _final_batch_task(FailingExecutor())
    assert len(requests) == 2 and outcome.message == "Done after a look."
    outcome, requests = _final_batch_task(FakeExecutor(), changed=False)
    assert len(requests) == 2 and outcome.message == "Done after a look."


def test_tool_schema_offers_final() -> None:
    schema = next(t for t in agent_mod.TOOLS if t["name"] == "execute_actions")["input_schema"]
    assert {"final", "final_message"} <= set(schema["properties"])
    assert "Finishing in the same step" in agent_mod.system_prompt("brief")


def test_denial_stops_remaining_tool_calls(monkeypatch: Any) -> None:
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False)
    ui = RecordingUI()
    ag = agent_mod.SkyfallAgent(cfg, FakePerception(), ui, FakeSession())
    calls = []
    released = []
    monkeypatch.setattr(ag.executor.input, "release_all", lambda: released.append(True))
    monkeypatch.setattr(ag.executor.input, "hotkey", calls.append)

    def handler(_request: httpx2.Request) -> httpx2.Response:
        body = _message(cfg.FAST_MODEL, [
            {"type": "tool_use", "id": f"toolu_{i}", "name": "execute_actions",
             "input": {"actions": [{"type": "hotkey", "keys": keys}], "stop_condition": "done"}}
            for i, keys in enumerate([["alt", "f4"], ["enter"]])
        ], "tool_use")
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    ag.client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    out = ag.run_task("close this window")
    assert out.status == "stopped"
    assert len(ui.plans) == 1
    assert not calls
    assert released == [True]


def test_abort_during_initial_capture_is_preserved() -> None:
    perception = FakePerception()
    ag = agent_mod.SkyfallAgent(SkyfallConfig(USE_GPU=False), perception, RecordingUI(), FakeSession())
    try:
        ag.abort()
        assert ag.run_task("open Claude").status == "stopped"
        assert perception.calls == 0
    finally:
        osc.ABORT_EVENT.clear()
        ag.close()
