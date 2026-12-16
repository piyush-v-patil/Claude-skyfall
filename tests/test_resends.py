"""Less resending between steps: no second copy of an unchanged screen or UI table, and keep_warm."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import anthropic
import httpx2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_agent_loop import FailingExecutor, FakeExecutor, FakeSession, RecordingUI, _check_api_rules, _message

import agent as agent_mod
import os_control as osc
from config import SkyfallConfig
from perception import Observation, UIElement, encode_webp


class Perception:
    """Fake perception: the screen changes (or not) as told; the UI table can change too."""

    def __init__(self, changed: bool, new_ui: bool = False) -> None:
        self.grabber = type("G", (), {"acquire_active": lambda s: None, "release_active": lambda s: None})()
        self.image = encode_webp(np.full((36, 64, 3), 40, np.uint8), 75, 0)
        self.changed, self.new_ui, self.calls = changed, new_ui, 0

    def observe(self, **kw: Any) -> Observation:
        self.calls += 1
        mon = osc.Monitor(0, r"\\.\DISPLAY1", osc.Rect(0, 0, 1920, 1080), osc.Rect(0, 0, 1920, 1040), True)
        name = f"Button {self.calls}" if self.new_ui else "Button"
        return Observation(seq=self.calls, captured_ms=0.0, monitor=mon, frame=np.zeros((4, 4, 3), np.uint8),
                           image=self.image, img_w=1568, img_h=882, fg_hwnd=7, window_title="App",
                           process="app.exe", elements=[UIElement("e1", "Button", name, osc.Rect(10, 10, 60, 40))],
                           changed=None if kw.get("baseline") is None else self.changed)


def _run(perception: Perception, executor: Any, actions: list[dict[str, Any]],
         expect_change: bool) -> list[dict[str, Any]]:
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False)
    ag = agent_mod.SkyfallAgent(cfg, perception, RecordingUI(), FakeSession())
    ag.executor = executor
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            blocks = [{"type": "tool_use", "id": "toolu_1", "name": "execute_actions",
                       "input": {"actions": actions, "stop_condition": "x", "expect_change": expect_change}}]
        else:
            blocks = [{"type": "tool_use", "id": "toolu_2", "name": "finish",
                       "input": {"status": "done", "message": "ok"}}]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=_message(cfg.FAST_MODEL, blocks, "tool_use"))

    ag.client = anthropic.Anthropic(api_key="t", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    ag.run_task("hover the button")
    for body in requests:
        _check_api_rules(body)
    return requests


def _last_turn_blocks(body: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for block in body["messages"][-1]["content"]:
        out.append(block)
        if block.get("type") == "tool_result":
            out.extend(block["content"])
    return out


def _images(blocks: list[dict[str, Any]]) -> int:
    return sum(b.get("type") == "image" for b in blocks)


HOVER = [{"type": "move", "x": 10, "y": 10, "source": "vision"}]


def test_unchanged_screen_is_not_sent_again() -> None:
    requests = _run(Perception(changed=False), FakeExecutor(), HOVER, expect_change=False)
    blocks = _last_turn_blocks(requests[1])
    assert _images(blocks) == 0
    texts = [b["text"] for b in blocks if b.get("type") == "text"]
    assert any(t.startswith("[Screen unchanged since the turn-0 screenshot") for t in texts)
    assert any(t.startswith("[UI context unchanged since turn 0") for t in texts)
    # The earlier screenshot it refers to is still in the conversation.
    assert json.dumps(requests[1]["messages"]).count('"type": "image"') == 1


def test_changed_ui_is_sent_even_when_the_picture_is_not() -> None:
    requests = _run(Perception(changed=False, new_ui=True), FakeExecutor(), HOVER, expect_change=False)
    blocks = _last_turn_blocks(requests[1])
    assert _images(blocks) == 0
    assert any(b.get("text", "").startswith("<screen_context") for b in blocks)


def test_a_fresh_screenshot_after_a_change_a_failure_or_looking_again() -> None:
    changed = _run(Perception(changed=True), FakeExecutor(), HOVER, expect_change=True)
    assert _images(_last_turn_blocks(changed[1])) == 1
    expected_but_unchanged = _run(Perception(changed=False), FakeExecutor(), HOVER, expect_change=True)
    assert _images(_last_turn_blocks(expected_but_unchanged[1])) == 1       # e.g. typed text under the threshold
    failed = _run(Perception(changed=False), FailingExecutor(), HOVER, expect_change=False)
    assert _images(_last_turn_blocks(failed[1])) == 1
    look = _run(Perception(changed=False), FakeExecutor(), [{"type": "wait", "ms": 200}], expect_change=False)
    assert _images(_last_turn_blocks(look[1])) == 1


def test_prompt_explains_the_unchanged_notes() -> None:
    prompt = agent_mod.system_prompt()
    assert "[Screen unchanged since the turn-N screenshot" in prompt and "just a wait action" in prompt


# ------------------------------------------------------------------ keep_warm
def _warm_agent(monkeypatch: Any) -> tuple[Any, list[bool]]:
    ag = agent_mod.SkyfallAgent(SkyfallConfig(USE_GPU=False), Perception(True), RecordingUI(), FakeSession())
    calls: list[bool] = []

    def fake_thread(target: Any, kwargs: dict[str, Any], name: str, daemon: bool) -> Any:
        return type("T", (), {"start": lambda self: calls.append(kwargs["cache"])})()

    monkeypatch.setattr(agent_mod.threading, "Thread", fake_thread)
    return ag, calls


def test_keep_warm_only_after_idle_and_at_most_once_a_minute(monkeypatch: Any) -> None:
    ag, calls = _warm_agent(monkeypatch)
    now = time.monotonic()
    ag._last_api_at = now - 10                               # just used: nothing to do
    assert ag.keep_warm() is False and calls == []
    ag._last_api_at = now - 600                              # idle 10 min: refresh the connection
    ag._last_cache_at = now - 600                            # the 1 h cached prompt is still fine
    assert ag.keep_warm() is True and calls == [False]
    assert ag.keep_warm() is False and calls == [False]      # not again within a minute
    ag._last_warm_at = now - 120
    ag._last_cache_at = now - 3500                           # about to expire: re-warm it too
    assert ag.keep_warm() is True and calls == [False, True]


def test_keep_warm_never_runs_during_a_task(monkeypatch: Any) -> None:
    ag, calls = _warm_agent(monkeypatch)
    ag._last_api_at = time.monotonic() - 600
    ag._conversation = agent_mod._Conversation(messages=[], command="x")      # running: no ended_status
    assert ag.keep_warm() is False and calls == []
    ag._conversation.ended_status = "done"
    assert ag.keep_warm() is True


def test_stream_prewarm_is_offline_and_harmless(monkeypatch: Any) -> None:
    sent: list[str] = []
    real = httpx2.MockTransport.handle_request

    def spy(self: Any, request: httpx2.Request) -> httpx2.Response:
        sent.append(str(request.url))
        return real(self, request)

    monkeypatch.setattr(httpx2.MockTransport, "handle_request", spy)
    agent_mod._prewarm_stream_parsing()
    assert sent and all(url.startswith("https://api.anthropic.com/") for url in sent)    # only the fake transport
