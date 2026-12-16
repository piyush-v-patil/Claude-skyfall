"""Mouse wins: moving the mouse during a task pauses it, and "continue" picks it up again."""

from __future__ import annotations

import json
import os
import sys
import time
import types
from typing import Any

import anthropic
import httpx2
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_agent_loop import FakePerception, FakeSession, RecordingUI, _check_api_rules, _message
from test_realtime import _streamed_message

import agent as agent_mod
import main
import os_control as osc
from config import SkyfallConfig


@pytest.fixture(autouse=True)
def _clean_events():  # noqa: ANN202
    osc.TAKEOVER_EVENT.clear()
    osc.ABORT_EVENT.clear()
    yield
    osc.TAKEOVER_EVENT.clear()
    osc.ABORT_EVENT.clear()


# ------------------------------------------------------------- the watcher
class Pointer:
    def __init__(self, x: int = 500, y: int = 500) -> None:
        self.at = (x, y)

    def __call__(self) -> tuple[int, int]:
        return self.at


def _watch() -> tuple[osc.CursorWatch, Pointer, Any]:
    pointer = Pointer()
    inp = types.SimpleNamespace(expected_pos=None, moved_at=0.0)
    watch = osc.CursorWatch(inp, pos=pointer)  # type: ignore[arg-type]
    watch._baseline = pointer()
    return watch, pointer, inp


def test_skyfalls_own_moves_do_not_count() -> None:
    watch, pointer, inp = _watch()
    assert not watch.check()
    inp.expected_pos, inp.moved_at = (900, 300), time.monotonic()      # Skyfall moved the pointer
    pointer.at = (900, 300)
    assert not watch.check()
    pointer.at = (905, 303)                                              # jitter is not a takeover
    inp.moved_at = 0.0
    assert not watch.check()


def test_a_real_move_is_a_takeover() -> None:
    watch, pointer, inp = _watch()
    pointer.at = (560, 500)
    assert watch.check()
    inp.expected_pos, inp.moved_at = (200, 200), time.monotonic()
    pointer.at = (600, 600)
    assert not watch.check()                                             # still inside Skyfall's grace
    inp.moved_at = time.monotonic() - 1
    assert watch.check()


def test_pause_and_resume_rebaseline() -> None:
    watch, pointer, _inp = _watch()
    watch.pause()
    pointer.at = (100, 900)                                              # clicking Allow / Deny
    assert not watch.check()
    watch.resume()
    assert not watch.check()                                             # where it is now is the new rest
    watch._settle_until = time.monotonic() - 1                           # the hand has come to rest
    pointer.at = (200, 900)
    assert watch.check()


def test_watcher_sets_the_event_and_calls_back() -> None:
    pointer = Pointer()
    inp = types.SimpleNamespace(expected_pos=None, moved_at=0.0)
    called: list[bool] = []
    watch = osc.CursorWatch(inp, on_takeover=lambda: called.append(True), pos=pointer)  # type: ignore[arg-type]
    watch.start()
    try:
        pointer.at = (900, 900)
        end = time.monotonic() + 2
        while not called and time.monotonic() < end:
            time.sleep(0.01)
        assert called and osc.TAKEOVER_EVENT.is_set()
    finally:
        watch.stop()


def test_takeover_interrupts_sleeps_and_checks() -> None:
    osc.TAKEOVER_EVENT.set()
    with pytest.raises(osc.TookOverError):
        osc.InputController.check_abort()
    with pytest.raises(osc.TookOverError):
        osc.InputController._sleep(5)
    assert issubclass(osc.TookOverError, osc.AbortedError)


# ---------------------------------------------------------------- the task
def _agent(monkeypatch: pytest.MonkeyPatch, replies: list[bytes]) -> tuple[Any, list[Any], list[dict[str, Any]]]:
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, CONFIRM_DESTRUCTIVE=False, MAX_TURNS=2)
    ag = agent_mod.SkyfallAgent(cfg, FakePerception(), RecordingUI(), FakeSession())
    pressed: list[Any] = []
    inp = ag.executor.input
    monkeypatch.setattr(inp, "wait_for_physical_modifiers_released", lambda *a: True)
    monkeypatch.setattr(inp, "_sleep", lambda ms: osc.InputController.check_abort())

    def hotkey(keys: list[str]) -> None:
        pressed.append(tuple(keys))
        osc.TAKEOVER_EVENT.set()                     # the user grabs the mouse right after the first key

    monkeypatch.setattr(inp, "hotkey", hotkey)
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=replies[min(len(requests), len(replies)) - 1])

    ag.client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    return ag, pressed, requests


def test_moving_the_mouse_pauses_and_continue_resumes(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SkyfallConfig(USE_GPU=False)
    actions = [{"type": "hotkey", "keys": ["ctrl", "l"]}, {"type": "hotkey", "keys": ["ctrl", "t"]}]
    ag, pressed, requests = _agent(monkeypatch, [
        _streamed_message(cfg.FAST_MODEL, actions),
        _message(cfg.FAST_MODEL, [{"type": "text", "text": "Done, the tab is open."}], "end_turn")])
    out = ag.run_task("open a new tab")
    assert out.status == "paused" and "moved the mouse" in out.message
    assert pressed == [("ctrl", "l")]                                   # nothing after the takeover
    assert ag.ui.states[-1] == "question"
    assert not osc.TAKEOVER_EVENT.is_set()                              # never leaks into the next task
    assert all("open a new tab" not in r for r in ag._recent)

    out = ag.run_task("continue")
    assert out.status == "done"
    body = requests[-1]
    _check_api_rules(body)
    msgs = body["messages"]
    # Claude's half-written reply is gone: the same first turn now says what already ran, then "continue".
    assert [m["role"] for m in msgs] == ["user"]
    texts = [b.get("text", "") for b in msgs[0]["content"] if b.get("type") == "text"]
    assert any("open a new tab" in t for t in texts)
    assert any("Already done before the pause: Press Ctrl+L" in t for t in texts)
    assert any("continue" in t for t in texts)


def test_pause_mid_batch_answers_the_open_tool_call(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SkyfallConfig(USE_GPU=False)
    actions = [{"type": "hotkey", "keys": ["ctrl", "l"]}, {"type": "hotkey", "keys": ["ctrl", "t"]}]
    ag, pressed, requests = _agent(monkeypatch, [
        _streamed_message(cfg.FAST_MODEL, actions),
        _message(cfg.FAST_MODEL, [{"type": "text", "text": "Done."}], "end_turn")])
    object.__setattr__(ag, "cfg", SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, CONFIRM_DESTRUCTIVE=False,
                                                 MAX_TURNS=2, STREAM_ACTIONS=False))
    assert ag.run_task("open a new tab").status == "paused" and pressed == [("ctrl", "l")]
    assert ag.run_task("continue").status == "done"
    body = requests[-1]
    _check_api_rules(body)
    msgs = body["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]   # same conversation, roles alternate
    last = msgs[-1]["content"]
    assert last[0]["type"] == "tool_result" and last[0]["is_error"]
    assert "moved the mouse" in json.dumps(last[0])
    assert any(b.get("type") == "text" and "continue" in b.get("text", "") for b in last)


def test_takeover_while_claude_is_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SkyfallConfig(USE_GPU=False)
    ag, pressed, _requests = _agent(monkeypatch, [
        _streamed_message(cfg.FAST_MODEL, [{"type": "hotkey", "keys": ["ctrl", "l"]}])])
    real_call = ag._call_once

    def call_after_move(*a: Any, **k: Any) -> Any:
        osc.TAKEOVER_EVENT.set()                     # moved while waiting for the first token
        return real_call(*a, **k)

    monkeypatch.setattr(ag, "_call_once", call_after_move)
    out = ag.run_task("open a new tab")
    assert out.status == "paused" and pressed == []


def test_closed_stream_after_a_takeover_is_a_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    ag, _pressed, _requests = _agent(monkeypatch, [b""])

    def dropped(*_a: Any, **_k: Any) -> Any:
        osc.TAKEOVER_EVENT.set()
        raise anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))

    monkeypatch.setattr(ag, "_call_once", dropped)
    assert ag.run_task("x").status == "paused"


def test_paused_is_announced_with_a_chime_only() -> None:
    said: list[Any] = []
    shown: list[Any] = []
    app = types.SimpleNamespace(
        cfg=types.SimpleNamespace(NOTIFY_TOASTS=True),
        speaker=types.SimpleNamespace(say=lambda text, sound=None: said.append((text, sound))),
        ui=types.SimpleNamespace(notify=lambda *a: shown.append(a)))
    main.SkyfallApp._announce_outcome(app, "paused", agent_mod.PAUSED_MESSAGE, "open a tab")
    assert said == [("", "attention")] and shown == []


def test_watch_is_paused_around_confirmations() -> None:
    events: list[str] = []
    cfg = SkyfallConfig(USE_GPU=False, CONFIRM_DESTRUCTIVE=True)

    class UI(agent_mod.NullUI):
        def confirm(self, title: str, detail: str, timeout_s: float) -> bool:
            events.append("confirm")
            return True

    ex = agent_mod.ActionExecutor(cfg, types.SimpleNamespace(uia=None), UI())
    ex.input = types.SimpleNamespace(held_modifiers=set)  # type: ignore[assignment]
    ex.cursor_watch = types.SimpleNamespace(pause=lambda: events.append("pause"),  # type: ignore[assignment]
                                            resume=lambda: events.append("resume"))
    step = agent_mod.ActionStep(type="hotkey", keys=["alt", "f4"])
    obs = types.SimpleNamespace(window_title="Notes")
    assert ex._confirm_if_risky(step, obs, "", "")  # type: ignore[arg-type]
    assert events == ["pause", "confirm", "resume"]


def test_moving_the_hand_away_after_allow_is_not_a_takeover() -> None:
    pos = [(100, 100)]
    inp = osc.InputController()
    watch = osc.CursorWatch(inp, pos=lambda: pos[0])
    watch._baseline = pos[0]
    watch.pause()
    pos[0] = (900, 500)                       # clicks Allow on the prompt
    watch.resume()
    pos[0] = (1300, 700)                      # ...and moves the hand away
    assert not watch.check()
    watch._settle_until = time.monotonic() - 1  # the settle time is over: the hand is at rest here
    assert not watch.check()
    pos[0] = (1500, 900)                      # a real move later still counts
    assert watch.check()
