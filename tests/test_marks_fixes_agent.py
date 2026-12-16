"""Fixes from the marks review: a cancelled send is reported as such, the command bar stops the task it
interrupts, early start waits for the talk key, guide marks keep the conversation, and an Esc that
answers a prompt is not half of Esc-Esc."""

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

from test_agent_loop import _check_api_rules, _message
from test_marks_agent import FakeInput, FakePerception, FakeSession, MarksUI

import agent as agent_mod
import os_control as osc
import voice_input as vi
from config import SkyfallConfig


def _agent(ui: MarksUI, replies: list[bytes], bodies: list[dict[str, Any]]) -> Any:
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, CONFIRM_DESTRUCTIVE=False, MAX_TURNS=3)
    ag = agent_mod.SkyfallAgent(cfg, FakePerception(), ui, FakeSession())
    ag.executor.input = FakeInput()

    def handler(req: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(req.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=replies[len(bodies) - 1])

    ag.client = anthropic.Anthropic(api_key="t", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    return ag


def test_next_after_a_cancelled_send_says_what_ran_and_that_you_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_mod, "MARK_GAP_S", 0.0)
    ui = MarksUI(review_answer=False)
    bodies: list[dict[str, Any]] = []
    cfg = SkyfallConfig()
    ag = _agent(ui, [
        _message(cfg.FAST_MODEL, [{"type": "tool_use", "id": "toolu_A", "name": "execute_actions", "input": {
            "actions": [{"type": "point", "element_id": "e2", "text": "Your note goes here"},
                        {"type": "type", "text": "hello team"},
                        {"type": "click", "element_id": "e1"}], "stop_condition": "sent"}}], "tool_use"),
        _message(cfg.FAST_MODEL, [{"type": "text", "text": "Done."}], "end_turn"),
    ], bodies)
    first = ag.run_task("type hello team and send it")
    assert first.status == "stopped" and "before sending" in first.message.lower()
    assert ag.run_task("next").status == "done"
    _check_api_rules(bodies[-1])
    results = [b for b in bodies[-1]["messages"][-1]["content"] if b.get("type") == "tool_result"]
    text = " ".join(c["text"] for r in results for c in r["content"] if c.get("type") == "text")
    assert "hello team" in text or "type" in text                      # the typing is reported as done
    assert "cancelled the send" in text and "Do not retry" in text
    assert "Not run: the task was stopped" not in text


class _HoldInput(FakeInput):
    def __init__(self) -> None:
        super().__init__()
        self.sleeps = 0

    def _sleep(self, ms: float) -> None:
        self.sleeps += 1


def test_first_action_waits_while_the_talk_key_is_held() -> None:
    ex = agent_mod.ActionExecutor(SkyfallConfig(USE_GPU=False, CONFIRM_DESTRUCTIVE=False),
                                  FakePerception(), MarksUI())
    ex.input = _HoldInput()
    held = iter([True, True, True, False])
    ex.hold_while = lambda: next(held, False)
    run = ex.start_batch(FakePerception().observe())
    assert run.step(agent_mod.ActionStep(type="type", text="hi"))
    run.close()
    assert ex.input.sleeps >= 3 and ex.input.log[-1] == ("type", "hi")
    ex.hold_while = lambda: (_ for _ in ()).throw(RuntimeError("probe broke"))
    ex._wait_for_talk_turn()                                            # a broken probe never blocks


def test_holding_the_talk_button_is_not_a_takeover() -> None:
    pos = [(100, 100)]
    watch = osc.CursorWatch(types.SimpleNamespace(expected_pos=None, moved_at=0.0),  # type: ignore[arg-type]
                            pos=lambda: pos[0])
    watch._baseline = pos[0]
    holding = [True]
    watch.hold_while = lambda: holding[0]
    pos[0] = (600, 400)                                                 # the hand on the talk button moves
    assert not watch.check()
    holding[0] = False
    assert not watch.check()                                            # where it rests now is the reference
    pos[0] = (900, 700)
    assert watch.check()


def test_early_start_from_the_talk_key_carries_the_hold_probe() -> None:
    lst = vi.VoiceCommandListener.__new__(vi.VoiceCommandListener)
    lst._phase, lst._auto = "recording", False
    assert lst.key_turn_active()
    lst._auto = True
    assert not lst.key_turn_active()                                    # a hands-free turn holds no key
    lst._phase, lst._auto = "postroll", False
    assert not lst.key_turn_active()


def test_guide_marks_keep_the_conversation_for_half_an_hour(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SkyfallConfig(USE_GPU=False)
    ag = agent_mod.SkyfallAgent.__new__(agent_mod.SkyfallAgent)
    ag.cfg, ag._recent = cfg, []
    ag.ui = MarksUI()
    ag.ui.point(agent_mod.Anchor(x=10, y=10), "Open Display", 1)
    obs = FakePerception().observe()
    conv = agent_mod._Conversation(messages=[{"role": "user", "content": [{"type": "text", "text": "show me"}]},
                                             {"role": "assistant", "content": [{"type": "text", "text": "Here."}]}],
                                   command="show me")
    conv.ended_status, conv.ended_at = "done", time.monotonic() - 20 * 60        # 20 minutes ago
    ag._conversation = conv
    assert ag._start_conversation("next", obs) is conv                  # marks still up: same conversation
    conv.ended_status, conv.ended_at = "done", time.monotonic() - 20 * 60
    ag.ui.clear_marks()
    assert ag._start_conversation("next", obs) is not conv              # no marks: 5 minutes as before


def test_an_esc_that_answers_a_prompt_does_not_arm_esc_esc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(osc, "_mods_down", frozenset)
    killed: list[bool] = []
    answers: list[bool] = []
    hk = osc.GlobalHotkeys("ctrl+shift+space", "ctrl+shift+enter", 600,
                           on_voice_press=lambda: None, on_voice_release=lambda: None, on_text=lambda: None,
                           on_kill=lambda: killed.append(True), on_confirm=answers.append)
    monkeypatch.setattr(hk, "_suppress", lambda: None)
    esc = types.SimpleNamespace(vkCode=0x1B, dwExtraInfo=0)
    hk._last_esc = time.monotonic()                                     # an Esc just before the prompt
    hk.confirm_pending.set()
    hk._filter(osc.WM_KEYDOWN, esc)                                      # answers the prompt (Deny)
    hk._filter(osc.WM_KEYUP, esc)
    hk._filter(osc.WM_KEYDOWN, esc)                                      # e.g. closing a dialog right after
    hk._filter(osc.WM_KEYUP, esc)
    while not hk._queue.empty():
        fn = hk._queue.get_nowait()
        if fn is not None:
            fn()
    assert answers == [False] and killed == [] and not osc.ABORT_EVENT.is_set()
