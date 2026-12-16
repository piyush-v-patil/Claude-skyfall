"""Fixes from the hands-free review: it hears you from the start, a stopped task reports what really ran,
the follow-up window, cheap handling of talk that isn't for Skyfall, its own echo, the wake word, and
the interrupt edge cases."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import types
from typing import Any

import anthropic
import httpx2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_agent_loop import FakePerception, FakeSession, RecordingUI, _check_api_rules, _message
from test_realtime import _streamed_message

import agent as agent_mod
import main
import os_control as osc
import speech_output as so
import voice_input as vi
from config import SkyfallConfig
from hands_free import Addressee


# ----------------------------------------------------------------- 1. hears you from the start
def test_a_new_speaker_is_not_speaking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(OutputStream=object))
    sp = so.Speaker(True, "af_heart", 1.0)
    try:
        assert not sp.speaking                  # hands-free must not think Skyfall is talking at startup
    finally:
        sp.close()


# ----------------------------------------------------------------- 2. a stop reports what really ran
class _Run:
    """A two-turn mocked API: turn 1 types something, turn 2 (the follow-up) just answers."""

    def __init__(self, cfg: SkyfallConfig, actions: list[dict[str, Any]]) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.cfg, self.actions = cfg, actions

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        if len(self.bodies) == 1:
            content = _streamed_message(self.cfg.FAST_MODEL, self.actions)
        else:
            content = _message(self.cfg.FAST_MODEL, [{"type": "text", "text": "Done."}], "end_turn")
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=content)


def _agent(monkeypatch: pytest.MonkeyPatch, stream: bool) -> tuple[Any, _Run, list[Any]]:
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, CONFIRM_DESTRUCTIVE=False, STREAM_ACTIONS=stream)
    perception = FakePerception()
    ag = agent_mod.SkyfallAgent(cfg, perception, RecordingUI(), FakeSession())
    typed: list[Any] = []
    inp = ag.executor.input
    monkeypatch.setattr(inp, "wait_for_physical_modifiers_released", lambda *a: True)
    monkeypatch.setattr(inp, "type_text", typed.append)
    monkeypatch.setattr(inp, "hotkey", lambda keys: typed.append(tuple(keys)))
    monkeypatch.setattr(inp, "_sleep", lambda ms: None)
    monkeypatch.setattr(perception, "uia", types.SimpleNamespace(focused=lambda: None), raising=False)
    api = _Run(cfg, [{"type": "type", "text": "hello world\n"}])
    ag.client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(api)))
    return ag, api, typed


def _last_tool_results(body: dict[str, Any]) -> list[str]:
    out = []
    for m in body["messages"]:
        if m["role"] == "user" and isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    out.append(" ".join(c.get("text", "") for c in b["content"] if c.get("type") == "text"))
    return out


@pytest.mark.parametrize("stream", [True, False])
def test_interrupt_while_looking_after_a_batch_says_it_already_ran(monkeypatch: pytest.MonkeyPatch,
                                                                   stream: bool) -> None:
    ag, api, typed = _agent(monkeypatch, stream)
    real_observe = ag.perception.observe

    def observe(**kw: Any) -> Any:
        if kw.get("baseline") is not None:          # the look after the batch: you speak right then
            ag.abort(reason="interrupt")
            raise osc.AbortedError("interrupted")
        return real_observe(**kw)

    monkeypatch.setattr(ag.perception, "observe", observe)
    try:
        assert ag.run_task("type hello world", meta={"source": "voice"}).status == "interrupted"
    finally:
        osc.ABORT_EVENT.clear()
    monkeypatch.setattr(ag.perception, "observe", real_observe)
    assert ag.run_task("actually say goodbye", meta={"source": "voice"}).status == "done"
    assert typed == ["hello world\n"]                                    # typed once, never again
    results = _last_tool_results(api.bodies[-1])
    assert results and "Not run" not in results[-1]
    assert '"type": "type", "ok": true' in results[-1] and "said something new" in results[-1]
    _check_api_rules(api.bodies[-1])


def test_interrupt_part_way_through_a_batch_lists_the_steps_that_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    ag, api, typed = _agent(monkeypatch, stream=False)
    api.actions = [{"type": "type", "text": "first part"}, {"type": "hotkey", "keys": ["ctrl", "s"]}]

    def type_then_hear_you(text: str) -> None:
        typed.append(text)
        ag.abort(reason="interrupt")                # you speak while the first step runs

    monkeypatch.setattr(ag.executor.input, "type_text", type_then_hear_you)
    try:
        assert ag.run_task("write and save", meta={"source": "voice"}).status == "interrupted"
    finally:
        osc.ABORT_EVENT.clear()
    assert ag.run_task("no, don't save", meta={"source": "voice"}).status == "done"
    assert typed == ["first part"]
    results = _last_tool_results(api.bodies[-1])
    assert "1 action(s) already ran" in results[-1] and "Don't repeat them" in results[-1]
    _check_api_rules(api.bodies[-1])


# ----------------------------------------------------------------- 7. a stale interrupt reason
def test_a_late_interrupt_reason_does_not_leak_into_the_next_task() -> None:
    ag = agent_mod.SkyfallAgent(SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False), FakePerception(),
                                RecordingUI(), FakeSession())
    try:
        ag._abort_reason = "interrupt"              # landed after the last task had already ended
        osc.ABORT_EVENT.set()                       # ...and Esc Esc now stops the next one
        assert ag.run_task("open notepad").status == "stopped"
    finally:
        osc.ABORT_EVENT.clear()
        ag.close()


def test_an_interrupt_for_an_old_task_is_ignored() -> None:
    ag = agent_mod.SkyfallAgent(SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False), FakePerception(),
                                RecordingUI(), FakeSession())
    try:
        old = ag.task_serial
        ag._task_serial += 1                        # a newer task has started since
        ag.abort(reason="interrupt", task=old)
        assert not osc.ABORT_EVENT.is_set()
    finally:
        osc.ABORT_EVENT.clear()
        ag.close()


# ----------------------------------------------------------------- 9. interrupting an Allow / Deny prompt
def test_speaking_during_allow_deny_interrupts_instead_of_denying(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, CONFIRM_DESTRUCTIVE=True)
    ag = agent_mod.SkyfallAgent(cfg, FakePerception(), RecordingUI(), FakeSession())
    inp = ag.executor.input
    monkeypatch.setattr(inp, "wait_for_physical_modifiers_released", lambda *a: True)
    monkeypatch.setattr(inp, "hotkey", lambda keys: None)

    def confirm(title: str, detail: str, timeout_s: float) -> bool:
        ag.abort(reason="interrupt")                # you say something while the prompt is up
        return False

    monkeypatch.setattr(ag.ui, "confirm", confirm)
    api = _Run(cfg, [{"type": "hotkey", "keys": ["alt", "f4"]}])
    ag.client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(api)))
    try:
        assert ag.run_task("close it", meta={"source": "voice"}).status == "interrupted"
    finally:
        osc.ABORT_EVENT.clear()
        ag.close()
    assert ag._conversation is not None and ag._conversation.ended_status == "interrupted"


# ----------------------------------------------------------------- 6. the wake word
@pytest.mark.parametrize("said", [
    "a sky full of stars", "Sky full of stars is on the radio", "Ski fall season starts", "skyball tonight",
    "Hey sky, fall back", "Skyfall is the best Bond film", "skyfall was a great movie", "Skype call later",
    "scaffold the project", "Sky fall of the empire", "the skyfall soundtrack is great", "skyfall and spectre",
])
def test_ordinary_sentences_are_not_the_wake_word(said: str) -> None:
    woke, _rest = Addressee().strip_wake(said)
    assert not woke, said


@pytest.mark.parametrize(("said", "rest"), [
    ("Skyfall open Spotify", "open Spotify"), ("hey Skyfall, what's the weather", "what's the weather"),
    ("sky fall open chrome", "open chrome"), ("Skyfall, the weather in Pune", "the weather in Pune"),
    ("OK Skyfall turn the volume down", "turn the volume down"), ("Skyfal search for flights", "search for flights"),
    ("Skyfall what time is it", "what time is it"), ("skyfall. close this window", "close this window"),
    ("Skyfall", ""), ("hey skyfall", ""), ("Skyfall, is it raining in Pune", "is it raining in Pune"),
    ("Skyfall can you open notepad", "can you open notepad"), ("Skyfall play some music", "play some music"),
])
def test_the_wake_word_still_works(said: str, rest: str) -> None:
    woke, got = Addressee().strip_wake(said)
    assert woke and got == rest, (said, got)


# ----------------------------------------------------------------- 5. its own voice coming back
def test_what_skyfall_just_said_is_not_a_command() -> None:
    clock = types.SimpleNamespace(t=100.0)
    a = Addressee(clock=lambda: clock.t)
    a.open_window(30)
    a.spoke("It's twenty four degrees and sunny in Pune right now.")
    assert a.accept("twenty four degrees and sunny in Pune right now") is None      # its own echo
    assert a.accept("open Spotify") == "open Spotify"                              # you, right after
    clock.t += 3                                                                    # still speaking / just after
    assert a.accept("in Pune right now") is None
    clock.t += 7                                                                    # well after it finished
    assert a.accept("sunny in Pune right now") == "sunny in Pune right now"        # yours


# ----------------------------------------------------------------- 3. the follow-up window
def test_followup_only_after_done_or_a_question_and_only_after_speaking(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[float | None] = []
    voice = types.SimpleNamespace(open_followup=lambda seconds=None: opened.append(seconds),
                                  echo_active=lambda: True)
    speaking = [True]
    app = types.SimpleNamespace(voice=voice, speaker=types.SimpleNamespace(speaking=False),
                                cfg=types.SimpleNamespace(HANDS_FREE_FOLLOWUP_S=10.0))
    app.speaker = types.SimpleNamespace(speaking=True)
    app_cls = main.SkyfallApp
    for status in ("stopped", "paused", "error", "interrupted", "limit", "refusal"):
        app_cls._open_followup_after(app, status, wait_s=0.0)
    time.sleep(0.05)
    assert opened == []
    done = threading.Event()

    def stop_speaking() -> None:
        time.sleep(0.15)
        app.speaker.speaking = False
        speaking[0] = False
        done.set()

    threading.Thread(target=stop_speaking, daemon=True).start()
    app_cls._open_followup_after(app, "done", wait_s=2.0)
    assert done.wait(1)
    deadline = time.monotonic() + 2
    while not opened and time.monotonic() < deadline:
        time.sleep(0.01)
    assert opened == [None]                         # opened once Skyfall had finished talking
    app_cls._open_followup_after(app, "needs_user", wait_s=0.0)
    deadline = time.monotonic() + 2
    while len(opened) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(opened) == 2


def test_default_followup_is_short() -> None:
    assert SkyfallConfig(USE_GPU=False).HANDS_FREE_FOLLOWUP_S == 10.0


# ----------------------------------------------------------------- 8. two quick interruptions
def test_two_quick_interruptions_keep_the_latest(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[str] = []
    busy = threading.Lock()
    busy.acquire()
    task = threading.Thread(target=lambda: time.sleep(0.2))
    app = types.SimpleNamespace(
        _busy=busy, _lifecycle=threading.Lock(), _task_thread=task, _pending_interrupt=None,
        speaker=types.SimpleNamespace(stop=lambda: None),
        agent=types.SimpleNamespace(abort=lambda reason="stop", task=None: None, task_serial=1))

    def on_voice(text: str, spec: Any, meta: dict) -> None:
        started.append(text)

    app._on_voice_command = on_voice
    task.start()
    main.SkyfallApp._interrupt_with(app, "open notepad", {"hands_free": True})
    main.SkyfallApp._interrupt_with(app, "no, open calculator", {"hands_free": True})
    time.sleep(0.05)
    busy.release()                                  # the old task finishes
    deadline = time.monotonic() + 3
    while not started and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.3)
    assert started == ["no, open calculator"]


# ----------------------------------------------------------------- 4. talk that isn't for Skyfall
def test_quiet_turn_without_the_wake_word_is_cancelled_early(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SkyfallConfig(USE_GPU=False, HANDS_FREE=True, LIVE_CAPTIONS=True, ECHO_CANCEL=False)
    passes: list[float] = []
    lst = vi.VoiceCommandListener(cfg, speculative_capture=lambda: None, on_command=lambda *a: None,
                                  on_state=lambda *a: None, on_level=lambda v: None, on_caption=lambda t: None)

    def transcribe(audio: np.ndarray, partial: bool = False) -> str:
        passes.append(audio.size / 16000)
        return "so I told him we should go"

    monkeypatch.setattr(lst.transcriber, "transcribe", transcribe)
    lst.recorder._stream = object()
    lst.recorder.start()
    lst._phase, lst._auto, lst._quiet = "recording", True, True
    for _ in range(40):                                                   # 0.8 s of talk so far
        lst.recorder._callback(np.full((320, 1), 0.05, np.float32), 320, None, None)
    gen = lst._caption_gen = lst._caption_gen + 1
    feeder_stop = threading.Event()

    def feed() -> None:
        while not feeder_stop.is_set():
            lst.recorder._callback(np.full((320, 1), 0.05, np.float32), 320, None, None)
            time.sleep(0.02)

    threading.Thread(target=feed, daemon=True).start()
    try:
        lst._wake_watch(gen)
    finally:
        feeder_stop.set()
    assert len(passes) == 1                                               # one short look
    assert lst._phase == "idle"                                           # the turn was dropped


def test_the_first_look_is_lenient_but_only_keeps_listening() -> None:
    a = Addressee()
    for heard in ("He skyform.", "Hey Skyford.", "sky for open", "Skyfal"):
        assert a.maybe_wake(heard), heard                 # might be the wake word: keep listening quietly
        assert not a.strip_wake("so I told him we should go")[0]
    for heard in ("so I told him we should go", "the market later", "Did you see the match"):
        assert not a.maybe_wake(heard), heard             # clearly not: drop the turn early
