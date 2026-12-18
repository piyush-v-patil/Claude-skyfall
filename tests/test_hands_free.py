"""Hands-free: the speech detector, who an utterance is for, barge-in, and interrupting a task."""

from __future__ import annotations

import dataclasses
import os
import sys
import threading
import time
import types
from concurrent.futures import Future
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent as agent_mod
import hands_free as hf
import main
import voice_input
from config import SkyfallConfig
from perception import Observation, UIElement

SR = 16000
BLOCK = 320
rng = np.random.default_rng(7)


def room(seconds: float, level: float = 0.002) -> np.ndarray:
    return (rng.standard_normal(int(seconds * SR)) * level).astype(np.float32)


def voice(seconds: float, level: float = 0.05) -> np.ndarray:
    """Voice-like sound: a buzzing fundamental with harmonics and a syllable rhythm."""
    t = np.arange(int(seconds * SR)) / SR
    f0 = 140 + 20 * np.sin(2 * np.pi * 1.3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    wave = sum(np.sin(k * phase) / k for k in range(1, 8))
    syllables = 0.3 + 0.7 * np.maximum(0.0, np.sin(2 * np.pi * 3.5 * t)) ** 0.6
    return (level * wave * syllables / 2 + room(seconds)).astype(np.float32)


def clicks(seconds: float) -> np.ndarray:
    a = room(seconds)
    for i in range(0, a.size, int(SR * 0.09)):                         # fast typing: ~11 keys a second
        a[i:i + 24] += 0.4 * np.exp(-np.arange(24) / 4) * rng.choice((-1, 1), 24)
    return a


def run(det: hf.SpeechDetector, audio: np.ndarray) -> list[tuple[float, str]]:
    out = []
    for i in range(0, audio.size - BLOCK + 1, BLOCK):
        ev = det.feed(audio[i:i + BLOCK])
        if ev:
            out.append(((i + BLOCK) / SR, ev))
    return out


# ------------------------------------------------------------------ detector
def test_a_spoken_turn_starts_quickly_and_ends_after_a_short_pause() -> None:
    det = hf.SpeechDetector(SR)
    events = run(det, np.concatenate([room(1.0), voice(2.0), room(1.5)]))
    assert [e for _t, e in events] == ["start", "end"]
    start, end = events[0][0], events[1][0]
    assert 1.15 <= start <= 1.35                                       # ~0.2 s after the voice begins
    assert 3.0 + hf.SILENCE_END_S - 0.05 <= end <= 3.0 + hf.SILENCE_END_S + 0.2


def test_a_short_command_gets_a_longer_pause_and_mid_phrase_longer_still() -> None:
    det = hf.SpeechDetector(SR)
    events = run(det, np.concatenate([room(1.0), voice(0.6), room(2.0)]))
    assert events[-1][1] == "end" and events[-1][0] >= 1.6 + hf.SILENCE_END_SHORT_S - 0.05
    det = hf.SpeechDetector(SR)
    events = run(det, np.concatenate([room(1.0), voice(1.6)]))
    det.mid_phrase = True                                              # "open Spotify and"
    tail = run(det, room(2.0))
    assert tail and tail[0][1] == "end" and tail[0][0] >= hf.SILENCE_END_MID_PHRASE_S - 0.05


def test_clicks_typing_and_a_cough_are_not_commands() -> None:
    det = hf.SpeechDetector(SR)
    assert run(det, np.concatenate([room(0.5), clicks(3.0)])) == []
    det = hf.SpeechDetector(SR)
    events = run(det, np.concatenate([room(1.0), voice(0.22), room(2.0)]))
    assert [e for _t, e in events] in ([], ["start", "cancel"])         # never a command


def test_the_noise_floor_follows_the_room() -> None:
    det = hf.SpeechDetector(SR)
    assert run(det, room(1.0, 0.003)) == []                              # a normal room
    events = run(det, room(0.5, 0.012))                                  # a fan turns on: a candidate at most,
    if events:                                                           # which the voice check turns down
        assert events[0][1] == "start"
        det.reject()
    assert run(det, room(4.0, 0.012)) == []                              # then it is background
    assert run(det, voice(1.0, level=0.15))[0][1] == "start"            # and speech still gets through


def test_talking_over_skyfall_needs_half_a_second_of_speech() -> None:
    det = hf.SpeechDetector(SR)
    run(det, room(1.0))
    det.strict = True
    assert run(det, voice(0.35, level=0.08)) == []                        # a cough or "mm" doesn't
    det.reset()
    det.strict = True
    events = run(det, voice(0.9, level=0.08))
    assert events and events[0][1] == "start" and events[0][0] >= hf.BARGE_IN_S - 0.01


# ------------------------------------------------------------------ who is it for
class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.mark.parametrize("said, rest", [
    ("Skyfall, open Spotify", "open Spotify"), ("hey Skyfall open spotify.", "open spotify."),
    ("Sky fall what's the time", "what's the time"), ("skyfal close this tab", "close this tab"),
    ("OK, Skyfall. Mute.", "Mute."),
])
def test_wake_word_and_how_speech_recognition_spells_it(said: str, rest: str) -> None:
    woke, tail = hf.Addressee("Skyfall").strip_wake(said)
    assert woke and tail == rest


def test_only_meant_for_skyfall_gets_through() -> None:
    clock = Clock()
    a = hf.Addressee("Skyfall", followup_s=30, clock=clock)
    assert a.accept("did you see the match last night") is None        # chatting: dropped
    assert a.accept("the sky falls slowly in that film") is None
    assert a.accept("Skyfall open notepad") == "open notepad"
    clock.t += 10
    assert a.accept("and make the text bigger") == "and make the text bigger"   # follow-up, no wake word
    clock.t += 31
    assert a.accept("now save it") is None
    assert a.accept("hey skyfall") == ""                                 # wake word alone: listening
    assert a.window_open


def test_conversation_session_until_closed_muted_or_idle() -> None:
    clock = Clock()
    a = hf.Addressee("Skyfall", followup_s=0, clock=clock, session_idle_s=120)
    a.open_session()
    clock.t += 100
    assert a.accept("open the calculator") == "open the calculator"
    clock.t += 100                                                       # 100 s since last heard: still open
    assert a.window_open
    clock.t += 121
    assert not a.window_open                                             # idle: closed
    a.open_session()
    a.close_session()
    assert a.accept("open notepad") is None


def test_mid_phrase_endings() -> None:
    for text in ("open Spotify and", "search for", "type the,", "send it to"):
        assert hf.ends_mid_phrase(text), text
    for text in ("open Spotify", "what's the weather", ""):
        assert not hf.ends_mid_phrase(text), text


# ------------------------------------------------------------------ the listener, end to end
class FakeEcho:
    active = True

    def process(self, mono: np.ndarray, _delay: float = 0.0) -> np.ndarray:
        return mono

    def stop(self) -> None: ...


def make_listener(monkeypatch: pytest.MonkeyPatch, said: str, speaking: bool = False, echo: bool = True,
                  **cfg_kw: Any) -> tuple[voice_input.VoiceCommandListener, dict[str, list[Any]]]:
    cfg = dataclasses.replace(SkyfallConfig(), ECHO_CANCEL=False, AUDIO_DUCK_MODE="off", HANDS_FREE=True,
                              LIVE_CAPTIONS=False, AUDIO_MIN_MS=0, **cfg_kw)
    seen: dict[str, list[Any]] = {"commands": [], "states": [], "barge": [], "captures": []}
    lst = voice_input.VoiceCommandListener(
        cfg, speculative_capture=lambda: seen["captures"].append(1),
        on_command=lambda text, _spec, meta: seen["commands"].append((text, meta.get("hands_free"))),
        on_state=lambda name, info: seen["states"].append(name), on_level=lambda _v: None,
        is_speaking=lambda: speaking, on_barge_in=lambda: seen["barge"].append(1))
    if echo:
        lst.echo = FakeEcho()                      # type: ignore[assignment]
        lst.recorder.echo = None                   # the recorder doesn't need to process in the test
    lst.recorder._stream = object()
    monkeypatch.setattr(lst.transcriber, "transcribe", lambda _a, partial=False: said)
    monkeypatch.setattr(voice_input, "has_speech", lambda _a: True)
    lst._hf_thread = threading.Thread(target=lst._hands_free_loop, daemon=True)
    lst._hf_thread.start()
    return lst, seen


def feed(lst: voice_input.VoiceCommandListener, audio: np.ndarray) -> None:
    for i in range(0, audio.size - BLOCK + 1, BLOCK):
        lst.recorder._callback(audio[i:i + BLOCK].reshape(-1, 1), BLOCK, None, None)
        if i % (BLOCK * 10) == 0:
            time.sleep(0.002)                      # let the hands-free thread keep up


def settle(lst: voice_input.VoiceCommandListener, seconds: float = 2.0) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end and lst._phase != "idle":
        time.sleep(0.01)
    time.sleep(0.05)


def test_chat_not_for_skyfall_is_dropped_silently(monkeypatch: pytest.MonkeyPatch) -> None:
    lst, seen = make_listener(monkeypatch, "did you feed the cat")
    feed(lst, np.concatenate([room(1.0), voice(1.5), room(1.5)]))
    settle(lst)
    assert seen["commands"] == [] and seen["states"] == [] and seen["captures"] == []   # never shown
    lst.stop()


def test_wake_word_command_runs_without_the_wake_word(monkeypatch: pytest.MonkeyPatch) -> None:
    lst, seen = make_listener(monkeypatch, "Hey Skyfall, open notepad")
    feed(lst, np.concatenate([room(1.0), voice(1.5), room(1.5)]))
    settle(lst)
    assert seen["commands"] == [("open notepad", True)]
    lst.stop()


def test_in_a_conversation_it_shows_listening_and_looks_at_the_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    lst, seen = make_listener(monkeypatch, "open notepad")
    lst.set_conversation(True)
    feed(lst, np.concatenate([room(1.0), voice(1.5), room(1.5)]))
    settle(lst)
    assert seen["commands"] == [("open notepad", True)]
    assert "listening" in seen["states"] and seen["captures"] == [1]
    lst.set_muted(True)
    feed(lst, np.concatenate([voice(1.5), room(1.5)]))
    settle(lst)
    assert len(seen["commands"]) == 1                                    # muted: nothing heard
    lst.stop()


def test_talking_over_skyfall_stops_its_voice_only_with_echo_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    lst, seen = make_listener(monkeypatch, "stop", speaking=True)
    lst.set_conversation(True)
    feed(lst, np.concatenate([room(1.0), voice(1.5, level=0.08), room(1.5)]))
    settle(lst)
    assert seen["barge"] == [1]
    lst.stop()
    lst, seen = make_listener(monkeypatch, "stop", speaking=True, echo=False)
    lst.set_conversation(True)
    feed(lst, np.concatenate([room(1.0), voice(1.5), room(1.5)]))
    settle(lst)
    assert seen["barge"] == [] and seen["commands"] == []                # it would only hear itself
    lst.stop()


def test_the_talk_key_takes_over_a_hands_free_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    lst, seen = make_listener(monkeypatch, "open notepad")
    feed(lst, np.concatenate([room(1.0), voice(0.5)]))
    end = time.monotonic() + 1
    while lst._phase != "recording" and time.monotonic() < end:
        time.sleep(0.01)
    lst.on_press()                                                        # key down mid-turn: now it's manual
    assert lst._phase == "recording" and not lst._auto and "listening" in seen["states"]
    feed(lst, room(2.0))                                                  # a pause no longer ends it
    assert lst._phase == "recording"
    lst.on_release(postroll=False)
    settle(lst)
    assert seen["commands"] == [("open notepad", False)]                  # the key: no wake word needed
    lst.stop()


# ------------------------------------------------------------------ interrupting a task
def test_speaking_during_a_task_stops_it_and_carries_on(monkeypatch: pytest.MonkeyPatch) -> None:
    busy = threading.Lock()
    busy.acquire()
    aborted: list[str] = []
    redirected: list[tuple[str, Any]] = []

    def task() -> None:
        while not aborted:
            time.sleep(0.01)
        busy.release()

    thread = threading.Thread(target=task)
    thread.start()
    app = types.SimpleNamespace(
        _busy=busy, _lifecycle=threading.Lock(), _task_thread=thread, _pending_interrupt=None,
        speaker=types.SimpleNamespace(stop=lambda: None),
        agent=types.SimpleNamespace(abort=lambda reason="stop", task=None: aborted.append(reason), task_serial=1))
    app._on_voice_command = lambda text, spec, meta: redirected.append((text, meta))
    main.SkyfallApp._interrupt_with(app, "actually make it blue", {"hands_free": True})
    end = time.monotonic() + 3
    while not redirected and time.monotonic() < end:
        time.sleep(0.01)
    assert aborted == ["interrupt"]
    assert redirected == [("actually make it blue", {"hands_free": True, "interrupting": True})]


def _obs() -> Observation:
    import os_control as osc  # noqa: PLC0415

    mon = osc.Monitor(0, r"\\.\DISPLAY1", osc.Rect(0, 0, 1920, 1080), osc.Rect(0, 0, 1920, 1040), True)
    return Observation(seq=1, captured_ms=0.0, monitor=mon, frame=np.zeros((4, 4, 3), np.uint8), image=b"x",
                       img_w=1920, img_h=1080, fg_hwnd=7, window_title="Paint", process="mspaint.exe",
                       elements=[UIElement("e1", "Button", "Fill", __import__("os_control").Rect(1, 1, 5, 5))])


def test_an_interrupted_conversation_continues_with_unanswered_calls_closed() -> None:
    ag = agent_mod.SkyfallAgent.__new__(agent_mod.SkyfallAgent)
    ag.cfg, ag._recent = SkyfallConfig(USE_GPU=False), []
    tool_use = types.SimpleNamespace(type="tool_use", id="toolu_9", name="execute_actions", input={})
    conv = agent_mod._Conversation(messages=[
        {"role": "user", "content": [{"type": "text", "text": "User command: draw a red circle"}]},
        {"role": "assistant", "content": [tool_use]}], command="draw a red circle")
    conv.ended_status, conv.ended_at = "interrupted", time.monotonic()
    ag._conversation = conv
    out = ag._start_conversation("actually make it blue", _obs())
    assert out is conv
    follow = conv.messages[-1]
    assert conv.messages[-2]["role"] == "assistant" and follow["role"] == "user"
    assert follow["content"][0]["type"] == "tool_result" and follow["content"][0]["tool_use_id"] == "toolu_9"
    texts = [b.get("text", "") for b in follow["content"] if isinstance(b, dict)]
    # With cancel/correction words on (the default) the label names what was being done.
    assert any("still working on \u201cdraw a red circle\u201d" in t for t in texts)
    assert "interrupted" in agent_mod.RESUMABLE
    # Stopped while Claude was still answering: the unanswered user turn is added to, not doubled.
    conv.messages.append({"role": "assistant", "content": [{"type": "text", "text": "ok"}]})
    conv.messages.append({"role": "user", "content": [{"type": "text", "text": "x"}]})
    conv.ended_status = "interrupted"
    n = len(conv.messages)
    ag._start_conversation("and bigger", _obs())
    assert len(conv.messages) == n and len(conv.messages[-1]["content"]) > 1


def test_abort_reason_marks_the_task_interrupted() -> None:
    ag = agent_mod.SkyfallAgent.__new__(agent_mod.SkyfallAgent)
    ag._stream_lock, ag._current_stream = threading.Lock(), None
    ag.abort(reason="interrupt")
    try:
        assert ag._abort_reason == "interrupt"
    finally:
        __import__("os_control").ABORT_EVENT.clear()


def test_on_it_only_when_still_working() -> None:
    said: list[str] = []
    busy = threading.Lock()
    busy.acquire()
    token = object()
    app = types.SimpleNamespace(_busy=busy, _task_token=token,
                                speaker=types.SimpleNamespace(speaking=False, say=said.append))
    timer = main.SkyfallApp._say_on_it_later(app, token)
    timer.join(3)
    assert said == ["On it."]
    app._task_token = None                                                # finished before 1.2 s
    timer = main.SkyfallApp._say_on_it_later(app, token)
    timer.join(3)
    assert said == ["On it."]
    _ = Future                                                            # (imported for symmetry)


@pytest.mark.parametrize("said, shown", [("did you feed the cat", False), ("hey Skyfall open notepad", True)])
def test_captions_only_appear_once_speech_is_for_skyfall(monkeypatch: pytest.MonkeyPatch, said: str,
                                                         shown: bool) -> None:
    monkeypatch.setattr(voice_input, "CAPTION_EVERY_S", 0.05)
    cfg = dataclasses.replace(SkyfallConfig(), ECHO_CANCEL=False, AUDIO_DUCK_MODE="off", HANDS_FREE=True,
                              LIVE_CAPTIONS=True, AUDIO_MIN_MS=0)
    captions: list[str] = []
    states: list[str] = []
    lst = voice_input.VoiceCommandListener(
        cfg, speculative_capture=lambda: None, on_command=lambda *_a: None,
        on_state=lambda name, _i: states.append(name), on_level=lambda _v: None, on_caption=captions.append)
    lst.recorder._stream = object()
    monkeypatch.setattr(lst.transcriber, "transcribe", lambda _a, partial=False: said)
    monkeypatch.setattr(voice_input, "has_speech", lambda _a: True)
    lst._hf_thread = threading.Thread(target=lst._hands_free_loop, daemon=True)
    lst._hf_thread.start()
    feed(lst, np.concatenate([room(1.0), voice(2.0)]))                   # still talking: captions are live
    time.sleep(0.4)
    if shown:
        assert captions and captions[-1] == "open notepad" and "listening" in states   # wake word left off
    else:
        assert captions == [] and states == []                           # someone else's chat: nothing shown
    feed(lst, room(1.5))
    settle(lst)
    lst.stop()


def test_the_interrupted_label_is_the_old_one_with_cancel_words_off() -> None:
    ag = agent_mod.SkyfallAgent.__new__(agent_mod.SkyfallAgent)
    ag.cfg, ag._recent = SkyfallConfig(USE_GPU=False, SPEECH_CANCEL_WORDS=False), []
    conv = agent_mod._Conversation(messages=[
        {"role": "user", "content": [{"type": "text", "text": "User command: draw a red circle"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}], command="draw a red circle")
    conv.ended_status, conv.ended_at = "interrupted", time.monotonic()
    ag._conversation = conv
    ag._start_conversation("actually make it blue", _obs())
    texts = [b.get("text", "") for b in conv.messages[-1]["content"] if isinstance(b, dict)]
    assert any("adjusts or replaces" in t for t in texts)
