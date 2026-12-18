"""Turn-taking helpers: stop words, early end, speculative decode, pause events, Smart Turn features."""
from __future__ import annotations

import threading
import types
from typing import Any

import numpy as np
import pytest

import hands_free as hf
import smart_turn
import turn_taking as tt
from config import SkyfallConfig

SR = 16000


# ------------------------------------------------------------------ stop words
@pytest.mark.parametrize("text", ["stop", "Stop!", "cancel", "cancel that", "never mind", "Skyfall, stop",
                                  "wait", "hold on", "okay stop"])
def test_bare_stop_words_are_stop_phrases(text: str) -> None:
    assert tt.is_stop_phrase(text)


@pytest.mark.parametrize("text", ["stop the music", "open spotify", "wait for the page to load", "",
                                  "cancel my subscription in settings", "don't stop believing"])
def test_real_commands_are_not_stop_phrases(text: str) -> None:
    assert not tt.is_stop_phrase(text)


def test_terminal_commands_are_whole_instant_commands() -> None:
    assert tt.terminal_command("volume up")
    assert tt.terminal_command("next song")
    assert not tt.terminal_command("open spotify")                  # people carry on: "... and play focus"
    assert not tt.terminal_command("volume up and open spotify")
    assert not tt.terminal_command("")


# ------------------------------------------------------------------ end decision
def test_end_decision_rules() -> None:
    d = tt.end_decision
    assert d("open spotify and", 0.99, terminal_gate=True, smart=True) == "wait"      # mid-phrase never ends
    assert d("volume up", None, terminal_gate=True, smart=False) == "end"
    assert d("volume up", None, terminal_gate=False, smart=False) == "wait"           # QUICK_END off
    long_text = "please open the downloads folder and sort it by date"
    assert d(long_text, 0.95, terminal_gate=False, smart=True) == "end"
    assert d(long_text, 0.95, terminal_gate=False, smart=False) == "wait"             # smart model off
    assert d("open spotify", 0.99, terminal_gate=False, smart=True) == "wait"         # short: never early
    assert d(long_text, 0.1, terminal_gate=False, smart=True) == "hold"
    assert d(long_text, None, terminal_gate=False, smart=True) == "wait"              # model not loaded
    assert d(None, 0.99, terminal_gate=True, smart=True) == "wait"


# ------------------------------------------------------------------ speculator
def _speech(seconds: float, quiet_s: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(1)
    t = np.arange(int(SR * seconds)) / SR
    a = (0.2 * np.sin(2 * np.pi * 180 * t) + 0.01 * rng.standard_normal(t.size)).astype(np.float32)
    return np.concatenate([a, (0.001 * rng.standard_normal(int(SR * quiet_s))).astype(np.float32)])


def test_speculator_serves_the_decode_when_only_silence_followed() -> None:
    calls: list[int] = []
    sp = tt.Speculator(lambda a: (calls.append(a.size), "open spotify")[1])
    sp.new_turn()
    head = _speech(1.2)
    assert sp.start(head)
    assert sp.text_for(np.concatenate([head, np.zeros(int(SR * 0.3), np.float32)])) == "open spotify"
    assert sp.used == 1 and len(calls) == 1


def test_speculator_drops_a_decode_when_speech_resumed_or_audio_grew_loud() -> None:
    sp = tt.Speculator(lambda a: "open spotify")
    sp.new_turn()
    head = _speech(1.2)
    sp.start(head)
    sp.peek(2.0)
    loud_tail = np.concatenate([head, _speech(0.5)])
    assert sp.text_for(loud_tail) is None                          # more speech followed the decoded part
    sp.start(head)
    sp.cancel()                                                     # "resume"
    assert sp.text_for(np.concatenate([head, np.zeros(4000, np.float32)])) is None


def test_speculator_ignores_short_audio_and_new_turns() -> None:
    sp = tt.Speculator(lambda a: "x")
    assert not sp.start(_speech(0.2))
    sp.new_turn()
    assert sp.peek() is None


def test_speculator_survives_a_failing_decoder() -> None:
    def boom(_a: np.ndarray) -> str:
        raise RuntimeError("no")

    sp = tt.Speculator(boom)
    sp.new_turn()
    head = _speech(1.0)
    sp.start(head)
    assert sp.text_for(np.concatenate([head, np.zeros(3000, np.float32)])) is None


# ------------------------------------------------------------------ pause / resume events
def _run(det: hf.SpeechDetector, audio: np.ndarray) -> list[str]:
    out = []
    blk = hf.BLOCK if hasattr(hf, "BLOCK") else 512
    for i in range(0, audio.size - blk + 1, blk):
        ev = det.feed(audio[i:i + blk])
        if ev:
            out.append(ev)
    return out


def _room(seconds: float) -> np.ndarray:
    return (0.001 * np.random.default_rng(3).standard_normal(int(SR * seconds))).astype(np.float32)


def test_pause_and_resume_events_only_when_asked_for() -> None:
    audio = np.concatenate([_room(1.0), _speech(1.2), _room(0.4), _speech(1.0), _room(2.0)])
    plain = hf.SpeechDetector(SR)
    assert "pause" not in _run(plain, audio)
    det = hf.SpeechDetector(SR)
    det.pause_events = True
    events = _run(det, audio)
    assert events[0] == "start"
    assert events[1:4] == ["pause", "resume", "pause"] and events[-1] == "end"


# ------------------------------------------------------------------ echo drop
def test_echo_drop_follows_the_flag() -> None:
    ad = hf.Addressee(clock=lambda: 100.0)
    ad.open_window(30)
    ad.spoke("I have opened Spotify and started your focus playlist", until=100.0)
    echo = "I have opened Spotify and started your focus playlist"
    assert ad.accept(echo) is None
    ad.echo_check = lambda: False
    assert ad.accept(echo) == echo


# ------------------------------------------------------------------ Smart Turn features
def test_smart_turn_features_have_the_models_shape() -> None:
    feats = smart_turn.log_mel_features(_speech(2.0))
    assert feats.shape == (80, 800) and feats.dtype == np.float32
    assert np.isfinite(feats).all()
    assert smart_turn.log_mel_features(np.zeros(0, np.float32)).shape == (80, 800)


# ------------------------------------------------------------------ main.py: voice stop
def _app(busy: bool, speaking: bool, flag_on: bool = True) -> tuple[Any, Any, list[str]]:
    import main as main_mod  # noqa: PLC0415

    lock = threading.Lock()
    if busy:
        lock.acquire()
    calls: list[str] = []
    app = types.SimpleNamespace(
        cfg=SkyfallConfig(SPEECH_CANCEL_WORDS=flag_on), _busy=lock, _lifecycle=threading.Lock(),
        speaker=types.SimpleNamespace(stop=lambda: calls.append("stop-speaking"), speaking=speaking),
        agent=types.SimpleNamespace(abort=lambda reason="stop", task=None: calls.append(f"abort:{reason}:{task}"),
                                    task_serial=7),
        log=types.SimpleNamespace(info=lambda *a, **k: None))
    app._cancel_words_on = lambda: main_mod.SkyfallApp._cancel_words_on(app)
    return main_mod.SkyfallApp._voice_stop, app, calls


def test_stop_word_cancels_a_running_task() -> None:
    fn, app, calls = _app(busy=True, speaking=True)
    assert fn(app, "stop", {}) is True
    assert calls == ["stop-speaking", "abort:stop:7"]


def test_stop_word_only_silences_speech_when_idle() -> None:
    fn, app, calls = _app(busy=False, speaking=True)
    assert fn(app, "never mind", {}) is True and calls == ["stop-speaking"]


def test_stop_word_with_nothing_to_stop_is_swallowed_not_sent_to_claude() -> None:
    fn, app, calls = _app(busy=False, speaking=False)
    assert fn(app, "never mind", {}) is True and calls == []


def test_stop_word_drops_a_queued_correction() -> None:
    fn, app, _calls = _app(busy=True, speaking=False)
    app._pending_interrupt = ("open chrome", {})
    assert fn(app, "stop", {}) is True
    assert app._pending_interrupt is None


def test_stop_word_is_ignored_when_the_setting_is_off_or_it_is_a_real_command() -> None:
    fn, app, calls = _app(busy=True, speaking=True, flag_on=False)
    assert fn(app, "stop", {}) is False and calls == []
    fn, app, calls = _app(busy=True, speaking=True)
    assert fn(app, "stop the music", {}) is False and calls == []
