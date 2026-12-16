"""Voice robustness: hallucination filter and speaker ducking (with a fake Windows volume control)."""

from __future__ import annotations

import dataclasses
import os
import sys
import time
from collections.abc import Iterator
from concurrent.futures import Future

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import audio_duck as ad
import voice_input
from config import SkyfallConfig
from settings_window import describe_mic_test
from voice_input import (
    VoiceCommandListener,
    is_hallucination,
    normalise_level,
    quietest_point,
    still_speaking,
    vocabulary_prompt,
)


@pytest.mark.parametrize(
    "text", ["Thank you.", "Thanks for watching!", " you ", "Subtitles by the Amara.org community"],
)
def test_music_hallucinations_are_dropped(text: str) -> None:
    assert is_hallucination(text)


@pytest.mark.parametrize("text", ["thank you, now open notepad", "open youtube", "play music"])
def test_real_commands_are_kept(text: str) -> None:
    assert not is_hallucination(text)


class FakeVolume:
    def __init__(self, mute: bool = False, level: float = 0.6) -> None:
        self.mute, self.level = mute, level

    def GetMute(self) -> bool:  # noqa: N802 - COM method name
        return self.mute

    def SetMute(self, value: bool, _ctx: object) -> None:  # noqa: N802
        self.mute = bool(value)

    def GetMasterVolumeLevelScalar(self) -> float:  # noqa: N802
        return self.level

    def SetMasterVolumeLevelScalar(self, value: float, _ctx: object) -> None:  # noqa: N802
        self.level = float(value)


@pytest.fixture
def fake(tmp_path, monkeypatch: pytest.MonkeyPatch) -> FakeVolume:  # noqa: ANN001
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("APPDATA", raising=False)
    vol = FakeVolume()
    monkeypatch.setattr(ad, "_endpoint_volume", lambda: vol, raising=False)
    return vol


def _ducker(mode: str) -> ad.AudioDucker:
    d = ad.AudioDucker("off")      # no worker thread: call the COM-thread methods directly
    d.mode = mode
    return d


def test_mute_and_restore(fake: FakeVolume) -> None:
    d = _ducker("mute")
    d._duck()
    assert fake.mute and ad._marker_path().exists()
    d._restore()
    assert not fake.mute and not ad._marker_path().exists()


def test_already_muted_stays_muted(fake: FakeVolume) -> None:
    fake.mute = True
    d = _ducker("mute")
    d._duck()
    d._restore()
    assert fake.mute


def test_lower_restores_level_unless_user_changed_it(fake: FakeVolume) -> None:
    d = _ducker("lower")
    d._duck()
    assert fake.level == pytest.approx(ad.DUCK_LEVEL)
    d._restore()
    assert fake.level == pytest.approx(0.6)
    d._duck()
    fake.level = 0.3               # user moved the slider while talking
    d._restore()
    assert fake.level == pytest.approx(0.3)


def test_crash_marker_is_restored_on_next_start(fake: FakeVolume) -> None:
    d = _ducker("mute")
    d._duck()                      # ... and the process dies here
    assert fake.mute
    _ducker("mute")._restore_from_marker()
    assert not fake.mute and not ad._marker_path().exists()


def test_ducker_is_inert_when_off_or_not_windows() -> None:
    d = ad.AudioDucker("off")
    assert not d.enabled
    d.duck()
    assert d.restore() is None
    d.close()


def test_invalid_duck_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(SkyfallConfig(), AUDIO_DUCK_MODE="loud").validate()


def test_quiet_speech_is_brought_up_but_silence_is_left_alone() -> None:
    t = np.linspace(0, 1, 16000, dtype=np.float32)
    quiet = (0.03 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    louder = normalise_level(quiet)
    assert 0.45 < float(np.percentile(np.abs(louder), 99.5)) <= 0.51
    faint = (0.001 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    assert float(np.max(np.abs(normalise_level(faint)))) <= 0.0201     # gain is capped at 20x
    silence = np.zeros(16000, dtype=np.float32)
    assert np.array_equal(normalise_level(silence), silence)
    loud = (0.8 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    assert np.array_equal(normalise_level(loud), loud)          # never turned down


def test_a_key_click_does_not_set_the_gain() -> None:
    voice = (0.02 * np.random.default_rng(0).standard_normal(16000)).astype(np.float32)
    voice[100] = 0.9                                               # one sharp click
    assert float(np.percentile(np.abs(normalise_level(voice)), 99.5)) > 0.3


def test_vocabulary_prompt() -> None:
    assert vocabulary_prompt("") == ""
    assert vocabulary_prompt(" Figma, Jira ,,Grafana ") == "Figma, Jira, Grafana."


def test_mic_test_verdicts() -> None:
    ok = describe_mic_test({"text": "open chrome", "level": 0.3, "dropped": 0, "device": "cuda:x"})
    assert ok == "Heard: “open chrome”"
    weak = describe_mic_test({"text": "", "level": 0.002, "dropped": 3, "device": "cpu:small.en"})
    assert "Heard nothing" in weak and "Almost no sound" in weak
    assert "dropped 3" in weak and "CPU speech model" in weak
    parakeet = describe_mic_test({"text": "hi", "level": 0.3, "dropped": 0, "device": "cpu:parakeet-tdt-0.6b-v2/fp32"})
    assert "GPU" not in parakeet


def test_recording_continues_briefly_after_release(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = dataclasses.replace(SkyfallConfig(), ECHO_CANCEL=False, AUDIO_DUCK_MODE="off", AUDIO_POSTROLL_MS=200)
    commands: list[str] = []
    done = Future()
    captures = []
    listener = VoiceCommandListener(
        cfg, speculative_capture=lambda: captures.append(True),
        on_command=lambda text, _spec, _meta: (commands.append(text), done.set_result(True)),
        on_state=lambda *_: None, on_level=lambda _v: None)
    events: list[tuple[str, float]] = []
    monkeypatch.setattr(listener.recorder, "_stream", object())          # pretend the mic is open
    monkeypatch.setattr(listener.recorder, "start", lambda *_a: events.append(("start", time.perf_counter())))
    monkeypatch.setattr(listener.recorder, "stop", lambda: (events.append(("stop", time.perf_counter())),
                                                             np.ones(16000, np.float32) * 0.1)[1])
    monkeypatch.setattr(listener.transcriber, "transcribe", lambda _a: "open notepad")

    listener.on_press()
    time.sleep(0.3)
    released = time.perf_counter()
    listener.on_release()
    listener.on_press()                   # pressed again during the post-roll: ignored
    assert done.result(timeout=3)
    assert commands == ["open notepad"]
    assert captures == [True]                 # the screen is looked at while you talk (start early)
    assert [e for e, _ in events] == ["start", "stop"]
    assert events[1][1] - released >= 0.19
    listener.stop()


def test_live_captions_while_talking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(voice_input, "CAPTION_EVERY_S", 0.05)
    cfg = dataclasses.replace(SkyfallConfig(), ECHO_CANCEL=False, AUDIO_DUCK_MODE="off", AUDIO_POSTROLL_MS=0)
    captions: list[str] = []
    listener = VoiceCommandListener(cfg, speculative_capture=lambda: None, on_command=lambda *_: None,
                                    on_state=lambda *_: None, on_level=lambda _v: None, on_caption=captions.append)
    said = iter(["open", "open note", "open notepad", "open notepad"])
    partial_calls: list[bool] = []

    def fake_transcribe(audio: np.ndarray, partial: bool = False) -> str:
        partial_calls.append(partial)
        return next(said, "open notepad")

    monkeypatch.setattr(listener.transcriber, "transcribe", fake_transcribe)
    monkeypatch.setattr(listener.recorder, "_stream", object())
    monkeypatch.setattr(listener.recorder, "snapshot", lambda: np.full(16000, 0.1, np.float32))
    monkeypatch.setattr(listener.recorder, "start", lambda *_a: None)
    listener.on_press()
    time.sleep(0.5)
    listener.cancel()                      # released: the loop stops
    time.sleep(0.15)
    assert captions[:3] == ["open", "open note", "open notepad"]
    assert len(captions) == len(set(captions))   # an unchanged caption isn't re-sent
    assert all(partial_calls)
    count = len(captions)
    time.sleep(0.2)
    assert len(captions) == count                 # nothing after release
    listener.stop()


def test_captions_off_in_settings() -> None:
    cfg = dataclasses.replace(SkyfallConfig(), ECHO_CANCEL=False, AUDIO_DUCK_MODE="off", LIVE_CAPTIONS=False)
    listener = VoiceCommandListener(cfg, speculative_capture=lambda: None, on_command=lambda *_: None,
                                    on_state=lambda *_: None, on_level=lambda _v: None, on_caption=print)
    assert listener._on_caption is None
    listener.stop()


def test_still_speaking_at_release() -> None:
    sr = 16000
    voice = (0.2 * np.sin(np.arange(sr * 2) / 7) * (1 + 0.5 * np.sin(np.arange(sr * 2) / 900))).astype(np.float32)
    hiss = (np.random.default_rng(1).standard_normal(int(sr * 0.4)) * 0.002).astype(np.float32)
    assert still_speaking(voice, sr)                                   # let go mid-word: wait for it
    assert not still_speaking(np.concatenate([voice, hiss]), sr)       # stopped first: no wait
    assert still_speaking(voice[:1000], sr)                            # too short to judge: wait


def test_quietest_point_finds_the_gap_between_words() -> None:
    sr = 16000
    talk = (0.3 * np.sin(np.arange(sr * 5) / 5)).astype(np.float32)
    talk[int(3.2 * sr):int(3.4 * sr)] = 0.0                       # a pause at 3.2-3.4 s
    cut = quietest_point(talk, 2 * sr, 4 * sr, sr)
    assert 3.2 * sr <= cut <= 3.4 * sr


def test_captions_lock_in_settled_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(voice_input, "CAPTION_EVERY_S", 0.02)
    monkeypatch.setattr(voice_input, "CAPTION_COMMIT_S", 2.0)
    cfg = dataclasses.replace(SkyfallConfig(), ECHO_CANCEL=False, AUDIO_DUCK_MODE="off")
    captions: list[str] = []
    listener = VoiceCommandListener(cfg, speculative_capture=lambda: None, on_command=lambda *_: None,
                                    on_state=lambda *_: None, on_level=lambda _v: None, on_caption=captions.append)
    lengths: list[float] = []
    clock = {"n": 0}

    def snapshot() -> np.ndarray:                                  # the recording keeps growing, 0.25 s per look
        clock["n"] += 1
        return np.full(int(16000 * (0.5 + 0.25 * clock["n"])), 0.1, np.float32)

    def fake(audio: np.ndarray, partial: bool = False) -> str:
        lengths.append(audio.size / 16000)
        return f"w{len(lengths)}"

    monkeypatch.setattr(listener.transcriber, "transcribe", fake)
    monkeypatch.setattr(listener.recorder, "_stream", object())
    monkeypatch.setattr(listener.recorder, "snapshot", snapshot)
    monkeypatch.setattr(listener.recorder, "start", lambda *_a: None)
    listener.on_press()
    time.sleep(0.6)
    listener.cancel()
    time.sleep(0.1)
    listener.stop()
    assert max(lengths) < 2.0 + 1.0                                 # no pass re-reads the whole recording
    assert any(len(c.split()) >= 2 for c in captions)               # locked-in words stay in front


def test_preroll_does_not_replay_previous_audio() -> None:
    from voice_input import AudioRecorder  # noqa: PLC0415

    recorder = AudioRecorder(SkyfallConfig(AUDIO_PREROLL_MS=20))
    samples = np.ones(320, np.float32)
    recorder._callback(samples, 320, None, None)
    recorder.start()
    assert np.array_equal(recorder.stop(), samples)
    recorder.start()
    assert not recorder.stop().any()


@pytest.fixture
def listener(monkeypatch: pytest.MonkeyPatch) -> Iterator[VoiceCommandListener]:
    cfg = SkyfallConfig(ECHO_CANCEL=False, AUDIO_DUCK_MODE="off", AUDIO_MIN_MS=0,
                        AUDIO_MAX_SECONDS=1, AUDIO_POSTROLL_MS=0, AUDIO_PREROLL_MS=0)
    voice = VoiceCommandListener(cfg, lambda: None, lambda *_: None, lambda *_: None, lambda _: None)
    monkeypatch.setattr(voice.recorder, "_stream", object())
    yield voice
    voice.stop()


def test_mic_test_cannot_dispatch_a_command(listener: VoiceCommandListener, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = []
    monkeypatch.setattr(listener, "_on_command", lambda *args: commands.append(args))
    monkeypatch.setattr(listener.transcriber, "transcribe", lambda _: "open Claude")
    original = listener.recorder.start

    def simulate_hotkey() -> None:
        original()
        listener.recorder._callback(np.ones(8000, np.float32), 8000, None, None)
        listener.on_press()
        listener.on_release()

    monkeypatch.setattr(listener.recorder, "start", simulate_hotkey)
    assert listener.test_microphone(0)["text"] == "open Claude"
    assert not commands


def test_cancel_pending_transcript(listener: VoiceCommandListener, monkeypatch: pytest.MonkeyPatch) -> None:
    started, release = Future(), Future()
    commands = []

    def decode(_audio: np.ndarray) -> str:
        started.set_result(True)
        return release.result(timeout=3)

    monkeypatch.setattr(listener.transcriber, "transcribe", decode)
    monkeypatch.setattr(listener, "_on_command", lambda *args: commands.append(args))
    listener.on_press()
    listener.recorder._callback(np.ones(8000, np.float32), 8000, None, None)
    listener.on_release()
    assert started.result(timeout=3)
    listener.cancel()
    release.set_result("open Claude")
    listener._pool.shutdown(wait=True)
    assert not commands


def test_truncated_command_is_rejected(listener: VoiceCommandListener, monkeypatch: pytest.MonkeyPatch) -> None:
    errors = []
    commands = []
    monkeypatch.setattr(listener, "_on_state", lambda state, _: errors.append(state))
    monkeypatch.setattr(listener, "_on_command", lambda *args: commands.append(args))
    monkeypatch.setattr(listener.transcriber, "transcribe", lambda _: "partial")
    samples = np.ones(16001, np.float32)
    listener.recorder._callback(samples, len(samples), None, None)
    listener.on_press()
    listener.recorder._callback(samples, len(samples), None, None)
    listener.on_release()
    listener._pool.shutdown(wait=True)
    assert errors[-1] == "error"
    assert not commands


def test_preroll_is_longer_but_skips_skyfalls_own_voice(monkeypatch) -> None:  # noqa: ANN001
    vi = voice_input
    cfg = SkyfallConfig(USE_GPU=False)
    assert cfg.AUDIO_PREROLL_MS == 600
    rec = vi.AudioRecorder(cfg)
    ramp = np.arange(cfg.AUDIO_PREROLL_MS * 16, dtype=np.float32) / 1e5          # 0.6 s, oldest first
    for i in range(0, ramp.size, 320):
        rec._callback(ramp[i:i + 320].reshape(-1, 1), 320, None, None)
    rec.start(0.3)
    kept = rec.stop()
    assert kept.size == 4800 and kept[-1] == ramp[-1]                   # the newest 0.3 s only
    lst = vi.VoiceCommandListener.__new__(vi.VoiceCommandListener)
    lst.cfg = cfg
    now = time.monotonic()
    lst._sound_at = lambda: now - 0.05                                  # Skyfall just spoke
    assert lst._preroll_limit() == vi.SHORT_PREROLL_S
    lst._sound_at = lambda: now - 0.6                                   # quiet for a little while
    assert vi.SHORT_PREROLL_S < lst._preroll_limit() < 0.6
    lst._sound_at = lambda: now - 30                                    # quiet: the full 0.6 s
    assert lst._preroll_limit() is None
    lst._sound_at = None
    assert lst._preroll_limit() is None
