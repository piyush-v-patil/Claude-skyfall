"""Speaking (Kokoro) and Parakeet helpers, with stand-ins for the models and the sound card."""

from __future__ import annotations

import dataclasses
import os
import sys
import time
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent
import speech_output as so
from config import SkyfallConfig
from voice_input import Transcriber, split_long


def test_results_are_cleaned_up_for_speaking() -> None:
    assert so.speakable("**Done.** Opened [Chrome](https://x.y) - see https://a.b/c") == \
        "Done. Opened Chrome - see a link."
    assert so.speakable("## Found 2 files\n- report.pdf\n1. notes.txt") == "Found 2 files. report.pdf. notes.txt."
    long = "This sentence is here to fill space. " * 30
    spoken = so.speakable(long)
    assert len(spoken) < so.MAX_SPOKEN_CHARS + 40 and spoken.endswith("The rest is on screen.")


def test_first_sentence_is_spoken_on_its_own() -> None:
    parts = so.sentences("Done. I opened Notepad. Ok. Then I saved the file as notes dot txt.")
    assert parts[0] == "Done."
    assert all(len(p) >= 3 for p in parts)


def test_pinned_model_files() -> None:
    for name, (size, sha) in so.MODEL_FILES.items():
        assert size > 1_000_000 and len(sha) == 64, name


@pytest.fixture
def speaker(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    played: list[int] = []
    opened: list[int] = []

    class Stream:
        def __init__(self, **_kw: object) -> None:
            opened.append(1)

        def start(self) -> None: ...
        def stop(self) -> None: ...
        def abort(self) -> None: ...
        def close(self) -> None: ...

        def write(self, block: np.ndarray) -> None:
            played.append(len(block))
            time.sleep(len(block) / so.SAMPLE_RATE / 10)       # 10x real time keeps the test quick

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(OutputStream=Stream))
    spoken: list[tuple[str, str]] = []

    class FakeKokoro:
        def create(self, text: str, voice: str, speed: float, lang: str) -> tuple[np.ndarray, int]:
            spoken.append((text, voice))
            return np.zeros(int(so.SAMPLE_RATE * 0.05 * len(text.split())), np.float32), so.SAMPLE_RATE

    sp = so.Speaker(True, "af_heart", 1.0)
    monkeypatch.setattr(sp, "_ensure_loaded", FakeKokoro)
    sp.opened = opened
    yield sp, spoken, played
    sp.close()


def _wait(cond, timeout: float = 3.0) -> None:  # noqa: ANN001
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)


def test_speaks_every_sentence(speaker) -> None:  # noqa: ANN001
    sp, spoken, played = speaker
    sp.say("Done. I opened Notepad and typed your note.")
    _wait(lambda: len(spoken) == 2 and not sp.speaking and sp._audio.empty())
    assert [t for t, _ in spoken] == ["Done.", "I opened Notepad and typed your note."]
    assert played


def test_disabled_speaker_is_silent_except_preview(speaker) -> None:  # noqa: ANN001
    sp, spoken, _played = speaker
    sp.enabled = False
    sp.say("Done.")
    time.sleep(0.2)
    assert spoken == []
    sp.say("Preview.", force=True, voice="bf_emma")
    _wait(lambda: spoken)
    assert spoken == [("Preview.", "bf_emma")]


def test_stop_drops_the_rest(speaker) -> None:  # noqa: ANN001
    sp, spoken, played = speaker
    sp.say(" ".join(f"Sentence number {i} is long enough to stand alone here." for i in range(20)))
    _wait(lambda: played)
    sp.stop()
    time.sleep(0.3)
    count = len(spoken)
    time.sleep(0.3)
    assert len(spoken) == count < 20                 # nothing more synthesised after stop()


def test_split_long_audio_at_quiet_points() -> None:
    sr = 16000
    tone = np.sin(np.arange(sr * 9) / 3).astype(np.float32)
    gap = np.zeros(sr // 2, np.float32)
    audio = np.concatenate([tone, gap, tone, gap, tone, gap, tone, gap, tone])     # ~47 s
    chunks = split_long(audio, sr, max_s=20)
    assert sum(len(c) for c in chunks) == len(audio)
    assert all(len(c) <= 20 * sr for c in chunks) and len(chunks) == 3
    for c in chunks[:-1]:
        assert float(np.abs(c[-200:]).max()) < 1e-3            # cut inside a silent gap


def test_parakeet_engine_is_used_and_whisper_is_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class FakeParakeet:
        def recognize(self, audio: np.ndarray, sample_rate: int) -> str:
            calls.append("recognize")
            return "open notepad" if audio.size > 8000 else ""

    fake_asr = types.SimpleNamespace(load_model=lambda name, quantization=None: (calls.append(f"load {quantization}"),
                                                                                FakeParakeet())[1])
    monkeypatch.setitem(sys.modules, "onnx_asr", fake_asr)
    cfg = dataclasses.replace(SkyfallConfig(), STT_ENGINE="parakeet-int8", WHISPER_VAD=False)
    tr = Transcriber(cfg)
    tr.load()
    assert tr.device == "cpu:parakeet-tdt-0.6b-v2/int8" and calls[0] == "load int8"
    assert tr.transcribe(np.full(16000, 0.1, np.float32)) == "open notepad"

    def broken(name: str, quantization: str | None = None) -> None:
        raise OSError("download failed")

    monkeypatch.setitem(sys.modules, "onnx_asr", types.SimpleNamespace(load_model=broken))
    fell_back: list[bool] = []
    tr2 = Transcriber(cfg)
    monkeypatch.setattr(tr2, "_load_whisper", lambda: fell_back.append(True))
    tr2.load()
    assert fell_back == [True]


def test_short_recap_is_the_default_and_done_is_an_option() -> None:
    assert SkyfallConfig().REPLY_STYLE == "recap"
    recap, brief = agent.system_prompt("recap"), agent.system_prompt("brief")
    assert "short recap" in recap and "which app" in recap
    assert 'exactly "Done."' in brief
    assert agent.system_prompt("detailed") == recap               # the old name still works
    assert "{finish_rule}" not in recap + brief
    with pytest.raises(ValueError):
        dataclasses.replace(SkyfallConfig(), REPLY_STYLE="chatty").validate()


def test_chimes_are_short_soft_and_distinct() -> None:
    sounds = {k: so.chime(k) for k in ("done", "attention", "error")}
    for k, a in sounds.items():
        assert 0.3 < a.size / so.SAMPLE_RATE < 0.7, k               # short
        assert float(np.max(np.abs(a))) <= 0.31, k                  # never loud
        assert abs(float(a[-1])) < 1e-3, k                          # no click at the end
    assert not np.array_equal(sounds["done"], sounds["attention"])


def test_chime_plays_before_the_recap(speaker) -> None:  # noqa: ANN001
    sp, spoken, played = speaker
    sp.say("Saved notes.txt to Documents.", sound="done")
    _wait(lambda: spoken and len(played) > 3)
    assert spoken[0][0] == "Saved notes.txt to Documents."
    _wait(lambda: not sp.speaking and sp._audio.empty())
    sp.enabled = False
    played.clear()
    spoken.clear()
    sp.say("Done.", sound="done")                                   # speaking off: the chime still plays
    _wait(lambda: played)
    assert played and spoken == []
    _wait(lambda: not sp.speaking and sp._audio.empty())
    sp.sounds = False
    played.clear()
    sp.say("Done.", sound="done")
    time.sleep(0.2)
    assert played == []                                            # both off: silence


def test_one_reply_plays_through_one_stream_with_a_lead_in(speaker) -> None:  # noqa: ANN001
    sp, spoken, played = speaker
    sp.say("Done. I opened Notepad. Then I typed your note and saved it as notes dot txt.", sound="done")
    _wait(lambda: len(spoken) == 3 and not sp.speaking and sp._audio.empty())
    assert len(sp.opened) == 1                                 # no reopening (and no gap) per sentence
    assert played[0] == int(so.SAMPLE_RATE * so.LEAD_IN_S)     # silence first: the device wakes up on it


def test_a_long_first_sentence_starts_with_a_short_clause() -> None:
    parts = so.sentences("It's 24 degrees and sunny in Pune right now, with a light breeze from the west. "
                         "No rain today.")
    assert parts[0] == "It's 24 degrees and sunny in Pune right now,"
    assert parts[1].startswith("with a light breeze")


def test_kokoro_is_kept_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[list[str]] = []

    class FakeKokoro:
        @classmethod
        def from_session(cls, session: object, voices: str) -> str:
            return "kokoro"

    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=FakeKokoro))
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(
        InferenceSession=lambda path, providers: made.append(providers)))
    assert so.load_kokoro(so.MODEL_DIR) == "kokoro"
    assert made == [["CPUExecutionProvider"]]
