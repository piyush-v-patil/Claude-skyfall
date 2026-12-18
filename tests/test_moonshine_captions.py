"""The optional Moonshine caption engine, run against a fake library (no model, no download)."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

import config
import moonshine_stt as ms
import voice_input as vi
from config import SkyfallConfig


class _Stream:
    def __init__(self) -> None:
        self.fed = 0
        self.stopped = False

    def start(self) -> None: ...

    def add_audio(self, samples: list[float], sr: int) -> None:
        assert sr == 16000
        self.fed += len(samples)

    def update_transcription(self) -> SimpleNamespace:
        return SimpleNamespace(lines=[SimpleNamespace(text=f" heard {self.fed} "), SimpleNamespace(text="")])

    def stop(self) -> None:
        self.stopped = True


class _Transcriber:
    def __init__(self, path: str, arch: object) -> None:
        self.streams: list[_Stream] = []

    def create_stream(self, update_interval: float) -> _Stream:
        assert update_interval >= 3600.0                 # the library must never run its own passes
        self.streams.append(_Stream())
        return self.streams[-1]

    def close(self) -> None: ...


def _library() -> SimpleNamespace:
    return SimpleNamespace(Transcriber=_Transcriber, ModelArch=lambda n: n)


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, tmp_path) -> ms.MoonshineCaptions:  # noqa: ANN001
    monkeypatch.setattr(ms, "ensure_model", lambda *a, **k: tmp_path)
    return ms.MoonshineCaptions(library=_library())


def test_only_the_new_audio_is_fed_each_pass(engine: ms.MoonshineCaptions) -> None:
    engine.begin()
    audio = np.zeros(16000, np.float32)
    assert engine.update(audio) == "heard 16000"
    assert engine.update(np.zeros(24000, np.float32)) == "heard 24000"     # 8000 new samples, not 24000 more
    engine.end()
    assert engine._transcriber.streams[0].stopped


def test_a_new_turn_starts_from_nothing(engine: ms.MoonshineCaptions) -> None:
    engine.begin()
    engine.update(np.zeros(8000, np.float32))
    engine.end()
    engine.begin()
    assert engine.update(np.zeros(4000, np.float32)) == "heard 4000"


def test_a_missing_engine_falls_back_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> None:
        raise OSError("no network")

    monkeypatch.setattr(ms, "ensure_model", boom)
    assert ms.load_engine() is None


def test_the_caption_engine_setting_is_live(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SkyfallConfig(USE_GPU=False, ECHO_CANCEL=False)
    lst = vi.VoiceCommandListener(cfg, speculative_capture=lambda: None, on_command=lambda *a: None,
                                  on_state=lambda *a: None, on_level=lambda v: None, on_caption=lambda t: None)
    loaded: list[int] = []
    fake = ms.MoonshineCaptions.__new__(ms.MoonshineCaptions)
    monkeypatch.setattr(ms, "load_engine", lambda *a, **k: loaded.append(1) or fake)
    try:
        assert lst._caption_engine() is None             # default: Parakeet, nothing loaded
        assert not loaded
        config.set_live("CAPTION_ENGINE", "moonshine")
        lst._caption_engine()                            # starts the background load; Parakeet until ready
        for _ in range(50):
            if lst._moon is not None:
                break
            time.sleep(0.02)
        assert lst._caption_engine() is fake and loaded == [1]
        config.set_live("CAPTION_ENGINE", "parakeet")
        assert lst._caption_engine() is None             # switched back without a restart
    finally:
        config.OVERRIDES.clear()
