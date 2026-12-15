"""Exercise the actual voice path without downloading weights or requiring CUDA."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from config import SkyfallConfig
from settings_window import describe_mic_test
from voice_input import Transcriber


@pytest.mark.parametrize(("gpu", "cuda", "silent", "expected"), [
    (False, True, False, ["cpu"]),
    (True, True, False, ["cuda"]),
    (True, False, False, ["cpu"]),
    (True, True, True, ["cuda", "cpu"]),
])
def test_parakeet_device(monkeypatch: pytest.MonkeyPatch, gpu: bool, cuda: bool, silent: bool,
                         expected: list[str]) -> None:
    loads = []
    answers = iter(["  Open Claude.  ", "Thanks for watching!"])

    def recognize(audio: np.ndarray, sample_rate: int = 16000) -> str:
        assert sample_rate == 16000
        assert audio.dtype == np.float32
        return next(answers) if audio.any() else ""

    def load(name: str, *, providers: list[str] | None = None, quantization: str | None = None) -> SimpleNamespace:
        assert name == "nemo-parakeet-tdt-0.6b-v2"
        is_gpu = providers and providers[0] == "CUDAExecutionProvider"
        assert quantization is None
        loads.append("cuda" if is_gpu else "cpu")
        encoder = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"] if silent else providers)
        return SimpleNamespace(asr=SimpleNamespace(_encoder=encoder), recognize=recognize)

    available = ["CUDAExecutionProvider"] if cuda else ["CPUExecutionProvider"]
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda: available,
                                                                        preload_dlls=lambda: None))
    monkeypatch.setitem(sys.modules, "onnx_asr", SimpleNamespace(load_model=load))
    tr = Transcriber(SkyfallConfig(STT_ENGINE="parakeet", USE_GPU=gpu, WHISPER_VAD=False))
    tr.load()
    assert loads == expected
    assert tr.device.startswith(expected[-1] + ":parakeet")
    assert tr.status() == ("Parakeet TDT V2 · GPU" if expected[-1] == "cuda" else "Parakeet TDT V2 · CPU")
    verdict = describe_mic_test({"level": 0.4, "device": tr.device})
    assert ("on GPU" if expected[-1] == "cuda" else "on CPU") in verdict
    tr.release_gpu()
    assert tr.offloaded == (expected[-1] == "cuda")
    audio = np.full(16000, 0.25, dtype=np.float32)
    assert tr.transcribe(audio) == "Open Claude."
    assert not tr.offloaded
    assert loads == (["cuda", "cuda"] if expected == ["cuda"] else expected)
    assert tr.transcribe(audio) == ""


def test_failed_download_reports_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*_args: object, **_kwargs: object) -> None:
        raise OSError("weights unavailable")

    monkeypatch.setitem(sys.modules, "onnx_asr", SimpleNamespace(load_model=unavailable))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    tr = Transcriber(SkyfallConfig(STT_ENGINE="parakeet", USE_GPU=False))
    monkeypatch.setattr(tr, "_load_whisper", unavailable)
    tr.load()
    assert tr.ready.is_set()
    with pytest.raises(RuntimeError, match="weights unavailable"):
        tr.transcribe(np.zeros(16000, np.float32))


def test_speech_engine_validation() -> None:
    assert SkyfallConfig().STT_ENGINE == "parakeet"
    with pytest.raises(ValueError, match="STT_ENGINE"):
        SkyfallConfig(STT_ENGINE="unsupported").validate()
