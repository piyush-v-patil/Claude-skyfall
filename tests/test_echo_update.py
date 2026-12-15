"""Echo cancellation, the updater and game-mode helpers."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os_control as osc
import updater
from echo_cancel import EchoCanceller

SR, BLOCK = 16000, 320


def _speechlike(seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    x *= np.exp(-((f - 500) / 300) ** 2) + 0.6 * np.exp(-((f - 1500) / 400) ** 2)
    sig = np.fft.irfft(x, n)
    env = np.convolve(np.repeat(rng.uniform(0, 1, n // 1600 + 1) > 0.3, 1600)[:n] * 1.0, np.hanning(800) / 400, "same")
    sig *= env
    return (sig / np.max(np.abs(sig)) * 0.5).astype(np.float32)


def _db(x: np.ndarray) -> float:
    return 10 * np.log10(float(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def _run(ec: EchoCanceller, speaker: np.ndarray, mic: np.ndarray, lead: int, jitter: bool) -> np.ndarray:
    rng = np.random.default_rng(3)
    out, pushed = np.zeros_like(mic), 0
    for i in range(0, len(mic) - BLOCK + 1, BLOCK):
        target = min(len(speaker), i + BLOCK + lead)
        while pushed < target:
            if jitter and rng.random() < 0.15:
                break                                   # loopback packet arrives late
            n = int(rng.integers(160, 640)) if jitter else 160
            ec.push_reference(speaker[pushed:pushed + n])
            pushed += n
        out[i:i + BLOCK] = ec.process(mic[i:i + BLOCK], capture_delay_ms=10)
    return out


@pytest.mark.parametrize("jitter", [False, True])
def test_speaker_echo_is_removed_and_voice_kept(jitter: bool) -> None:
    pytest.importorskip("livekit.rtc")
    speaker = _speechlike(8, 2)
    rir = np.random.default_rng(1).standard_normal(1600) * np.exp(-np.arange(1600) / 400)
    rir[0] += 3
    rir /= np.sum(np.abs(rir)) / 2
    delay = int(0.045 * SR)
    echo = np.concatenate([np.zeros(delay), np.convolve(speaker, rir)[:len(speaker) - delay]]).astype(np.float32) * 2
    voice = np.zeros_like(speaker)
    voice[5 * SR:7 * SR] = _speechlike(2, 9) * 0.3
    w = slice(5 * SR, 7 * SR)

    def fresh() -> EchoCanceller:
        ec = EchoCanceller(SR)
        assert ec.start(loopback=False)
        return ec

    residual = _run(fresh(), speaker, echo, int(0.02 * SR), jitter)
    both = _run(fresh(), speaker, echo + voice, int(0.02 * SR), jitter)
    alone = _run(fresh(), np.zeros_like(speaker), voice, int(0.02 * SR), jitter=False)

    assert _db(echo[w]) - _db(voice[w]) > -6                 # echo was nearly as loud as the voice
    assert _db(residual[w]) - _db(voice[w]) < -20            # ...and is now far below it
    assert abs(_db(both[w]) - _db(alone[w])) < 4             # the voice itself survives


def test_echo_canceller_passes_audio_through_when_unavailable() -> None:
    ec = EchoCanceller(SR)                                   # never started
    block = np.linspace(-0.5, 0.5, BLOCK, dtype=np.float32)
    assert np.array_equal(ec.process(block), block)
    assert not ec.active


def test_reference_buffer_stays_bounded() -> None:
    ec = EchoCanceller(SR)
    for _ in range(100):
        ec.push_reference(np.ones(1000, dtype=np.float32))
    assert ec._ref_n <= ec._cap


def test_update_check_states() -> None:
    sha_a, sha_b = "a" * 40, "b" * 40
    assert not updater.UpdateCheck(sha_a, sha_a).available
    assert updater.UpdateCheck(sha_a, sha_b).available
    assert updater.UpdateCheck(None, sha_b).available
    failed = updater.UpdateCheck(sha_a, None, "offline")
    assert not failed.available and "offline" in failed.summary


def test_update_script_waits_for_skyfall_and_quotes_the_path() -> None:
    script = updater.update_script(4242, updater.Path(r"C:\Users\o'neil\Claude-Skyfall"))
    assert "Get-Process -Id 4242" in script
    assert r"'C:\Users\o''neil\Claude-Skyfall'" in script
    assert updater.GET_URL in script and "-Yes" in script


def test_fullscreen_probe_is_safe_off_windows() -> None:
    if not osc.IS_WINDOWS:
        assert osc.fullscreen_app_in_front() is False
