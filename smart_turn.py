"""Smart end-of-turn: has the speaker finished the sentence?

Pipecat's Smart Turn v3.2 (BSD-2-Clause, https://huggingface.co/pipecat-ai/smart-turn-v3) is an 8 MB
int8 ONNX model (a Whisper-tiny encoder with a small classifier head). It listens to the last 8 seconds of
audio and says how likely it is that the turn is complete, from the rhythm and intonation of the voice, not
the words. A fixed "quiet for 0.55 s" rule cannot tell "open Spotify ... (thinking)" from "open Spotify."
(finished); this can, so a finished command can go after a short pause instead of a long one.

Only numpy and onnxruntime are used. The audio features are reproduced exactly (Whisper's log-mel front end:
8 s window, zero padding at the start, per-clip normalisation, 80 slaney mels, hop 160): tests/test_smart_turn.py
checks them against the reference implementation's published constants, and the module's numbers were
checked against transformers' WhisperFeatureExtractor when it was written.

The model file is downloaded once into ``models/smart_turn`` and checked against a pinned size and SHA-256.
If it is missing, still downloading, or anything fails, callers simply keep the classic silence rule.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np

log = logging.getLogger("skyfall.smart_turn")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "smart_turn"
MODEL_FILE = "smart-turn-v3.2-cpu.onnx"
RETRY_AFTER_S = 300.0                          # after a failed download, try again no sooner than this
MODEL_SIZE = 8679182
MODEL_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
# Pinned to the commit the size and hash above were taken from, so a later upload can't change what we load.
MODEL_URL = ("https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/"
             "f766f81d3cfdf7737ac64aad813d91bbfd56bf93/" + MODEL_FILE)

SAMPLE_RATE = 16000
WINDOW_S = 8
N_FFT = 400
HOP = 160
N_MELS = 80
N_FRAMES = WINDOW_S * SAMPLE_RATE // HOP          # 800 (Whisper's 801 STFT frames, the last one dropped)


# ------------------------------------------------------------------ features
def _hz_to_mel(freq: np.ndarray) -> np.ndarray:
    """Slaney mel scale: linear below 1 kHz, logarithmic above."""
    f_sp = 200.0 / 3
    mels = np.asarray(freq, dtype=np.float64) / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(freq >= min_log_hz, min_log_mel + np.log(np.maximum(freq, 1e-9) / min_log_hz) / logstep, mels)


def _mel_to_hz(mels: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3
    freq = f_sp * np.asarray(mels, dtype=np.float64)
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(mels >= min_log_mel, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freq)


def mel_filters() -> np.ndarray:
    """(201, 80) triangular filters, slaney scale and slaney area normalisation, 0-8000 Hz."""
    n_bins = 1 + N_FFT // 2
    mel_min, mel_max = _hz_to_mel(np.array(0.0)), _hz_to_mel(np.array(SAMPLE_RATE / 2))
    edges = _mel_to_hz(np.linspace(float(mel_min), float(mel_max), N_MELS + 2))
    fft_freqs = np.linspace(0.0, SAMPLE_RATE // 2, n_bins)
    diff = np.diff(edges)
    slopes = edges[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    filters = np.maximum(0.0, np.minimum(down, up))
    filters *= (2.0 / (edges[2:N_MELS + 2] - edges[:N_MELS]))[None, :]
    return filters


_FILTERS: np.ndarray | None = None
_WINDOW = np.hanning(N_FFT + 1)[:-1]                 # periodic Hann, as Whisper's extractor uses


def log_mel_features(audio: np.ndarray) -> np.ndarray:
    """(80, 800) float32 features for the last 8 s of ``audio`` (16 kHz mono float), exactly as the
    reference ``predict_endpoint`` builds them."""
    global _FILTERS
    if _FILTERS is None:
        _FILTERS = mel_filters().astype(np.float64)
    n = WINDOW_S * SAMPLE_RATE
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size > n:
        x = x[-n:]
    elif x.size < n:
        x = np.pad(x, (n - x.size, 0))                 # zeros at the START: the speech sits at the end
    x = x.astype(np.float64)
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)       # zero mean, unit variance over the whole 8 s
    padded = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]      # (801, 400)
    power = np.abs(np.fft.rfft(frames * _WINDOW, axis=1)) ** 2                      # (801, 201)
    mel = np.maximum(1e-10, _FILTERS.T @ power.T)                                    # (80, 801)
    log_spec = np.log10(mel)[:, :-1]                                                 # (80, 800)
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


# --------------------------------------------------------------------- model
class SmartTurn:
    """The ONNX model. ``probability(audio)`` is the chance the speaker has finished (0..1)."""

    def __init__(self, path: Path, threads: int = 1) -> None:
        import onnxruntime as ort  # noqa: PLC0415 - heavy import, only when the feature is on

        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = max(1, threads)    # leave the cores to speech recognition
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self._lock = threading.Lock()
        self.probability(np.zeros(SAMPLE_RATE, np.float32))   # warm up (the first run builds its buffers)

    def probability(self, audio: np.ndarray) -> float:
        features = log_mel_features(audio)[None]
        with self._lock:
            out = self._session.run(None, {"input_features": features})
        return float(np.asarray(out[0]).reshape(-1)[0])


# ------------------------------------------------------------------ download
def model_path() -> Path:
    return MODEL_DIR / MODEL_FILE


_VERIFIED: set[str] = set()                    # files whose hash was checked in this process


def model_ready() -> bool:
    p = model_path()
    if not (p.is_file() and p.stat().st_size == MODEL_SIZE):
        return False
    key = str(p)
    if key not in _VERIFIED:                    # a same-size file that is not the pinned model is not used
        if hashlib.sha256(p.read_bytes()).hexdigest() != MODEL_SHA256:
            return False
        _VERIFIED.add(key)
    return True


def ensure_model(progress: Callable[[str], None] | None = None) -> Path:
    """Download the model if it is missing and verify it (pinned size and SHA-256). Raises on failure."""
    dest = model_path()
    if model_ready():
        return dest
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(f"downloading the end-of-turn model ({MODEL_SIZE / 1e6:.0f} MB)")
    part = dest.with_suffix(dest.suffix + ".part")
    digest = hashlib.sha256()
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Claude-Skyfall"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as fh:  # noqa: S310
        got = 0
        while chunk := resp.read(1 << 20):
            got += len(chunk)
            if got > MODEL_SIZE:                # more than the pinned size: stop reading, it will not pass
                break
            digest.update(chunk)
            fh.write(chunk)
    if part.stat().st_size != MODEL_SIZE or digest.hexdigest() != MODEL_SHA256:
        part.unlink(missing_ok=True)
        raise RuntimeError("the end-of-turn model failed its integrity check - try again later")
    part.replace(dest)
    return dest


class Loader:
    """Loads the model on a background thread the first time it is wanted. ``get()`` never blocks:
    it returns the model once it is ready, else None (and callers use the classic silence rule)."""

    def __init__(self, threads: int = 1) -> None:
        self._threads = threads
        self._model: SmartTurn | None = None
        self._started = False
        self._failed_at = 0.0
        self._lock = threading.Lock()
        self.error: str | None = None

    def get(self) -> SmartTurn | None:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._started and self.error is not None and time.monotonic() - self._failed_at > RETRY_AFTER_S:
                self._started = False           # a failed download is retried now and then, not never
            if not self._started:
                self._started = True
                self.error = None
                threading.Thread(target=self._load, name="smart-turn-load", daemon=True).start()
        return self._model

    def _load(self) -> None:
        try:
            self._model = SmartTurn(ensure_model(log.info), self._threads)
            self.error = None
            log.info("end-of-turn model ready")
        except Exception as exc:  # noqa: BLE001 - offline, no onnxruntime, bad download: classic rule it is
            self.error = str(exc)
            self._failed_at = time.monotonic()
            log.warning("smart end-of-turn unavailable: %s", exc)
