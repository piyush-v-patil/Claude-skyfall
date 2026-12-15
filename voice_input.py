"""Hold-to-talk voice input with speculative screen capture.

Timeline of one voice command::

    t=0      hotkey down  -> recording flag on (300 ms pre-roll already buffered)
                          -> speculative observe() starts on a worker thread
    t=hold   hotkey up    -> recording off, audio handed to faster-whisper
    t+~40ms  transcript   -> on_command(text, speculative_observation_future)

The microphone stream is opened once at startup and never closed, so pressing
the hotkey costs nothing; while idle, the callback only maintains the pre-roll
ring (so the first syllable spoken *as* the key goes down is not lost).
"""

from __future__ import annotations

import glob
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from audio_duck import AudioDucker
from config import SkyfallConfig
from echo_cancel import EchoCanceller
from telemetry import Stopwatch

log = logging.getLogger("skyfall.voice")


def _register_nvidia_dll_dirs() -> None:
    """Make pip-installed CUDA/cuDNN DLLs (nvidia-* wheels) visible to CTranslate2."""
    if sys.platform != "win32":
        return
    for site in sys.path:
        for bin_dir in glob.glob(os.path.join(site, "nvidia", "*", "bin")):
            try:
                os.add_dll_directory(bin_dir)
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
            except (OSError, FileNotFoundError):
                continue


# Whole-transcript phrases Whisper tends to invent from music or silence.
HALLUCINATIONS = {
    "you", "thank you", "thanks", "thanks for watching", "thank you for watching", "thank you so much",
    "bye", "bye bye", "please subscribe", "subscribe", "like and subscribe", "music",
    "subtitles by the amaraorg community", "thanks for listening", "thank you for listening",
}


def _normalise(text: str) -> str:
    return " ".join("".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace()).split())


def is_hallucination(text: str) -> bool:
    return _normalise(text) in HALLUCINATIONS


def list_input_devices() -> list[str]:
    """Microphone names for the Settings window (same host API as the Windows default input)."""
    try:
        import sounddevice as sd  # noqa: PLC0415

        default_in = sd.default.device[0]
        hostapi = sd.query_devices(default_in)["hostapi"] if default_in is not None and default_in >= 0 else 0
        names: list[str] = []
        for dev in sd.query_devices():
            if dev["max_input_channels"] > 0 and dev["hostapi"] == hostapi and dev["name"] not in names:
                names.append(dev["name"])
        return names
    except Exception:  # noqa: BLE001 - no PortAudio / no devices
        return []


def _resolve_input_device(name: str) -> int | None:
    if not name:
        return None
    try:
        import sounddevice as sd  # noqa: PLC0415

        default_in = sd.default.device[0]
        hostapi = sd.query_devices(default_in)["hostapi"] if default_in is not None and default_in >= 0 else None
        matches = [i for i, d in enumerate(sd.query_devices())
                   if d["max_input_channels"] > 0 and d["name"] == name]
        preferred = [i for i in matches if sd.query_devices(i)["hostapi"] == hostapi]
        if preferred or matches:
            return (preferred or matches)[0]
    except Exception:  # noqa: BLE001
        return None
    log.warning("microphone %r not found - using the Windows default", name)
    return None


class AudioRecorder:
    """16 kHz mono float32 capture into a preallocated buffer + pre-roll ring."""

    def __init__(self, cfg: SkyfallConfig, on_level: Callable[[float], None] | None = None,
                 echo: EchoCanceller | None = None) -> None:
        self.sr = cfg.AUDIO_SAMPLE_RATE
        self.echo = echo
        self._max = cfg.AUDIO_MAX_SECONDS * self.sr
        self._buf = np.zeros(self._max, dtype=np.float32)
        self._n = 0
        self._preroll_len = int(cfg.AUDIO_PREROLL_MS * self.sr / 1000)
        self._preroll = np.zeros(self._preroll_len, dtype=np.float32)
        self._preroll_pos = 0
        self._recording = False
        self._lock = threading.Lock()
        self._stream = None
        self._on_level = on_level
        self._device_name = cfg.AUDIO_INPUT_DEVICE
        self.error: str | None = None

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001 - sounddevice API
        if status and status.input_overflow:
            log.debug("audio input overflow")
        mono = indata[:, 0] if indata.ndim > 1 else indata
        if self.echo is not None:
            try:
                capture_ms = max(0.0, (time_info.currentTime - time_info.inputBufferAdcTime) * 1000.0)
            except Exception:  # noqa: BLE001 - some host APIs report no timing
                capture_ms = 0.0
            mono = self.echo.process(mono, capture_ms if capture_ms < 500 else 0.0)
        with self._lock:
            if self._recording:
                take = min(frames, self._max - self._n)
                if take > 0:
                    self._buf[self._n:self._n + take] = mono[:take]
                    self._n += take
            else:
                # Maintain the circular pre-roll buffer.
                n = min(frames, self._preroll_len)
                chunk = mono[-n:]
                end = self._preroll_pos + n
                if end <= self._preroll_len:
                    self._preroll[self._preroll_pos:end] = chunk
                else:
                    first = self._preroll_len - self._preroll_pos
                    self._preroll[self._preroll_pos:] = chunk[:first]
                    self._preroll[:n - first] = chunk[first:]
                self._preroll_pos = end % self._preroll_len
        if self._recording and self._on_level is not None:
            rms = float(np.sqrt(np.mean(np.square(mono)))) if frames else 0.0
            self._on_level(min(1.0, rms * 12.0))

    def open(self) -> None:
        import sounddevice as sd  # noqa: PLC0415 - optional dependency

        try:
            self._stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="float32",
                                          device=_resolve_input_device(self._device_name),
                                          blocksize=int(self.sr * 0.02), latency="low",
                                          callback=self._callback)
            self._stream.start()
        except Exception as exc:  # noqa: BLE001 - no mic / exclusive mode
            self.error = str(exc)
            self._stream = None
            log.warning("microphone unavailable: %s", exc)

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None

    @property
    def available(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        with self._lock:
            # Seed the buffer with the pre-roll, oldest sample first.
            pre = np.concatenate((self._preroll[self._preroll_pos:], self._preroll[:self._preroll_pos]))
            self._buf[:len(pre)] = pre
            self._n = len(pre)
            self._recording = True

    def stop(self) -> np.ndarray:
        with self._lock:
            self._recording = False
            audio = self._buf[:self._n].copy()
            self._n = 0
        return audio


class Transcriber:
    """faster-whisper wrapper: CUDA FP16 large-v3-turbo, or CPU INT8 small.en."""

    def __init__(self, cfg: SkyfallConfig) -> None:
        self.cfg = cfg
        self._model = None
        self.device = "unloaded"
        self.ready = threading.Event()
        self.error: str | None = None
        self._gpu_lock = threading.RLock()   # held while decoding, so game mode can't unload mid-use
        self._offloaded = False

    def load(self) -> None:
        _register_nvidia_dll_dirs()
        from faster_whisper import WhisperModel  # noqa: PLC0415 - heavy import

        cfg = self.cfg
        attempts = []
        if cfg.USE_GPU:
            attempts.append(("cuda", cfg.WHISPER_MODEL_GPU, cfg.WHISPER_COMPUTE_GPU))
        attempts.append(("cpu", cfg.WHISPER_MODEL_CPU, cfg.WHISPER_COMPUTE_CPU))
        for device, model_name, compute in attempts:
            try:
                kwargs = {"device": device, "compute_type": compute}
                if device == "cpu":
                    kwargs["cpu_threads"] = max(2, (os.cpu_count() or 4) // 2)
                model = WhisperModel(model_name, **kwargs)
                # Warm-up: the first decode allocates buffers / picks kernels.
                segments, _ = model.transcribe(np.zeros(self.cfg.AUDIO_SAMPLE_RATE // 2, dtype=np.float32),
                                               beam_size=1, language=self._language(model_name),
                                               vad_filter=self.cfg.WHISPER_VAD)  # also loads the VAD model
                list(segments)
                self._model = model
                self.device = f"{device}:{model_name}/{compute}"
                log.info("speech model ready: %s", self.device)
                self.ready.set()
                return
            except Exception as exc:  # noqa: BLE001 - CUDA/cuDNN missing, no sm_120 kernels, ...
                log.warning("faster-whisper %s/%s on %s failed: %s", model_name, compute, device, exc)
                self.error = str(exc)
        self.ready.set()

    @property
    def offloaded(self) -> bool:
        return self._offloaded

    def release_gpu(self) -> None:
        """Move the speech model to system RAM (game mode). Reloads on the next use."""
        with self._gpu_lock:
            model = self._model
            if model is None or not self.device.startswith("cuda") or self._offloaded:
                return
            try:
                model.model.unload_model(to_cpu=True)
                self._offloaded = True
                log.info("speech model moved off the GPU")
            except Exception as exc:  # noqa: BLE001
                log.warning("could not move the speech model off the GPU: %s", exc)

    def restore_gpu(self) -> None:
        with self._gpu_lock:
            if not self._offloaded or self._model is None:
                return
            try:
                self._model.model.load_model()
                log.info("speech model back on the GPU")
            except Exception as exc:  # noqa: BLE001
                log.warning("could not reload the speech model: %s", exc)
            self._offloaded = False

    def _language(self, model_name: str) -> str | None:
        if model_name.endswith(".en"):
            return "en"
        return self.cfg.WHISPER_LANGUAGE or None

    def transcribe(self, audio: np.ndarray) -> str:
        if not self.ready.wait(timeout=60) or self._model is None:
            raise RuntimeError(f"speech model not available: {self.error}")
        with self._gpu_lock:
            self.restore_gpu()      # no-op unless game mode moved it off the GPU
            name = self.device.split(":", 1)[1].split("/", 1)[0]
            segments, _info = self._model.transcribe(
                audio, beam_size=1, best_of=1, language=self._language(name),
                vad_filter=self.cfg.WHISPER_VAD,
                vad_parameters={"threshold": 0.5, "min_silence_duration_ms": 400, "speech_pad_ms": 250},
                condition_on_previous_text=False, without_timestamps=True, temperature=0.0)
            kept = [s.text.strip() for s in segments
                    # Whisper's own "probably not speech" signal, e.g. music under the voice.
                    if not (getattr(s, "no_speech_prob", 0.0) > 0.6 and getattr(s, "avg_logprob", 0.0) < -0.8)]
        text = " ".join(kept).strip()
        return "" if is_hallucination(text) else text


SpeculativeCapture = Callable[[], object]


class VoiceCommandListener:
    """Glue between the hotkey hook, the recorder, Whisper and the agent."""

    def __init__(
        self,
        cfg: SkyfallConfig,
        speculative_capture: SpeculativeCapture,
        on_command: Callable[[str, Future, dict], None],
        on_state: Callable[[str, dict], None],
        on_level: Callable[[float], None],
    ) -> None:
        self.cfg = cfg
        self.echo: EchoCanceller | None = None
        if cfg.ECHO_CANCEL:
            echo = EchoCanceller(cfg.AUDIO_SAMPLE_RATE)
            if echo.start():
                self.echo = echo
        self.recorder = AudioRecorder(cfg, on_level=on_level, echo=self.echo)
        duck_mode = "mute" if cfg.AUDIO_DUCK_MODE == "auto" else cfg.AUDIO_DUCK_MODE
        self.ducker = AudioDucker(duck_mode, max_hold_s=cfg.AUDIO_MAX_SECONDS + 2)
        self.transcriber = Transcriber(cfg)
        self._capture = speculative_capture
        self._on_command = on_command
        self._on_state = on_state
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="voice")
        self._pressed_at = 0.0
        self._spec_future: Future | None = None
        self._active = False
        self.enabled = True

    def start(self) -> None:
        self.recorder.open()
        threading.Thread(target=self.transcriber.load, name="whisper-load", daemon=True).start()

    def stop(self) -> None:
        self.recorder.close()
        if self.echo is not None:
            self.echo.stop()
        self.ducker.close()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _should_duck(self) -> bool:
        if self.cfg.AUDIO_DUCK_MODE != "auto":
            return True
        # Automatic: echo cancellation handles speaker sound; mute only as a fallback.
        return self.echo is None or not self.echo.active

    # ------------------------------------------------------------ hotkey side
    def on_press(self) -> None:
        if not self.enabled or self._active:
            return
        if not self.recorder.available:
            self._on_state("error", {"message": f"Microphone unavailable: {self.recorder.error}"})
            return
        self._active = True
        self._pressed_at = time.perf_counter()
        if self.transcriber.offloaded:
            self._pool.submit(self.transcriber.restore_gpu)   # reload while the user is still talking
        if self._should_duck():
            self.ducker.duck()      # quiet the speakers so they don't bleed into the mic
        self.recorder.start()
        # t = 0 ms: grab the screen + UIA tree while the user is still talking.
        self._spec_future = self._pool.submit(self._capture)
        self._on_state("listening", {})

    def on_release(self) -> None:
        if not self._active:
            return
        self._active = False
        audio = self.recorder.stop()
        self.ducker.restore()
        held_ms = (time.perf_counter() - self._pressed_at) * 1000
        spec = self._spec_future
        self._spec_future = None
        if held_ms < self.cfg.AUDIO_MIN_MS or audio.size < self.cfg.AUDIO_SAMPLE_RATE * 0.2:
            self._on_state("idle", {"message": "Hold the key while you speak"})
            return
        self._on_state("transcribing", {})
        self._pool.submit(self._finish, audio, spec, held_ms)

    def _finish(self, audio: np.ndarray, spec: Future | None, held_ms: float) -> None:
        try:
            with Stopwatch() as sw:
                text = self.transcriber.transcribe(audio)
        except Exception as exc:
            log.exception("transcription failed")
            self._on_state("error", {"message": f"Transcription failed: {exc}"})
            return
        if not text or not any(ch.isalnum() for ch in text):
            self._on_state("idle", {"message": "Didn't catch that"})
            return
        if spec is None:
            spec = Future()
            spec.set_result(None)
        meta = {"stt_ms": sw.ms, "speech_ms": held_ms, "stt_device": self.transcriber.device}
        self._on_command(text, spec, meta)
