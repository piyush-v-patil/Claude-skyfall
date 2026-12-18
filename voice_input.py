"""Hold-to-talk voice input with speculative screen capture.

Timeline of one voice command::

    t=0      hotkey down  -> recording flag on (300 ms pre-roll already buffered)
                          -> observe early only if instant commands are off
    t=hold   hotkey up    -> recording off, audio handed to the selected local engine
    t+~40ms  transcript   -> on_command(text, speculative_observation_future)

The microphone stream is opened once at startup and never closed, so pressing
the hotkey costs nothing; while idle, the callback only maintains the pre-roll
ring (so the first syllable spoken *as* the key goes down is not lost).
"""

from __future__ import annotations

import glob
import logging
import os
import queue
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

import smart_turn
from audio_duck import AudioDucker
from config import SkyfallConfig, flag
from echo_cancel import EchoCanceller
from hands_free import Addressee, SpeechDetector, ends_mid_phrase
from parakeet import Parakeet
from telemetry import Stopwatch
from turn_taking import Speculator, end_decision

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


def quietest_point(audio: np.ndarray, lo: int, hi: int, sr: int = 16000) -> int:
    """Sample index of the quietest 50 ms between ``lo`` and ``hi`` (a gap between words)."""
    hop = sr // 20
    lo, hi = max(0, lo), min(audio.size, hi)
    if hi - lo < hop * 2:
        return max(lo, min(hi, (lo + hi) // 2))
    energies = [float(np.mean(audio[i:i + hop] ** 2)) for i in range(lo, hi - hop + 1, hop)]
    return lo + int(np.argmin(energies)) * hop + hop // 2


def still_speaking(audio: np.ndarray, sr: int = 16000, tail_ms: int = 240) -> bool:
    """Was the user still talking when they let go? Compares the last ~quarter second with the
    loudness of their speech in this recording (relative, so it works in quiet and noisy rooms)."""
    frame = sr // 50                                             # 20 ms
    n = audio.size // frame
    if n < 8:
        return True                                              # too short to judge: wait to be safe
    rms = np.sqrt(np.mean(np.square(audio[: n * frame].reshape(n, frame)), axis=1))
    speech = float(np.percentile(rms, 90))
    tail = float(rms[-max(1, tail_ms // 20):].max())
    return tail > max(0.25 * speech, 0.004)


def normalise_level(audio: np.ndarray, target: float = 0.5, max_gain: float = 20.0) -> np.ndarray:
    """Bring quiet speech up to a steady level, as browser dictation's auto-gain does.

    Uses the 99.5th percentile rather than the peak, so a key click doesn't set the gain.
    """
    if audio.size == 0:
        return audio
    level = float(np.percentile(np.abs(audio), 99.5))
    if level < 1e-4:
        return audio                       # silence: nothing to bring up
    gain = min(max_gain, target / level)
    if gain <= 1.0:
        return audio
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


def vocabulary_prompt(words: str, extra: Iterable[str] = ()) -> str:
    """Whisper prompt from the user's custom words (and the PC's app names): biases recognition toward them.

    Whisper keeps only the END of an over-long prompt, so the user's own words go last and win.
    Parakeet (onnx-asr) has no hotword or prompt input, so there the same help comes from the
    app-name correction in app_names.py instead.
    """
    own = [w.strip() for w in words.replace("\n", ",").split(",") if w.strip()]
    seen = {w.lower() for w in own}
    apps = [w for w in dict.fromkeys(e.strip() for e in extra) if w and w.lower() not in seen][:25]
    items = [*apps, *own[:40]]
    return ", ".join(items) + "." if items else ""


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


CAPTION_EVERY_S = 0.25        # live captions: at most this often...
CAPTION_DUTY = 1.0            # ...and idle at least as long as each pass took (<= ~half the CPU while talking)
CAPTION_COMMIT_S = 3.5        # once the unsettled part is this long, lock in its older part, so each
CAPTION_CUT_MIN_S = 2.0       # pass stays short; each locked-in piece keeps at least this much speech
SWITCH_SILENCE_FLOOR = 4e-5   # about -88 dBFS: below any real mic's noise, above digital mute
SWITCH_ARMED_S = 0.4          # this much digital silence first (a muted mic), so open mics never trigger
SWITCH_RELEASE_S = 0.35       # silence this long after talking = the switch was released


class AudioRecorder:
    """16 kHz mono float32 capture into a preallocated buffer + pre-roll ring."""

    def __init__(self, cfg: SkyfallConfig, on_level: Callable[[float], None] | None = None,
                 echo: EchoCanceller | None = None) -> None:
        self.sr = cfg.AUDIO_SAMPLE_RATE
        self.echo = echo
        self._max = cfg.AUDIO_MAX_SECONDS * self.sr + int(
            (max(cfg.AUDIO_PREROLL_MS / 1000, BARGE_PREROLL_S) + cfg.AUDIO_POSTROLL_MS / 1000) * self.sr)
        self._after_preroll = cfg.AUDIO_MAX_SECONDS * self.sr + int(cfg.AUDIO_POSTROLL_MS * self.sr / 1000)
        self._limit = self._max     # this recording: its pre-roll plus the longest command allowed
        self.truncated = False
        self._buf = np.zeros(self._max, dtype=np.float32)
        self._n = 0
        # The ring keeps at least BARGE_PREROLL_S: a talk-over turn is only confirmed ~0.6 s in.
        self._preroll_len = int(max(cfg.AUDIO_PREROLL_MS / 1000, BARGE_PREROLL_S) * self.sr)
        self._default_preroll_s = cfg.AUDIO_PREROLL_MS / 1000
        self._preroll = np.zeros(self._preroll_len, dtype=np.float32)
        self._preroll_pos = 0
        self._recording = False
        self._lock = threading.Lock()
        self._stream = None
        self._on_level = on_level
        self._device_name = cfg.AUDIO_INPUT_DEVICE
        self.error: str | None = None
        self.overflows = 0          # audio blocks Windows dropped during the current recording
        # Mic switch: a hardware push-to-talk (mute) switch sends digital silence while released.
        self.on_switch: Callable[[bool], None] | None = None
        self.switch_open = False
        self.digital_silence = False
        self._silent_run = 0.0
        # Hands-free: every (echo-cancelled) block is also shown to the speech detector.
        self.on_block: Callable[[np.ndarray], None] | None = None

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001 - sounddevice API
        mono = indata[:, 0] if indata.ndim > 1 else indata
        # No noise suppression or denoising here, on purpose: put in front of a modern recogniser it
        # RAISES the word error rate (arXiv 2512.17562, 2603.04710). Echo cancellation below removes only
        # Skyfall's own speech, which the recogniser cannot undo; everything else goes through untouched.
        self._track_switch(mono, frames)
        if self.echo is not None:
            try:
                capture_ms = max(0.0, (time_info.currentTime - time_info.inputBufferAdcTime) * 1000.0)
            except Exception:  # noqa: BLE001 - some host APIs report no timing
                capture_ms = 0.0
            mono = self.echo.process(mono, capture_ms if capture_ms < 500 else 0.0)
        with self._lock:
            if self._recording:
                if status and status.input_overflow:
                    self.overflows += 1
                take = min(frames, self._limit - self._n)
                if take < frames:
                    self.truncated = True
                if take > 0:
                    self._buf[self._n:self._n + take] = mono[:take]
                    self._n += take
            elif self._preroll_len and frames:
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
        hook = self.on_block
        if hook is not None and frames:
            hook(mono)

    def _track_switch(self, raw: np.ndarray, frames: int) -> None:
        """Detect a mic's push-to-talk switch from its raw signal: silence -> sound = pressed."""
        silent = (float(np.max(np.abs(raw))) if frames else 0.0) < SWITCH_SILENCE_FLOOR
        self.digital_silence = silent
        if silent:
            self._silent_run += frames / self.sr
            if self.switch_open and self._silent_run >= SWITCH_RELEASE_S:
                self.switch_open = False
                self._fire_switch(False)
            return
        if not self.switch_open and self._silent_run >= SWITCH_ARMED_S:
            self.switch_open = True          # it was muted, now it carries sound: the switch is down
            self._fire_switch(True)
        self._silent_run = 0.0

    def _fire_switch(self, on: bool) -> None:
        cb = self.on_switch
        if cb is not None:                   # never call back into the recorder from the audio thread
            threading.Thread(target=cb, args=(on,), name="mic-switch", daemon=True).start()

    def open(self) -> None:
        import sounddevice as sd  # noqa: PLC0415 - optional dependency

        try:
            self._stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="float32",
                                          device=_resolve_input_device(self._device_name),
                                          # "high" = a bigger host buffer: a busy moment elsewhere in
                                          # Skyfall can't make Windows drop pieces of speech.
                                          blocksize=int(self.sr * 0.02), latency="high",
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

    def start(self, max_preroll_s: float | None = None) -> None:
        with self._lock:
            # Seed the buffer with the pre-roll, oldest sample first.
            pre = np.concatenate((self._preroll[self._preroll_pos:], self._preroll[:self._preroll_pos]))
            if max_preroll_s is None:
                max_preroll_s = self._default_preroll_s
            if max_preroll_s is not None:
                pre = pre[len(pre) - min(len(pre), int(max_preroll_s * self.sr)):]
            self._buf[:len(pre)] = pre
            self._preroll.fill(0)  # Never replay the previous command's lead-in.
            self.truncated = False
            self._n = len(pre)
            self._limit = min(self._max, len(pre) + self._after_preroll)
            self.overflows = 0
            self._recording = True

    def preroll_audio(self, seconds: float) -> np.ndarray:
        """The newest ``seconds`` of the pre-roll ring (what was heard just now, while not recording)."""
        with self._lock:
            ring = np.concatenate((self._preroll[self._preroll_pos:], self._preroll[:self._preroll_pos]))
        return ring[len(ring) - min(len(ring), int(seconds * self.sr)):].copy()

    def snapshot(self) -> np.ndarray:
        """The audio recorded so far, without stopping (live captions)."""
        with self._lock:
            return self._buf[:self._n].copy() if self._recording else np.zeros(0, dtype=np.float32)

    def stop(self) -> np.ndarray:
        with self._lock:
            self._recording = False
            audio = self._buf[:self._n].copy()
            self._n = 0
        return audio


SELF_HEARING_TAIL_S = 0.4    # hands-free without echo cancellation: stay deaf this long after Skyfall spoke
REPLY_ONSET_S = 0.3          # the first moment of each spoken reply never counts as you talking over it
WAKE_LOOK_S = (1.3, 2.2)     # a quiet turn is checked once for the wake word: cut at a gap between words here
HF_CONFIRM_S = 0.6           # how much just-heard audio the voice detector checks before a hands-free turn
BARGE_PREROLL_S = 1.0        # pre-roll for a turn that talked over Skyfall (echo cancellation on)
SHORT_PREROLL_S = 0.3        # the pre-roll right after Skyfall has spoken (what it always was before)
SPEAKER_TAIL_S = 0.15        # sound still leaving the speakers after the last write
EARLY_PAUSE_MS = 350         # early start: a pause this long, with the words so far reading as complete
EARLY_MIN_WORDS = 2
PARAKEET_MAX_S = 20.0                          # the ONNX export handles ~20-30 s per call


def split_long(audio: np.ndarray, sr: int = 16000, max_s: float = PARAKEET_MAX_S) -> list[np.ndarray]:
    """Cut audio longer than ``max_s`` at the quietest 50 ms near each boundary (never mid-word if avoidable)."""
    limit = int(max_s * sr)
    chunks: list[np.ndarray] = []
    start = 0
    while len(audio) - start > limit:
        window = audio[start + limit - 3 * sr:start + limit]
        hop = sr // 20
        energies = [float(np.mean(window[i:i + hop] ** 2)) for i in range(0, len(window) - hop + 1, hop)]
        cut = start + limit - 3 * sr + int(np.argmin(energies)) * hop + hop // 2
        chunks.append(audio[start:cut])
        start = cut
    chunks.append(audio[start:])
    return chunks


class Transcriber:
    """Local Whisper or Parakeet with GPU warm-up and CPU fallback."""

    def __init__(self, cfg: SkyfallConfig) -> None:
        self.cfg = cfg
        self._model = None
        self.device = "unloaded"
        self.ready = threading.Event()
        self.error: str | None = None
        self.hints: Callable[[], Iterable[str]] | None = None    # app names to bias Whisper toward
        self._gpu_lock = threading.RLock()   # held while decoding, so game mode can't unload mid-use
        self._partial_lock = threading.Lock()   # one live-caption pass at a time
        self._offloaded = False

    def load(self) -> None:
        try:
            _register_nvidia_dll_dirs()
            if self.cfg.STT_ENGINE.startswith("parakeet"):
                try:
                    self._load_parakeet(self.cfg.USE_GPU and self.cfg.STT_ENGINE == "parakeet")
                except Exception as exc:  # noqa: BLE001
                    log.warning("Parakeet unavailable, using Whisper: %s", exc)
                    self._load_whisper()
            else:
                self._load_whisper()
        except Exception as exc:  # Report startup failures to the mic test.
            self.error = str(exc)
            log.exception("speech model failed to load")
        finally:
            self.ready.set()

    def status(self) -> str:
        """Describe the loaded model without waking a GPU released by game mode."""
        if not self.ready.is_set():
            return "Loading…"
        if self.offloaded:
            return "Paused for game mode"
        if self._model is None:
            return "Unavailable"
        device, _, name = self.device.partition(":")
        model = "Parakeet TDT V2" if "parakeet" in name else f"Whisper {name.split('/')[0]}"
        return f"{model} · {'GPU' if device == 'cuda' else 'CPU'}"

    def _load_parakeet(self, gpu: bool) -> None:
        try:
            self._model = Parakeet(gpu, compact=self.cfg.STT_ENGINE == "parakeet-int8")
        except Exception as exc:
            if not gpu:
                raise
            log.warning("Parakeet CUDA unavailable, trying CPU: %s", exc)
        if self._model is None:
            self._model = Parakeet(False)
        self.device = self._model.device
        log.info("speech model ready: %s", self.device)

    def _load_whisper(self) -> None:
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
                self.error = None
                return
            except Exception as exc:  # noqa: BLE001 - CUDA/cuDNN missing, no sm_120 kernels, ...
                log.warning("faster-whisper %s/%s on %s failed: %s", model_name, compute, device, exc)
                self.error = str(exc)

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
                if "parakeet" in self.device:
                    self._model = None  # Release ONNX sessions. Reopen cached weights on demand.
                else:
                    model.model.unload_model(to_cpu=True)
                self._offloaded = True
                log.info("speech model moved off the GPU")
            except Exception as exc:  # noqa: BLE001
                log.warning("could not move the speech model off the GPU: %s", exc)

    def restore_gpu(self) -> None:
        with self._gpu_lock:
            if not self._offloaded:
                return
            try:
                if "parakeet" in self.device:
                    self._load_parakeet(True)
                else:
                    self._model.model.load_model()
                log.info("speech model restored: %s", self.device)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not reload the speech model: %s", exc)
                self.error = str(exc)
                return
            self._offloaded = False

    def _language(self, model_name: str) -> str | None:
        if model_name.endswith(".en"):
            return "en"
        return self.cfg.WHISPER_LANGUAGE or None

    def transcribe(self, audio: np.ndarray, partial: bool = False) -> str:
        """Speech to text. ``partial``: a quick live-caption pass on audio still being recorded.

        Caption passes never block the final pass: they take their own lock (skipping a pass if one
        is already running) and not the model lock, so the final transcription starts the moment the
        key is released, alongside any caption pass still finishing. Both engines are safe to run
        concurrently (verified identical results for Parakeet; CTranslate2 queues internally).
        """
        if partial:
            if not self.ready.is_set() or self._model is None or self._offloaded:
                return ""
            if not self._partial_lock.acquire(blocking=False):
                return ""
            try:
                return self._run(normalise_level(audio), partial=True)
            finally:
                self._partial_lock.release()
        if not self.ready.wait(timeout=60):
            raise RuntimeError("Speech model is still loading")
        if self._model is None and not self._offloaded:
            raise RuntimeError(f"speech model not available: {self.error}")
        with self._gpu_lock:
            self.restore_gpu()      # no-op unless game mode moved it off the GPU
            return self._run(normalise_level(audio), partial=False)

    def _run(self, audio: np.ndarray, partial: bool) -> str:
        model = self._model
        if isinstance(model, Parakeet):
            return self._transcribe_parakeet(model, audio, partial)
        if model is None:
            raise RuntimeError(f"speech model unavailable: {self.error}")
        hints = self.hints
        extra = ()
        if hints is not None and flag(self.cfg, "FUZZY_APP_NAMES"):
            try:
                extra = hints()
            except Exception:  # noqa: BLE001 - hints are a bonus, never a reason to fail a transcription
                extra = ()
        prompt = vocabulary_prompt(self.cfg.SPEECH_VOCAB, extra)
        name = self.device.split(":", 1)[1].split("/", 1)[0]
        segments, _info = model.transcribe(
            audio, beam_size=self.cfg.WHISPER_BEAM_SIZE, best_of=1, language=self._language(name),
            initial_prompt=prompt or None,
            vad_filter=self.cfg.WHISPER_VAD and not partial,
            # Gentle: on short commands a strict VAD trims soft word starts and endings.
            vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 1000, "speech_pad_ms": 400},
            condition_on_previous_text=False, without_timestamps=True, temperature=0.0)
        kept = [s.text.strip() for s in segments
                # Whisper's own "probably not speech" signal, e.g. music under the voice.
                if not (getattr(s, "no_speech_prob", 0.0) > 0.6 and getattr(s, "avg_logprob", 0.0) < -0.8)]
        text = " ".join(kept).strip()
        return "" if is_hallucination(text) else text

    def _transcribe_parakeet(self, model: Parakeet, audio: np.ndarray, partial: bool = False) -> str:
        if self.cfg.WHISPER_VAD and not partial and not has_speech(audio):
            return ""               # only music or noise: don't let it turn into words
        parts = [str(model.model.recognize(chunk, sample_rate=self.cfg.AUDIO_SAMPLE_RATE)).strip()
                 for chunk in split_long(audio, self.cfg.AUDIO_SAMPLE_RATE) if chunk.size]
        text = " ".join(p for p in parts if p).strip()
        return "" if is_hallucination(text) else text


def has_speech(audio: np.ndarray) -> bool:
    """Silero VAD (bundled with faster-whisper) as a yes/no gate. Trimming hurt accuracy, gating doesn't."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: PLC0415

        return bool(get_speech_timestamps(audio, VadOptions(threshold=0.35, min_silence_duration_ms=1000,
                                                            speech_pad_ms=400)))
    except Exception as exc:  # noqa: BLE001 - VAD unavailable: don't block the command
        log.debug("VAD unavailable: %s", exc)
        return True


SpeculativeCapture = Callable[[], object]


class VoiceCommandListener:
    """Glue between the hotkey hook, the recorder, speech model and the agent."""

    def __init__(
        self,
        cfg: SkyfallConfig,
        speculative_capture: SpeculativeCapture,
        on_command: Callable[[str, Future, dict], None],
        on_state: Callable[[str, dict], None],
        on_level: Callable[[float], None],
        on_caption: Callable[[str], None] | None = None,
        sound_at: Callable[[], float] | None = None,
        is_speaking: Callable[[], bool] | None = None,
        on_barge_in: Callable[[], None] | None = None,
        on_speech_start: Callable[[], None] | None = None,
        speaking_since: Callable[[], float] | None = None,
    ) -> None:
        self._is_speaking = is_speaking
        self._speaking_since = speaking_since       # time.monotonic() when Skyfall began its current reply
        self._on_barge_in = on_barge_in
        self._on_speech_start = on_speech_start
        # When Skyfall's own voice last played (time.monotonic()), so the pre-roll can leave it out.
        self._sound_at = sound_at
        self.cfg = cfg
        self._caption_cb = on_caption
        self.captions_enabled = bool(cfg.LIVE_CAPTIONS) and on_caption is not None   # Settings can flip it live
        self._caption_gen = 0
        # Optional lighter live captions (CAPTION_ENGINE = "moonshine", see moonshine_stt.py): loaded in the
        # background the first time they are wanted; until then, or if they can't load, Parakeet captions.
        self._moon: Any = None
        self._moon_state = ""            # "" | "loading" | "failed"
        self.echo: EchoCanceller | None = None
        if cfg.ECHO_CANCEL:
            echo = EchoCanceller(cfg.AUDIO_SAMPLE_RATE)
            if echo.start():
                self.echo = echo
        self.recorder = AudioRecorder(cfg, on_level=on_level, echo=self.echo)
        duck_mode = "mute" if cfg.AUDIO_DUCK_MODE == "auto" else cfg.AUDIO_DUCK_MODE
        self.ducker = AudioDucker(duck_mode, max_hold_s=cfg.AUDIO_MAX_SECONDS + 2)
        self.transcriber = Transcriber(cfg)
        # Turn-taking (see turn_taking.py): speculative transcription at a pause, the optional
        # "is the sentence finished?" model, and the last live caption (the words so far).
        self._spec = Speculator(lambda audio: self.transcriber.transcribe(audio))  # noqa: PLW0108 - read at call time: the engine can be swapped
        self._smart = smart_turn.Loader(threads=1)
        self._pause_gen = 0               # bumped at every pause, resume and new turn: a stale decision is dropped
        self._last_text = ""
        self._capture = speculative_capture
        self._on_command = on_command
        self._on_state = on_state
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="voice")
        self._pressed_at = 0.0
        self._spec_future: Future | None = None
        self._state_lock = threading.Lock()
        self._phase = "idle"
        self._pending: threading.Event | None = None
        self.enabled = True
        # Hands-free (see hands_free.py). _auto: this recording was started by the detector, not a key;
        # _quiet: and outside the follow-up window, so nothing shows until it proves to be for Skyfall.
        self.hands_free = bool(cfg.HANDS_FREE)
        self.detector = SpeechDetector(cfg.AUDIO_SAMPLE_RATE)
        self.addressee = Addressee(cfg.HANDS_FREE_WAKE_WORD, cfg.HANDS_FREE_FOLLOWUP_S)
        self.addressee.echo_check = lambda: bool(flag(cfg, "ECHO_TEXT_DROP"))
        self._auto = False
        self._quiet = False
        self._reject_pending = False
        self._hf_events: queue.SimpleQueue[tuple[str, bool]] = queue.SimpleQueue()
        # Early start (off by default): send the command at a pause while you're still talking. It reads
        # the live captions, so it needs them. _early_text: what was sent this turn (normalised).
        self.early_start = bool(cfg.EARLY_START) and self._on_caption is not None
        self._early_text = ""
        self._hf_thread: threading.Thread | None = None
        self.recorder.on_block = self._on_block

    @property
    def _on_caption(self) -> Callable[[str], None] | None:
        return self._caption_cb if self.captions_enabled else None

    def set_captions(self, on: bool) -> None:
        """Live captions on or off, at once. Early start reads them, so it goes off with them."""
        self.captions_enabled = bool(on) and self._caption_cb is not None
        if not self.captions_enabled:
            self.early_start = False

    def start(self) -> None:
        self.recorder.open()
        threading.Thread(target=self.transcriber.load, name="speech-load", daemon=True).start()
        self._hf_thread = threading.Thread(target=self._hands_free_loop, name="hands-free", daemon=True)
        self._hf_thread.start()

    # ------------------------------------------------------------ hands-free
    def set_hands_free(self, on: bool) -> None:
        """Turn hands-free listening on or off now (no restart)."""
        self.hands_free = bool(on)
        self.detector.reset()
        if not self.listening_hands_free:
            with self._state_lock:
                auto = self._auto and self._phase == "recording"
            if auto:
                self._auto_cancel()

    @property
    def listening_hands_free(self) -> bool:
        """Is the detector listening right now (hands-free on, or a conversation session open)?"""
        return (self.hands_free or self.addressee.session_open) and not self.addressee.muted

    def set_conversation(self, on: bool) -> None:
        """A conversation session, like a call: everything said is a command until it is closed,
        muted, or idle for a couple of minutes. Works with or without the hands-free setting."""
        if on:
            self.addressee.open_session()
        else:
            self.addressee.close_session()
            self.set_hands_free(self.hands_free)          # stop any turn the session had started
        self.detector.reset()

    def set_muted(self, on: bool) -> None:
        """Mute the session's microphone (hands-free hears nothing; the talk key still works)."""
        self.addressee.muted = bool(on)
        self.detector.reset()
        if on:
            with self._state_lock:
                auto = self._auto and self._phase == "recording"
            if auto:
                self._auto_cancel()

    def open_followup(self, seconds: float | None = None) -> None:
        """Skyfall just answered or finished: the next thing said is taken as a command (no wake word)."""
        self.addressee.open_window(seconds)

    def echo_ready(self) -> bool:
        """Echo cancellation is running: the PC's own sound (videos, music, Skyfall) can't be taken as you."""
        return self.echo is not None and bool(getattr(self.echo, "ready", False))

    def _skyfall_speaking(self) -> bool:
        try:
            if self._is_speaking is not None and self._is_speaking():
                return True
            return self._sound_at is not None and time.monotonic() - self._sound_at() < SELF_HEARING_TAIL_S
        except Exception:  # noqa: BLE001
            return False

    def _wants_pauses(self) -> bool:
        """Does any enabled option need to know about pauses inside a turn?"""
        cfg = self.cfg
        return bool(flag(cfg, "SPECULATIVE_DECODE") or flag(cfg, "QUICK_END") or flag(cfg, "END_OF_TURN") == "smart")

    def _on_block(self, mono: np.ndarray) -> None:
        """Audio thread: cheap arithmetic only; anything heavier happens on the hands-free thread."""
        if not self.enabled:
            return
        hf = self.listening_hands_free
        pauses = self._wants_pauses()
        if not hf and not pauses:
            return
        self.detector.adaptive = bool(flag(self.cfg, "ADAPTIVE_NOISE_FLOOR"))
        self.detector.pause_events = pauses
        if not hf:
            # Push-to-talk only: the detector just watches for pauses inside your turn (to start the
            # transcription early). It never starts or ends a turn here: the key does that.
            self.detector.strict = False
            event = self.detector.feed(mono)
            if event in ("pause", "resume"):
                self._hf_events.put((event, False))
            return
        speaking = self._skyfall_speaking()
        echo_ok = self.echo is not None and self.echo.active
        if speaking and not echo_ok:
            # Without echo cancellation Skyfall would hear its own voice: don't listen while it talks.
            self.detector.reset()
            return
        if speaking and self._speaking_since is not None:
            try:
                onset = time.monotonic() - self._speaking_since() < REPLY_ONSET_S
            except Exception:  # noqa: BLE001
                onset = False
            if onset:
                # Echo cancellation needs a moment to lock onto each new reply: its first syllables
                # leaking through must not count as you talking over it.
                self.detector.reset()
                return
        if self._reject_pending:
            self._reject_pending = False
            self.detector.reject()
        self.detector.strict = speaking
        event = self.detector.feed(mono)
        if event is not None:
            self._hf_events.put((event, speaking))

    def _hands_free_loop(self) -> None:
        while self.enabled:
            try:
                event, speaking = self._hf_events.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if event == "start":
                    self._auto_start(speaking)
                elif event == "end":
                    self._auto_end()
                elif event == "pause":
                    self._on_pause()
                elif event == "resume":
                    self._on_resume()
                else:
                    self._auto_cancel()
            except Exception:
                log.exception("hands-free %s failed", event)

    def _auto_start(self, speaking: bool) -> None:
        with self._state_lock:
            if self._phase != "idle" or not self.recorder.available:
                return
        # Confirm it is a voice (not music, a door, a fan) with the speech model's voice detector.
        if not has_speech(self.recorder.preroll_audio(HF_CONFIRM_S)):
            self._reject_pending = True         # the audio thread teaches the detector that sound
            return
        if speaking and self._on_barge_in is not None:
            self._on_barge_in()                 # you talked over Skyfall: it stops talking at once
        # Talking over Skyfall: its voice is cancelled from the mic, and you started ~0.6 s ago,
        # so keep a longer stretch from before (the usual short one would cut your first words).
        self._begin(auto=True, quiet=not self.addressee.listening_freely(self.echo_ready()),
                    preroll_s=BARGE_PREROLL_S if speaking else None)

    def _auto_end(self) -> None:
        with self._state_lock:
            if not (self._phase == "recording" and self._auto):
                return
        self.on_release(postroll=False)

    # ------------------------------------------------------------ pauses inside a turn
    def _on_pause(self) -> None:
        """You paused (a moment of quiet inside the turn): start on the text now, and see whether the
        turn is already over. Never for a turn that isn't known to be for Skyfall."""
        with self._state_lock:
            if self._phase != "recording" or self._quiet:
                return
            auto = self._auto
            self._pause_gen += 1
            gen = self._pause_gen
        audio = self.recorder.snapshot()
        if flag(self.cfg, "SPECULATIVE_DECODE"):
            self._spec.start(audio)
        smart = flag(self.cfg, "END_OF_TURN") == "smart"
        if auto and (smart or flag(self.cfg, "QUICK_END")):
            threading.Thread(target=self._end_check, args=(gen, audio, smart), name="end-check",
                             daemon=True).start()

    def _on_resume(self) -> None:
        """You carried on: anything started at the pause is stale."""
        with self._state_lock:
            self._pause_gen += 1
        self._spec.cancel()
        self.detector.hold = False

    def _end_check(self, gen: int, audio: np.ndarray, smart: bool) -> None:
        """At a pause in a hands-free turn: is it already over? (turn_taking.end_decision)"""
        try:
            text: str | None = None
            if flag(self.cfg, "SPECULATIVE_DECODE"):
                text = self._spec.peek(timeout_s=1.2)          # waits for the decode that just started
            if text is None:
                text = self._last_text
            p = None
            if smart:
                model = self._smart.get()
                if model is not None:
                    p = model.probability(audio)
            decision = end_decision(text, p, terminal_gate=bool(flag(self.cfg, "QUICK_END")), smart=smart)
        except Exception:
            log.debug("end check failed", exc_info=True)
            return
        if gen != self._pause_gen:
            return                                              # you carried on meanwhile
        if decision == "end":
            self._commit_early(gen)
        elif decision == "hold":
            self.detector.hold = True                           # the sentence sounds unfinished: wait longer

    def _commit_early(self, gen: int) -> None:
        with self._state_lock:
            if gen != self._pause_gen or self._phase != "recording" or not self._auto:
                return
        self.detector.reset()                   # the detector must start the next turn afresh
        log.info("turn ended at a pause (complete command)")
        self.on_release(postroll=False)

    def _auto_cancel(self) -> None:
        """A turn that turned out too short to be speech (a cough, a knock): forget it quietly."""
        with self._state_lock:
            if not (self._phase == "recording" and self._auto):
                return
            self.recorder.stop()
            self._spec_future = None
            self._spec.cancel()
            self._phase = "idle"
            self._auto = False
            quiet, self._quiet = self._quiet, False
            if not quiet:
                self._on_state("idle", {})

    def stop(self) -> None:
        self.enabled = False
        self.cancel()
        if self._moon is not None:
            self._moon.close()
        self.recorder.close()
        if self.echo is not None:
            self.echo.stop()
        self.ducker.close()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def test_microphone(self, seconds: float = 4.0) -> dict:
        """Record through the exact voice-command path and report what Skyfall heard (Settings)."""
        with self._state_lock:
            if self._phase != "idle":
                raise RuntimeError("busy - finish the voice command first")
            if not self.recorder.available:
                raise RuntimeError(f"microphone unavailable: {self.recorder.error}")
            self._phase = "testing"
        try:
            if self._should_duck():
                self.ducker.duck()
            try:
                self.recorder.start()
                time.sleep(seconds)
                audio = self.recorder.stop()
            finally:
                self.ducker.restore()
            text = self.transcriber.transcribe(audio) if audio.size else ""
            level = float(np.percentile(np.abs(audio), 99.5)) if audio.size else 0.0
            return {"text": text, "audio": audio, "level": level, "dropped": self.recorder.overflows,
                    "echo": bool(self.echo is not None and self.echo.active), "device": self.transcriber.device}
        finally:
            with self._state_lock:
                self._phase = "idle"

    def _should_duck(self) -> bool:
        if self.cfg.AUDIO_DUCK_MODE != "auto":
            return True
        # Automatic: echo cancellation handles speaker sound; mute only as a fallback.
        return self.echo is None or not self.echo.active

    # ------------------------------------------------------------ hotkey side
    def cancel(self) -> None:
        """Invalidate the recording or decode before it can dispatch a command."""
        with self._state_lock:
            if self._phase in ("idle", "testing"):
                return
            if self._pending is not None:
                self._pending.set()
                self._pending = None
            if self._phase in ("recording", "postroll"):
                self.recorder.stop()
                self.ducker.restore()
            self._spec_future = None
            self._phase = "idle"
            self._on_state("stopped", {"message": "Stopped."})

    def on_press(self) -> None:
        """The talk key (or mic switch) went down."""
        self.addressee.open_window()            # you used the key: you're talking to Skyfall
        with self._state_lock:
            if self._phase == "recording" and self._auto:
                # Hands-free had already started this turn: the key takes over and decides when it ends.
                self._auto = False
                if self._quiet:
                    self._quiet = False
                    self._show_listening()
                return
        self._begin(auto=False, quiet=False)

    def _begin(self, auto: bool, quiet: bool, preroll_s: float | None = None) -> None:
        with self._state_lock:
            if not self.enabled or self._phase != "idle":
                return
            if not self.recorder.available:
                if not auto:
                    self._on_state("error", {"message": f"Microphone unavailable: {self.recorder.error}"})
                return
            self._pressed_at = time.perf_counter()
            self._auto, self._quiet = auto, quiet
            self._early_text = ""
            self._pause_gen += 1
            self._last_text = ""
            self._spec.new_turn()
            self.detector.hold = False
            if self.transcriber.offloaded:
                self._pool.submit(self.transcriber.restore_gpu)
            if not auto and self._should_duck():
                self.ducker.duck()              # hands-free never turns your music down just because you spoke
            self.recorder.start(preroll_s if preroll_s is not None else self._preroll_limit())
            self._phase = "recording"
            if quiet:
                # Probably not for Skyfall: record silently. Nothing shows on screen (not even captions)
                # unless the wake word turns up in what is being said.
                self._spec_future = Future()
                self._spec_future.set_result(None)
                if self._on_caption is not None:
                    # With live captions on, look once for the wake word so a call to Skyfall shows at
                    # once, and drop ordinary talk early. Without captions, the single transcription at
                    # the end of the turn decides: one pass over a long stretch is cheaper than short ones.
                    self._caption_gen += 1
                    threading.Thread(target=self._wake_watch, args=(self._caption_gen,), name="wake-watch",
                                     daemon=True).start()
                return
            self._show_listening()

    def _show_listening(self, captions: bool = True) -> None:
        """Called with _state_lock held: the visible part of starting to listen."""
        # Start early: look at the screen while you are still talking (a stale look is discarded later),
        # and make sure the connection to Claude is warm.
        self._spec_future = self._pool.submit(self._capture)
        if self._on_speech_start is not None:
            threading.Thread(target=self._on_speech_start, name="speech-start", daemon=True).start()
        self._on_state("listening", {})
        if captions:
            self._start_captions()

    def _start_captions(self) -> None:
        if self._on_caption is not None:
            self._caption_gen += 1
            threading.Thread(target=self._caption_loop, args=(self._caption_gen,), name="live-captions",
                             daemon=True).start()

    def _wake_watch(self, gen: int) -> None:
        """A turn that isn't (yet) known to be for Skyfall: a couple of short looks at its start for the
        wake word. If it isn't there, this is ordinary talk: drop the turn at once instead of
        transcribing all of it (live captions would re-read it several times a second)."""
        sr = self.cfg.AUDIO_SAMPLE_RATE
        lo, need = int(WAKE_LOOK_S[0] * sr), int(WAKE_LOOK_S[1] * sr)

        def current() -> bool:
            return self._phase == "recording" and self._quiet and gen == self._caption_gen

        text = ""
        for _attempt in range(3):               # a look can come back empty if another pass is running
            while True:
                if not current():
                    return                      # the turn ended (the final pass decides) or was claimed
                audio = self.recorder.snapshot()
                if audio.size >= need:
                    break
                time.sleep(0.05)
            cut = quietest_point(audio, lo, need, sr)      # never in the middle of "Skyfall"
            try:
                text = self.transcriber.transcribe(audio[:cut], partial=True)   # always Parakeet: it finds
                #                                                  "Skyfall" in 23 of 24 looks, Moonshine in 12-17
            except Exception as exc:  # noqa: BLE001 - never break listening over a look
                log.debug("wake-word look failed: %s", exc)
                return
            if text:
                break
            time.sleep(0.2)
        if not text:
            return                              # couldn't look: the final pass at the end decides
        woke, _rest = self.addressee.strip_wake(text)
        if woke:
            with self._state_lock:
                if current():
                    self._quiet = False
                    self._show_listening()      # now it shows, with live captions
            return
        if self.addressee.maybe_wake(text):
            return                              # sounds like it might be: keep listening quietly, the end decides
        if current():
            self._auto_cancel()                 # no wake word at the start: not for Skyfall

    def _preroll_limit(self) -> float | None:
        """The full pre-roll catches words started before the press. Right after Skyfall has spoken,
        keep only the short one it always had, so its own voice isn't heard as the start of yours."""
        if self._sound_at is None:
            return None
        try:
            quiet_for = time.monotonic() - self._sound_at() - SPEAKER_TAIL_S
        except Exception:  # noqa: BLE001
            return None
        full = self.cfg.AUDIO_PREROLL_MS / 1000
        return None if quiet_for >= full else max(SHORT_PREROLL_S, quiet_for)

    # ---- optional caption engine (Moonshine): everything about it is in these two helpers + the small
    # hooks in _caption_loop; with the default setting none of it runs. Live captions only: the wake-word
    # look stays on Parakeet (measured: Moonshine finds "Skyfall" far less often).
    def _caption_engine(self) -> Any:
        """The Moonshine caption engine when CAPTION_ENGINE says so and it is loaded, else None (Parakeet)."""
        if flag(self.cfg, "CAPTION_ENGINE") != "moonshine":
            return None
        if self._moon is None and not self._moon_state:
            self._moon_state = "loading"
            threading.Thread(target=self._load_moonshine, name="moonshine-load", daemon=True).start()
        return self._moon

    def _load_moonshine(self) -> None:
        try:
            import moonshine_stt  # noqa: PLC0415 - optional

            self._moon = moonshine_stt.load_engine(progress=log.info)
        except Exception as exc:  # noqa: BLE001 - never let a caption nicety break listening
            log.warning("Moonshine captions unavailable: %s", exc)
            self._moon = None
        self._moon_state = "" if self._moon is not None else "failed"

    def _caption_loop(self, gen: int) -> None:
        """Live captions, like dictation in a chat app: what has settled is locked in, only the newest
        few seconds are re-read, and passes are spaced by how long the last one took."""
        sr = self.cfg.AUDIO_SAMPLE_RATE
        committed, chunk_start, shown = "", 0, ""
        pause = CAPTION_EVERY_S
        engine = self._caption_engine()          # None: the Parakeet captions below
        if engine is not None:
            try:
                engine.begin()
            except Exception as exc:  # noqa: BLE001
                log.debug("Moonshine captions failed to start, using Parakeet: %s", exc)
                engine = None
        while self._phase == "recording" and gen == self._caption_gen:
            time.sleep(pause)
            audio = self.recorder.snapshot()
            if audio.size - chunk_start < sr * 0.6 or not (self._phase == "recording" and gen == self._caption_gen):
                continue
            t0 = time.perf_counter()
            try:
                if engine is not None:
                    live = engine.update(audio)      # it keeps its own state: only the new audio is read
                else:
                    if audio.size - chunk_start > CAPTION_COMMIT_S * sr:
                        # Lock in the older part at its quietest moment (between words), once.
                        cut = quietest_point(audio, chunk_start + int(CAPTION_CUT_MIN_S * sr), audio.size - sr, sr)
                        piece = self.transcriber.transcribe(audio[chunk_start:cut], partial=True)
                        committed = f"{committed} {piece}".strip()
                        chunk_start = cut
                    live = self.transcriber.transcribe(audio[chunk_start:], partial=True)
            except Exception as exc:  # noqa: BLE001 - captions are a nicety: never break listening
                log.debug("live caption failed: %s", exc)
                if engine is not None:
                    engine.end()
                return
            # Keep the CPU free most of the time: wait at least as long as the pass took.
            pause = max(CAPTION_EVERY_S, CAPTION_DUTY * (time.perf_counter() - t0))
            text = f"{committed} {live}".strip()
            self._last_text = text
            woke = False
            if self._auto:
                # Hands-free: wait longer before ending the turn if the words so far stop mid-phrase.
                self.detector.mid_phrase = ends_mid_phrase(text)
                woke, rest = self.addressee.strip_wake(text)
                if self._quiet:
                    # Ordinary talk (a call, game chat, someone in the room) never shows on screen:
                    # only once the wake word is heard does this turn become visible.
                    if not woke:
                        continue
                    with self._state_lock:
                        if not (self._phase == "recording" and self._quiet and gen == self._caption_gen):
                            continue
                        self._quiet = False
                        self._show_listening(captions=False)    # this loop carries on as the caption loop
                if woke:
                    text = rest
            if text and text != shown and self._phase == "recording" and gen == self._caption_gen:
                shown = text
                show = self._on_caption
                if show is not None:
                    show(text)
            if self.early_start and not self._early_text and not self._quiet and text:
                self._maybe_start_early(text, audio, woke, gen)
        if engine is not None:
            engine.end()

    def key_turn_active(self) -> bool:
        """True while you're holding the talk key or button (not a hands-free turn)."""
        return self._phase == "recording" and not self._auto

    def _maybe_start_early(self, text: str, audio: np.ndarray, woke: bool, gen: int) -> None:
        """Early start: you paused, and what you've said so far reads like a whole command ("open
        Spotify", not "open Spotify and"): send it now instead of waiting for the end of your turn.
        Anything you add after this goes in as a follow-up that adjusts it (see _finish)."""
        if flag(self.cfg, "CAPTION_ENGINE") == "moonshine":
            return                  # the words sent to Claude must never come from the weaker caption engine
        words = text.split()
        if (len(words) < EARLY_MIN_WORDS or ends_mid_phrase(text) or is_hallucination(text)
                or still_speaking(audio, self.cfg.AUDIO_SAMPLE_RATE, tail_ms=EARLY_PAUSE_MS)):
            return
        reason = ""
        if self._auto:
            # Only for a turn that is plainly for Skyfall, never Skyfall hearing itself.
            if self.addressee.echo_check() and self.addressee.is_echo(text):     # type: ignore[operator]
                return
            if woke:
                reason = "wake"
            elif self.addressee.session_open:
                reason = "session"
            elif self.echo_ready() and self.addressee.window_open:
                reason = "window"
            else:
                return
        with self._state_lock:
            if self._phase != "recording" or gen != self._caption_gen or self._early_text or self._quiet:
                return
            self._early_text = _normalise(text)
            spec = self._spec_future
            if spec is None:
                spec = Future()
                spec.set_result(None)
            auto = self._auto
        meta: dict[str, Any] = {"early": True, "hands_free": auto, "stt_device": self.transcriber.device,
                                "speech_ms": (time.perf_counter() - self._pressed_at) * 1000}
        if not auto:
            # Talk key (or mouse button) still held: Claude can start thinking now, but the task's first
            # click or key waits until you let go, and your hand on the mouse isn't a takeover meanwhile.
            meta["hold_while"] = self.key_turn_active
        if auto:
            meta["addressed"] = reason
            self.addressee.heard()
        log.info("early start at a pause (%d words)", len(words))
        self._on_command(text, spec, meta)

    def on_release(self, postroll: bool = True) -> None:
        with self._state_lock:
            if self._phase != "recording":
                return
            held_ms = (time.perf_counter() - self._pressed_at) * 1000
            spec, self._spec_future = self._spec_future, None
            if held_ms < self.cfg.AUDIO_MIN_MS or spec is None:
                self.recorder.stop()
                self.ducker.restore()
                self._phase = "idle"
                if not self._quiet:
                    self._on_state("idle", {} if self._auto else {"message": "Hold the key while you speak"})
                self._auto = self._quiet = False
                return
            self._phase = "postroll"
            self._pending = threading.Event()
            if not self._quiet and not self._early_text:      # an early-started task owns the overlay now
                self._on_state("transcribing", {})
            self._pool.submit(self._finish, spec, held_ms, self._pending, postroll)

    def _final_text(self, audio: np.ndarray) -> tuple[str, bool]:
        """The text of the whole turn: the speculative decode started at a pause if it still applies
        (speech didn't resume), else a fresh one. -> (text, used the speculative one)."""
        if not audio.size:
            return "", False
        text = self._spec.text_for(audio)
        if text is not None:
            return text, True
        return self.transcriber.transcribe(audio), False

    def _finish(self, spec: Future, held_ms: float, cancelled: threading.Event, postroll: bool) -> None:
        if (postroll and still_speaking(self.recorder.snapshot(), self.cfg.AUDIO_SAMPLE_RATE)
                and cancelled.wait(self.cfg.AUDIO_POSTROLL_MS / 1000)):
            return
        with self._state_lock:
            if cancelled.is_set():
                return
            audio = self.recorder.stop()
            self.ducker.restore()
            dropped = self.recorder.overflows
            if dropped:
                log.warning("microphone: Windows dropped %d audio block(s) during this command", dropped)
            auto, quiet = self._auto, self._quiet
            early, self._early_text = self._early_text, ""
            self._auto = self._quiet = False
            if self.recorder.truncated or held_ms > self.cfg.AUDIO_MAX_SECONDS * 1000:
                self._phase = "idle"
                self._pending = None
                if not quiet:
                    limit = self.cfg.AUDIO_MAX_SECONDS
                    self._on_state("error", {"message": f"Command too long. Try under {limit} seconds."})
                return
            self._phase = "transcribing"
        try:
            with Stopwatch() as sw:
                text, speculated = self._final_text(audio)
        except Exception as exc:
            log.exception("transcription failed")
            with self._state_lock:
                if not cancelled.is_set():
                    self._phase = "idle"
                    self._pending = None
                    self._on_state("error", {"message": f"Transcription failed: {exc}"})
            return
        with self._state_lock:
            if cancelled.is_set():
                return
            self._phase = "idle"
            self._pending = None
            if early and (not text or _normalise(text) == early):
                return                          # nothing more than what already went at the pause
            if not text or not any(ch.isalnum() for ch in text):
                if not auto:
                    self._on_state("idle", {"message": "Didn't catch that"})
                elif not quiet:
                    self._on_state("idle", {})
                return
            if auto:
                command = self.addressee.accept(text, window_ok=self.echo_ready())
                if command is None:             # not for Skyfall: dropped here, never sent anywhere
                    if not quiet:
                        self._on_state("idle", {})
                    return
                if not command:                 # just the wake word: listen for the command next
                    self._on_state("idle", {"message": "Listening - go ahead"})
                    return
                text = command
            meta = {"stt_ms": sw.ms, "speech_ms": held_ms, "stt_device": self.transcriber.device,
                    "mic_peak": round(float(np.max(np.abs(audio))), 3), "mic_dropped": dropped,
                    "hands_free": auto}
            if speculated:
                meta["speculative"] = True      # the text was ready before the turn ended
            if auto:
                meta["addressed"] = self.addressee.reason       # wake | session | window
            if early:
                if _normalise(text) == early:
                    return                      # the wake word stripped, it's what was already sent
                meta["early_followup"] = True   # you kept talking: the whole sentence adjusts the task
            self._on_command(text, spec, meta)
