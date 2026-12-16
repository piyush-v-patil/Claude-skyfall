"""Acoustic echo cancellation: remove what the PC is playing from the microphone.

Windows loopback capture (``soundcard``) records the speaker mix as a reference
signal; the WebRTC echo canceller (AEC3, via ``livekit``) learns the path from
speakers to microphone and subtracts it, so you can talk over videos and music
without muting them. Everything runs locally; the reference is held in memory
for at most a fraction of a second.

The canceller runs for as long as the microphone stream is open, so it has
already adapted to the room when the talk key goes down.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import warnings

import numpy as np

log = logging.getLogger("skyfall.echo")

MAX_REF_MS = 200        # drop older reference audio beyond this (keeps the reference ahead of the echo)
KEEP_REF_MS = 30        # ...down to this much
RENDER_DELAY_MS = 30    # typical time from the Windows mix to the speaker; a hint, AEC3 estimates the rest


def _to_i16(x: np.ndarray) -> np.ndarray:
    return np.clip(x * 32767.0, -32768, 32767).astype(np.int16)


class EchoCanceller:
    """Thread-safe: ``push_reference`` from the loopback thread, ``process`` from the mic callback."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sr = sample_rate
        self.frame = sample_rate // 100                       # AEC3 works on 10 ms frames
        self._cap = int(MAX_REF_MS * sample_rate / 1000)
        self._keep = int(KEEP_REF_MS * sample_rate / 1000)
        self._ref = np.zeros(self._cap * 2, dtype=np.float32)
        self._ref_n = 0
        self._debt = 0          # reference samples owed: zeros we fed while the reference ran dry
        self._lock = threading.Lock()
        self._apm = None
        self._rtc = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_ref = 0.0
        self._failed = False
        self.error: str | None = None

    # ------------------------------------------------------------------ setup
    def start(self, loopback: bool = True) -> bool:
        """Create the canceller and (on Windows) start capturing the speaker mix."""
        try:
            from livekit import rtc  # noqa: PLC0415 - optional, heavy native library

            self._rtc = rtc
            self._apm = rtc.AudioProcessingModule(echo_cancellation=True, high_pass_filter=True)
        except Exception as exc:  # noqa: BLE001 - missing package or native library
            self.error = f"echo canceller unavailable: {exc}"
            log.warning(self.error)
            return False
        if loopback:
            if sys.platform != "win32":
                self.error = "speaker capture is only available on Windows"
                log.info(self.error)
                return False
            self._thread = threading.Thread(target=self._loopback_loop, name="echo-loopback", daemon=True)
            self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    @property
    def ready(self) -> bool:
        """Running and capturing the speaker mix, so the PC's own sound can be removed whenever it plays
        (``active`` is only True while something is actually playing)."""
        thread = self._thread
        return self._apm is not None and not self._failed and thread is not None and thread.is_alive()

    @property
    def active(self) -> bool:
        """True while the canceller is running and the speaker mix is being received."""
        return self._apm is not None and not self._failed and (time.monotonic() - self._last_ref) < 2.0

    # -------------------------------------------------------------- reference
    def push_reference(self, samples: np.ndarray) -> None:
        """Append speaker audio (mono float32 at ``sample_rate``)."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return
        with self._lock:
            if self._debt:
                # These samples belong to frames already processed with silence in their place:
                # skip them so the reference stays in step with the microphone.
                skip = min(self._debt, samples.size)
                samples = samples[skip:]
                self._debt -= skip
            if samples.size == 0:
                self._last_ref = time.monotonic()
                return
            if samples.size >= self._cap:
                samples = samples[-self._keep:]
                self._ref_n = 0
            end = self._ref_n + samples.size
            self._ref[self._ref_n:end] = samples
            self._ref_n = end
            if self._ref_n > self._cap:
                # The reference has fallen behind (a late loopback burst): keep only the newest part.
                self._ref[:self._keep] = self._ref[self._ref_n - self._keep:self._ref_n]
                self._ref_n = self._keep
        self._last_ref = time.monotonic()

    def _pop_reference(self, n: int) -> np.ndarray:
        with self._lock:
            take = min(n, self._ref_n)
            self._debt = min(self._debt + (n - take), self._cap)
            out = np.zeros(n, dtype=np.float32)
            out[:take] = self._ref[:take]
            self._ref[:self._ref_n - take] = self._ref[take:self._ref_n]
            self._ref_n -= take
        return out

    # ----------------------------------------------------------------- mic side
    def process(self, mic: np.ndarray, capture_delay_ms: float = 0.0) -> np.ndarray:
        """Return the microphone block with the speaker echo removed (same length).

        Whole 10 ms frames are processed; a trailing partial frame passes through.
        """
        apm, rtc = self._apm, self._rtc
        if apm is None or self._failed or (self._thread is None and self._last_ref == 0.0):
            return mic
        mic = np.asarray(mic, dtype=np.float32).reshape(-1)
        out = mic.copy()
        f = self.frame
        try:
            for start in range(0, mic.size - f + 1, f):
                ref = self._pop_reference(f)
                apm.process_reverse_stream(rtc.AudioFrame(bytearray(_to_i16(ref).tobytes()), self.sr, 1, f))
                apm.set_stream_delay_ms(int(max(0.0, capture_delay_ms) + RENDER_DELAY_MS))
                frame = rtc.AudioFrame(bytearray(_to_i16(mic[start:start + f]).tobytes()), self.sr, 1, f)
                apm.process_stream(frame)
                out[start:start + f] = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception as exc:  # noqa: BLE001 - never break the microphone over this
            self._failed = True
            self.error = f"echo canceller stopped: {exc}"
            log.warning(self.error)
            return mic
        return out

    # ------------------------------------------------------- loopback thread
    def _loopback_loop(self) -> None:
        warnings.filterwarnings("ignore", message="data discontinuity")
        try:
            import soundcard as sc  # noqa: PLC0415 - imported here so COM is set up on this thread
        except Exception as exc:  # noqa: BLE001
            self.error = f"speaker capture unavailable: {exc}"
            log.warning(self.error)
            return
        failures = 0
        while not self._stop.is_set():
            try:
                speaker = sc.default_speaker()
                source = sc.get_microphone(id=str(speaker.id), include_loopback=True)
                channels = 2 if source.channels >= 2 else 1
                log.info("echo cancellation listening to %s", speaker.name)
                with source.recorder(samplerate=self.sr, channels=channels, blocksize=self.sr // 20) as rec:
                    failures = 0
                    checked = time.monotonic()
                    while not self._stop.is_set():
                        data = rec.record(numframes=None)
                        if data.size:
                            self.push_reference(data.mean(axis=1) if data.ndim > 1 else data)
                        if time.monotonic() - checked > 2.0:
                            checked = time.monotonic()
                            if sc.default_speaker().id != speaker.id:
                                log.info("default speaker changed - following it")
                                break
            except Exception as exc:  # noqa: BLE001 - device unplugged, exclusive mode, driver hiccup
                failures += 1
                self.error = f"speaker capture failed: {exc}"
                log.warning("%s (attempt %d)", self.error, failures)
                self._stop.wait(min(30.0, 2.0 * failures))
