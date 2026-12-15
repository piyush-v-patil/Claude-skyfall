"""Speaking: read Skyfall's results aloud with a local Kokoro voice (Apache-2.0, ONNX, CPU).

The model (92 MB) and voices (28 MB) are downloaded once into ``models/kokoro`` next to
the app and checked against pinned SHA-256 hashes. Speech is synthesised one sentence
at a time on one thread and played on another, so the first words start quickly, and
``stop()`` silences it at once (the talk key, Esc Esc and a new task all call it).
"""

from __future__ import annotations

import hashlib
import logging
import queue
import re
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np

log = logging.getLogger("skyfall.speech")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "kokoro"
_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
MODEL_FILES = {
    "kokoro-v1.0.int8.onnx": (92361271, "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb"),
    "voices-v1.0.bin": (28214398, "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
}
# English voices offered in Settings (id, label). Kokoro has more; these are the clearest.
VOICES = [
    ("af_heart", "Heart - US, warm"),
    ("af_bella", "Bella - US"),
    ("af_nicole", "Nicole - US, soft"),
    ("am_michael", "Michael - US"),
    ("am_fenrir", "Fenrir - US, deep"),
    ("bf_emma", "Emma - British"),
    ("bm_george", "George - British"),
]
SAMPLE_RATE = 24000
MAX_SPOKEN_CHARS = 420         # longer results: read the start, the rest stays on screen


# ----------------------------------------------------------------- download
def models_ready() -> bool:
    return all((MODEL_DIR / name).is_file() and (MODEL_DIR / name).stat().st_size == size
               for name, (size, _sha) in MODEL_FILES.items())


def ensure_models(progress: Callable[[str], None] | None = None) -> Path:
    """Download any missing model file, verify it, and return the model folder."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, (size, sha) in MODEL_FILES.items():
        dest = MODEL_DIR / name
        if dest.is_file() and dest.stat().st_size == size:
            continue
        if progress:
            progress(f"downloading voice file {name} ({size / 1e6:.0f} MB)")
        part = dest.with_suffix(dest.suffix + ".part")
        digest = hashlib.sha256()
        req = urllib.request.Request(_RELEASE + name, headers={"User-Agent": "Claude-Skyfall"})  # noqa: S310
        with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as fh:  # noqa: S310
            while chunk := resp.read(1 << 20):
                digest.update(chunk)
                fh.write(chunk)
        if part.stat().st_size != size or digest.hexdigest() != sha:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{name} failed its integrity check - try again later")
        part.replace(dest)
    return MODEL_DIR


# ------------------------------------------------------------------ text
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL = re.compile(r"https?://\S+")
_CODE = re.compile(r"`{1,3}([^`]*)`{1,3}")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def speakable(text: str, limit: int = MAX_SPOKEN_CHARS) -> str:
    """Turn an on-screen result into something worth hearing: no markdown, links or paths read out."""
    text = _MD_LINK.sub(r"\1", text)
    text = _URL.sub("a link", text)
    text = _CODE.sub(r"\1", text)
    text = re.sub(r"[*_#>|~]+", " ", text)
    text = re.sub(r"^\s*(?:[-\u2022]|\d+[.)])\s+", "", text, flags=re.MULTILINE)
    # Each line (a heading, a list item) becomes its own sentence instead of running on.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    text = " ".join(ln if ln[-1] in ".!?:;," else ln + "." for ln in lines)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    cut = cut[:end + 1] if end > limit // 3 else cut.rsplit(" ", 1)[0] + "."
    return cut + " The rest is on screen."


def sentences(text: str) -> list[str]:
    """Split for streaming; very short pieces are merged so the voice doesn't sound clipped."""
    out: list[str] = []
    for raw in _SENTENCE.split(text):
        part = raw.strip()
        if not part:
            continue
        # The first sentence stays on its own so speech starts as soon as it is ready.
        if len(out) > 1 and (len(out[-1]) < 24 or len(part) < 12):
            out[-1] = f"{out[-1]} {part}"
        else:
            out.append(part)
    return out


# ----------------------------------------------------------------- chimes
# (frequency Hz, start s) per note. Done rises (E5 -> B5), "needs you" falls (B5 -> G5), a problem is low.
CHIMES = {
    "done": ((659.25, 0.0), (987.77, 0.085)),
    "attention": ((987.77, 0.0), (783.99, 0.11)),
    "error": ((392.0, 0.0), (311.13, 0.13)),
}
_chime_cache: dict[str, np.ndarray] = {}


def chime(kind: str) -> np.ndarray:
    """A short, soft bell: a sine with gentle overtones, a quick attack and a natural decay."""
    if kind not in _chime_cache:
        sr, dur = SAMPLE_RATE, 0.55
        t = np.arange(int(sr * dur), dtype=np.float32) / sr
        out = np.zeros_like(t)
        for freq, start in CHIMES.get(kind, CHIMES["done"]):
            tt = np.clip(t - start, 0.0, None)
            on = (t >= start).astype(np.float32)
            env = on * np.minimum(1.0, tt / 0.006) * np.exp(-tt / 0.14)
            tone = (np.sin(2 * np.pi * freq * tt) + 0.32 * np.sin(2 * np.pi * 2 * freq * tt)
                    + 0.08 * np.sin(2 * np.pi * 3.01 * freq * tt))
            out += env * tone
        out *= 0.3 / max(1e-6, float(np.max(np.abs(out))))          # gentle, never startling
        fade = int(sr * 0.04)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        _chime_cache[kind] = out.astype(np.float32)
    return _chime_cache[kind]


# --------------------------------------------------------------- speaker
class Speaker:
    """``say(text)`` returns at once; speech plays in the background until done or ``stop()``."""

    def __init__(self, enabled: bool = True, voice: str = "af_heart", speed: float = 1.05,
                 sounds: bool = True) -> None:
        self.enabled = enabled
        self.sounds = sounds          # a chime when a task finishes or needs you
        self.voice = voice
        self.speed = speed
        self.error: str | None = None
        self._kokoro = None
        self._load_lock = threading.Lock()
        self._gen = 0                                   # bumped by stop(): stale work is dropped
        self._texts: queue.Queue[tuple[int, str, str, float]] = queue.Queue()
        self._audio: queue.Queue[tuple[int, np.ndarray | None]] = queue.Queue(maxsize=4)
        self._stopped = threading.Event()
        self._closing = False
        threading.Thread(target=self._synth_loop, name="tts-synth", daemon=True).start()
        threading.Thread(target=self._play_loop, name="tts-play", daemon=True).start()

    # ------------------------------------------------------------- control
    def preload(self) -> None:
        """Download (first run) and load the voice in the background, so the first result isn't delayed."""
        if self.enabled:
            threading.Thread(target=self._ensure_loaded, name="tts-load", daemon=True).start()

    def say(self, text: str, *, force: bool = False, voice: str | None = None, speed: float | None = None,
            sound: str | None = None) -> None:
        """Speak ``text`` (if speaking is on), after a ``sound`` chime (if sounds are on)."""
        play_sound = sound is not None and self.sounds
        speak = self.enabled or force
        text = speakable(text) if speak else ""
        if not text and not play_sound:
            return
        self.stop()
        gen = self._gen
        if play_sound:
            self._audio.put((gen, chime(sound)))
        for piece in sentences(text):
            self._texts.put((gen, piece, voice or self.voice, speed or self.speed))

    def stop(self) -> None:
        self._gen += 1
        self._stopped.set()

    def close(self) -> None:
        self._closing = True
        self.stop()
        self._texts.put((-1, "", "", 1.0))

    @property
    def speaking(self) -> bool:
        return not self._stopped.is_set()

    # --------------------------------------------------------------- loops
    def _ensure_loaded(self) -> object | None:
        with self._load_lock:
            if self._kokoro is None:
                try:
                    from kokoro_onnx import Kokoro  # noqa: PLC0415 - heavy import

                    folder = ensure_models(log.info)
                    self._kokoro = Kokoro(str(folder / "kokoro-v1.0.int8.onnx"), str(folder / "voices-v1.0.bin"))
                    self.error = None
                    log.info("voice ready (Kokoro)")
                except Exception as exc:  # noqa: BLE001 - offline, missing package, bad download
                    self.error = str(exc)
                    log.warning("speaking unavailable: %s", exc)
            return self._kokoro

    def _synth_loop(self) -> None:
        while True:
            gen, text, voice, speed = self._texts.get()
            if self._closing:
                return
            if gen != self._gen:
                continue
            kokoro = self._ensure_loaded()
            if kokoro is None or gen != self._gen:
                continue
            try:
                lang = "en-gb" if voice.startswith("b") else "en-us"
                samples, _sr = kokoro.create(text, voice=voice, speed=speed, lang=lang)
            except Exception as exc:  # noqa: BLE001 - odd text, unknown voice
                log.warning("could not speak %r: %s", text[:40], exc)
                continue
            if gen == self._gen:
                self._audio.put((gen, np.asarray(samples, dtype=np.float32)))

    def _play_loop(self) -> None:
        import sounddevice as sd  # noqa: PLC0415

        while not self._closing:
            gen, samples = self._audio.get()
            if samples is None or gen != self._gen:
                continue
            self._stopped.clear()
            try:
                with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as out:
                    block = SAMPLE_RATE // 10                       # 100 ms: stop() is near-instant
                    for i in range(0, len(samples), block):
                        if gen != self._gen:
                            break
                        out.write(samples[i:i + block].reshape(-1, 1))
            except Exception as exc:  # noqa: BLE001 - no output device
                log.warning("could not play speech: %s", exc)
            if self._audio.empty() and self._texts.empty():
                self._stopped.set()
