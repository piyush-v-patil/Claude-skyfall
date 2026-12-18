"""Optional lighter live captions with Moonshine (MIT, English): CAPTION_ENGINE = "moonshine".

Skyfall's default captions re-read the newest few seconds with Parakeet a few times a second, about one CPU
core while you talk. Moonshine's streaming models keep their state between calls and only look at the new
audio, so a caption update costs less. Only the LIVE CAPTIONS use it: the words that go to Claude and the
hands-free wake-word check still come from Parakeet (or Whisper). Measured on 12 accented-English clips
(4-core CPU, real-time feed): Parakeet captions 1.94 cores / 31% word error; Moonshine tiny 0.63 cores / 55%,
small 1.03 / 47%, medium 1.37 / 43%. So this saves CPU on machines without a GPU and costs caption accuracy;
it is optional and off by default. The wake word is found in 23 of 24 looks by Parakeet but only 12-17 of 24
by Moonshine, which is why the wake-word check does not use it.

The model files (a one-time download of 45-270 MB, see MODELS) are fetched from Moonshine's own host, checked
against the pinned size and SHA-256 below, and kept under ``models/moonshine``. If anything is missing or
fails (no network, no ``moonshine-voice`` package, a bad file) ``load_engine`` returns None and Skyfall keeps
the Parakeet captions without saying a word.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("skyfall.moonshine")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "moonshine"
SAMPLE_RATE = 16000
DEFAULT_MODEL = "small"            # measured: see README "Moonshine captions"
# short name -> (folder, library model_arch id, download base url, {file: (size, sha256)})
MODELS: dict[str, tuple[str, int, str, dict[str, tuple[int, str]]]] = {
    "tiny": ("tiny-streaming-en", 2, "https://download.moonshine.ai/model/tiny-streaming-en/quantized_26_11_02", {
        "adapter.ort": (1319616, "c5f9f7cc98c27a965d8e200816f7e5c07b892712bb30cf07444bbde4ffd38199"),
        "cross_kv.ort": (1287504, "5f68900da4ea20f40fbe67bbec36399f0d47faedbd7198b29abd9dc5f472ef9f"),
        "decoder_kv.ort": (32748720, "6564f2c9a19de44195a53e336e07d05108f14babab57105d623bb68b79572d75"),
        "encoder.ort": (7675392, "617e403b2aae48f2474e0b148bf835deb9510bc8692efeabfe27203959a3256e"),
        "frontend.model.ort": (23392, "5662679f0e5758646d8eade3bc4b5d9ebda875feb6e696c0cc5f1a08fea2219e"),
        "frontend.weights.ort": (2093416, "55c91d7efab9f7506d7d753131cba72145ff016be3447319fe414a31e13f25b4"),
        "streaming_config.json": (509, "74fe5ddebd63b17caf59e8a3b18c17547ff7bce1642050edbb1c3962674f8950"),
        "tokenizer.bin": (249974, "6884b35fd6377d4c4d32336a0bc152f36b64d1e45b6503683cdc238250a8472d"),
    }),
    "small": ("small-streaming-en", 4, "https://download.moonshine.ai/model/small-streaming-en/quantized_26_11_02", {
        "adapter.ort": (2870320, "100d4806a3ba19b739fa9ae5c952e4d5267983090eea4a085e08d3e0bfd6875b"),
        "cross_kv.ort": (5356496, "aa0ed033b7065ef744c36dce00228c708b43f2f2410e8ec782a960105c8595f7"),
        "decoder_kv.ort": (82043616, "e4fae3869851b861177b5e1619c77ec9262365b2747ec322298d11753e88b38d"),
        "encoder.ort": (44148536, "f61486dc7b017cee99196366dcc977a173f45f2f387b0b7977695d0f0565d234"),
        "frontend.model.ort": (26992, "4a8d5ef7e99a5e3011dbf09ffac4176056587f2aec20f885d606b9f55fbed408"),
        "frontend.weights.ort": (7769416, "5379f3dfebe849c6cbacf84f0aa7441956f9572efe1720d44aa267e7dff93056"),
        "streaming_config.json": (512, "26f02b6afb22d60871a5efd85c3d38e569cc0ddb6c5eb6e93d3260152ae8a47a"),
        "tokenizer.bin": (249974, "6884b35fd6377d4c4d32336a0bc152f36b64d1e45b6503683cdc238250a8472d"),
    }),
    "medium": ("medium-streaming-en", 5, "https://download.moonshine.ai/model/medium-streaming-en/quantized_26_11_02", {
        "adapter.ort": (3651256, "cbc25da09b781d3c7e4519fe7e7869d47caa6659e73b7d6f3dcc00613a5947af"),
        "cross_kv.ort": (11643720, "5a93856515ee2ba577ab968f1238a55b84e6d4cc55b005f7d82d618d7b2db0fc"),
        "decoder_kv.ort": (147137432, "83916c35fe11999ab1034cbc840602268b4f054282d4d7e0376ff2e55dcd4810"),
        "encoder.ort": (94705336, "29ceb7c83876b44a2c47200f5f864c602e4a91d80fd8a09b17246b5b64f2341d"),
        "frontend.model.ort": (28768, "70d3b8de94e3b8e3b81b0fbb019e32a67d3eb40a174292e0db2e3536bdd833ba"),
        "frontend.weights.ort": (11889512, "627934b415c8db6f275a14e59ff419436b27279e00bbc8ea30a274973dfc6dec"),
        "streaming_config.json": (513, "28e83b7a28e91472692a035e0dae3116422ae43aeb2bef5ed822c44ce89b88af"),
        "tokenizer.bin": (249974, "6884b35fd6377d4c4d32336a0bc152f36b64d1e45b6503683cdc238250a8472d"),
    }),
}


def model_ready(name: str = DEFAULT_MODEL) -> bool:
    folder, _arch, _base, files = MODELS[name]
    return all((MODEL_DIR / folder / f).is_file() and (MODEL_DIR / folder / f).stat().st_size == size
               for f, (size, _sha) in files.items())


def ensure_model(name: str = DEFAULT_MODEL, progress: Callable[[str], None] | None = None) -> Path:
    """Download any missing file of a model, verify it, and return the model folder."""
    folder, _arch, base, files = MODELS[name]
    root = MODEL_DIR / folder
    root.mkdir(parents=True, exist_ok=True)
    for fname, (size, sha) in files.items():
        dest = root / fname
        if dest.is_file() and dest.stat().st_size == size:
            continue
        if progress:
            progress(f"downloading caption model file {fname} ({size / 1e6:.0f} MB)")
        part = dest.with_suffix(dest.suffix + ".part")
        digest = hashlib.sha256()
        req = urllib.request.Request(f"{base}/{fname}", headers={"User-Agent": "Claude-Skyfall"})  # noqa: S310
        with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as fh:  # noqa: S310
            while chunk := resp.read(1 << 20):
                digest.update(chunk)
                fh.write(chunk)
        if part.stat().st_size != size or digest.hexdigest() != sha:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{fname} failed its integrity check - try again later")
        part.replace(dest)
    return root


class MoonshineCaptions:
    """Streaming captions: ``begin()`` a turn, ``update(audio_so_far)`` as often as you like, ``end()``."""

    name = "moonshine"

    def __init__(self, model: str = DEFAULT_MODEL, *, library: Any = None) -> None:
        _folder, arch, _base, _files = MODELS[model]
        root = ensure_model(model)
        lib = library
        if lib is None:
            import moonshine_voice as lib  # noqa: PLC0415 - optional dependency
        self.model = model
        self._lib = lib
        self._transcriber = lib.Transcriber(str(root), lib.ModelArch(arch))
        self._lock = threading.Lock()
        self._stream: Any = None
        self._fed = 0
        self.last_pass_s = 0.0

    # ------------------------------------------------------------ a turn
    def begin(self) -> None:
        with self._lock:
            self._open()

    def _open(self) -> None:
        self._close_stream()
        # An enormous update interval: Skyfall asks for a pass itself, once per caption tick, so the
        # library never makes its own extra ones while audio is being added.
        self._stream = self._transcriber.create_stream(update_interval=3600.0)
        self._stream.start()
        self._fed = 0

    def update(self, audio: np.ndarray) -> str:
        """The caption so far. ``audio`` is everything recorded this turn (16 kHz mono float32); only the
        part not yet seen is given to the model."""
        import time  # noqa: PLC0415

        with self._lock:
            if self._stream is None:
                self._open()
            new = audio[self._fed:]
            if new.size:
                self._stream.add_audio(np.asarray(new, dtype=np.float32).tolist(), SAMPLE_RATE)
                self._fed = int(audio.size)
            t0 = time.perf_counter()
            transcript = self._stream.update_transcription()
            self.last_pass_s = time.perf_counter() - t0
        return _join(transcript)

    def end(self) -> None:
        with self._lock:
            self._close_stream()

    def close(self) -> None:
        self.end()
        with self._lock:
            try:
                self._transcriber.close()
            except Exception:  # noqa: BLE001
                pass

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception:  # noqa: BLE001 - a stream that is already gone
                pass
            for method in ("close", "free"):
                fn = getattr(stream, method, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:  # noqa: BLE001
                        pass
                    break


def _join(transcript: Any) -> str:
    return " ".join(t for t in (ln.text.strip() for ln in transcript.lines) if t)


def load_engine(model: str = DEFAULT_MODEL, progress: Callable[[str], None] | None = None) -> MoonshineCaptions | None:
    """The engine, or None (and a log line) if it can't be had: callers fall back to Parakeet captions."""
    try:
        ensure_model(model, progress)
        return MoonshineCaptions(model)
    except Exception as exc:  # noqa: BLE001 - missing package, no network, bad download, unsupported CPU
        log.warning("Moonshine captions unavailable, keeping the Parakeet captions: %s", exc)
        return None
