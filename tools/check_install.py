"""Post-install verification for Claude-Skyfall (run by install.ps1).

    python tools/check_install.py [--cpu] [--download-models]

Checks Python, every dependency, the GPU path, the project modules, monitors and
the microphone, and optionally downloads + warms up the selected speech model so the
first launch does not wait for it. Exit code 0 when every required check passes.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IS_WINDOWS = sys.platform == "win32"

# (import name, pip name, required)
PACKAGES: list[tuple[str, str, bool]] = [
    ("anthropic", "anthropic", True),
    ("httpx2", "httpx2", True),
    ("h2", "h2", True),
    ("numpy", "numpy", True),
    ("PIL", "pillow", True),
    ("pydantic", "pydantic", True),
    ("rich", "rich", True),
    ("PySide6", "PySide6", True),
    ("pynput", "pynput", True),
    ("mss", "mss", True),
    ("dxcam", "dxcam", False),
    ("comtypes", "comtypes", IS_WINDOWS),
    ("sounddevice", "sounddevice", False),
    ("onnx_asr", "onnx-asr", False),
    ("faster_whisper", "faster-whisper", False),
]

PROJECT_MODULES = ["config", "telemetry", "os_control", "perception", "voice_input", "agent", "overlay",
                   "user_settings", "settings_window", "audio_duck", "fx", "quick_commands",
                   "echo_cancel", "updater", "speech_output"]


class Report:
    def __init__(self) -> None:
        self.failed_required = 0
        self.warnings = 0

    def ok(self, label: str, detail: str = "") -> None:
        print(f"        ok    {label:<22} {detail}".rstrip())

    def warn(self, label: str, detail: str) -> None:
        self.warnings += 1
        print(f"        warn  {label:<22} {detail}")

    def fail(self, label: str, detail: str) -> None:
        self.failed_required += 1
        print(f"        FAIL  {label:<22} {detail}")

    def run(self, label: str, fn: Callable[[], str], *, required: bool = True) -> bool:
        try:
            detail = fn()
        except Exception as exc:  # noqa: BLE001 - every failure is reported, never raised
            msg = f"{type(exc).__name__}: {exc}"
            (self.fail if required else self.warn)(label, msg[:160])
            return False
        self.ok(label, detail)
        return True


def check_python() -> str:
    if sys.version_info < (3, 11):  # noqa: UP036 - the user may run this with any Python
        raise RuntimeError(f"Python {sys.version.split()[0]} found, 3.11+ required")
    return sys.version.split()[0]


def check_package(module: str, dist: str | None = None) -> Callable[[], str]:
    def _check() -> str:
        mod = importlib.import_module(module)
        try:
            return metadata.version(dist or module)
        except metadata.PackageNotFoundError:
            return str(getattr(mod, "__version__", ""))
    return _check


def check_backend(cpu: bool) -> Callable[[], str]:
    def _check() -> str:
        from config import load_config  # noqa: PLC0415 - after sys.path setup

        cfg = load_config(USE_GPU=False) if cpu else load_config()
        if cpu:
            return "CPU pipeline (forced)"
        if cfg.USE_GPU:
            return f"GPU pipeline on {cfg.GPU_NAME}"
        return "CPU pipeline (GPU path unavailable - see warnings above)"
    return _check


def check_monitors() -> str:
    from os_control import list_monitors  # noqa: PLC0415

    monitors = list_monitors()
    if not monitors:
        raise RuntimeError("no monitors reported")
    parts = [f"{m.rect.width}x{m.rect.height}{'*' if m.primary else ''}" for m in monitors]
    return f"{len(monitors)} found: {', '.join(parts)}"


def check_microphone() -> str:
    import sounddevice as sd  # noqa: PLC0415

    dev = sd.query_devices(kind="input")
    return str(dev["name"])


def download_voice() -> str:
    import speech_output  # noqa: PLC0415

    t0 = time.perf_counter()
    speech_output.ensure_models(lambda msg: print(f"              {msg}", flush=True))
    from kokoro_onnx import Kokoro  # noqa: PLC0415

    folder = speech_output.MODEL_DIR
    Kokoro(str(folder / "kokoro-v1.0.int8.onnx"), str(folder / "voices-v1.0.bin")).create(
        "Ready.", voice="af_heart", lang="en-us")
    return f"Kokoro ready in {time.perf_counter() - t0:.0f}s"


def check_echo_cancel() -> str:
    import numpy as np  # noqa: PLC0415

    from echo_cancel import EchoCanceller  # noqa: PLC0415

    ec = EchoCanceller(16000)
    if not ec.start(loopback=False):
        raise RuntimeError(ec.error or "unavailable")
    ec.push_reference(np.zeros(320, dtype=np.float32))
    ec.process(np.zeros(320, dtype=np.float32))
    if IS_WINDOWS:
        import soundcard  # noqa: F401, PLC0415

    return "WebRTC AEC3" + (" + speaker loopback" if IS_WINDOWS else "")


def download_models(cpu: bool) -> Callable[[], str]:
    def _check() -> str:
        from config import load_config  # noqa: PLC0415
        from voice_input import Transcriber  # noqa: PLC0415

        cfg = load_config(USE_GPU=False) if cpu else load_config()
        print(f"              downloading/warming {cfg.summary()['speech']} - first time can take minutes...",
              flush=True)
        t0 = time.perf_counter()
        tr = Transcriber(cfg)
        tr.load()
        if tr.device == "unloaded":
            raise RuntimeError(tr.error or "model failed to load")
        return f"{tr.device} ready in {time.perf_counter() - t0:.0f}s"
    return _check


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu", action="store_true", help="verify the CPU pipeline only")
    ap.add_argument("--download-models", action="store_true", help="download and warm up the selected speech model")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="              %(levelname)s %(message)s")

    if not args.cpu:
        from parakeet import prefer_cuda_runtime  # noqa: PLC0415

        prefer_cuda_runtime()
    r = Report()
    r.run("python", check_python)
    for module, pip_name, required in PACKAGES:
        r.run(pip_name, check_package(module, pip_name), required=required)
    if not args.cpu:
        r.run("torch", check_package("torch"), required=False)

    modules_ok = all([r.run(f"module {m}", check_package(m)) for m in PROJECT_MODULES])
    if modules_ok:
        r.run("backend", check_backend(args.cpu))
        if IS_WINDOWS:
            r.run("monitors", check_monitors)
        r.run("microphone", check_microphone, required=False)
        r.run("echo cancellation", check_echo_cancel, required=False)
        if args.download_models:
            r.run("speech model", download_models(args.cpu), required=False)
            r.run("voice", download_voice, required=False)

    print()
    if r.failed_required:
        print(f"        {r.failed_required} required check(s) failed, {r.warnings} warning(s).")
        return 1
    print(f"        all required checks passed ({r.warnings} warning(s)).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
