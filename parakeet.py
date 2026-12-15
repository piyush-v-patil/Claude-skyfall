"""Local English transcription with NVIDIA Parakeet TDT 0.6B v2."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

MODEL = "nemo-parakeet-tdt-0.6b-v2"
CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


def prefer_cuda_runtime() -> None:
    """Select the installer's isolated GPU wheel before any ONNX imports."""
    directory = Path(sys.prefix) / "ort-cuda"
    if (directory / "onnxruntime").is_dir() and str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


class Parakeet:
    def __init__(self, gpu: bool, compact: bool = False) -> None:
        if gpu:
            prefer_cuda_runtime()
        import onnx_asr  # noqa: PLC0415
        if gpu:
            import onnxruntime as ort  # noqa: PLC0415

            if CUDA not in ort.get_available_providers():
                raise RuntimeError("CUDA provider missing. Run install.bat with NVIDIA support.")
            ort.preload_dlls()
            self.model = onnx_asr.load_model(MODEL, providers=[CUDA, CPU])
            # ORT may silently retry on CPU when CUDA DLLs are missing.
            encoder = self.model.asr._encoder  # noqa: SLF001 - onnx-asr 0.13 has no public session accessor
            if encoder.get_providers()[0] != CUDA:
                raise RuntimeError("Parakeet encoder could not start on CUDA")
            self.device = "cuda:parakeet-tdt-0.6b-v2"
        else:
            self.model = onnx_asr.load_model(MODEL, quantization="int8" if compact else None)
            self.device = "cpu:parakeet-tdt-0.6b-v2/" + ("int8" if compact else "fp32")
        self.model.recognize(np.zeros(16000, dtype=np.float32), sample_rate=16000)
