"""Reading the text on screen when Windows' accessibility tree has little to offer.

Web pages in older browsers, drawn interfaces, games and some Electron apps report few controls. When
that happens (and only then, and only if the user switched it on) the text found by OCR is added to the
element table as rows ``t1``, ``t2``... so Claude can click text by id like any other control.

Engines, best first: Windows' own recogniser (Windows.Media.Ocr through ``winocr``: nothing to download,
fast, native) and RapidOCR (ONNX, cross-platform). Both are imported lazily; with neither installed
everything here quietly returns nothing.

``ocr_text`` is also what the safety checks use to look for on-screen text that gives orders.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

import redact

log = logging.getLogger("skyfall.ocr")

Box = tuple[int, int, int, int]     # x0, y0, x1, y1 in the pixels of the image that was read

MIN_CONF = 0.55                     # lines less sure than this are dropped
MIN_CHARS = 2
MAX_ROWS = 40                       # rows added to the element table
OCR_MIN_CONTROLS = 6                # fewer interactive controls than this: UI Automation is not enough
OCR_MIN_CONTROLS_BROWSER = 14       # a browser page with few controls is probably an unexposed page
MAX_SIDE = 1600                     # longer images are shrunk for the engine; boxes are scaled back
CACHE_SIZE = 4


@dataclass(frozen=True)
class OcrLine:
    text: str
    box: Box                        # in the pixels of the array given to ocr_text
    conf: float                     # 0..1

    @property
    def center(self) -> tuple[int, int]:
        return (self.box[0] + self.box[2]) // 2, (self.box[1] + self.box[3]) // 2


# ------------------------------------------------------------------------------------- engines
class _Engine:
    name = "none"

    def read(self, rgb: np.ndarray) -> list[OcrLine]:
        raise NotImplementedError


class _WinOcr(_Engine):
    """Windows.Media.Ocr through the ``winocr`` package (a thin wrapper over the WinRT API).

    Unverified from here (no Windows): the WinRT OCR classes are documented for apps with package
    identity; recent Windows 10/11 builds also answer to plain desktop processes, but if this raises on
    the first call the layer falls back to RapidOCR for the rest of the session.
    """

    name = "windows"

    def __init__(self) -> None:
        import winocr  # noqa: PLC0415 - Windows only, optional

        self._winocr = winocr

    def read(self, rgb: np.ndarray) -> list[OcrLine]:
        from PIL import Image  # noqa: PLC0415

        pil = Image.fromarray(rgb)
        result = asyncio.run(self._winocr.recognize_pil(pil, "en"))
        out: list[OcrLine] = []
        for line in getattr(result, "lines", None) or result.get("lines", []):
            words = getattr(line, "words", None) or line.get("words", [])
            text = getattr(line, "text", None) or line.get("text", "")
            if not words or not text:
                continue
            boxes = []
            for w in words:
                r = getattr(w, "bounding_rect", None) or w.get("bounding_rect")
                if r is None:
                    continue
                x = getattr(r, "x", None) if not isinstance(r, dict) else r.get("x")
                y = getattr(r, "y", None) if not isinstance(r, dict) else r.get("y")
                ww = getattr(r, "width", None) if not isinstance(r, dict) else r.get("width")
                hh = getattr(r, "height", None) if not isinstance(r, dict) else r.get("height")
                if None in (x, y, ww, hh):
                    continue
                boxes.append((int(x), int(y), int(x + ww), int(y + hh)))
            if boxes:
                out.append(OcrLine(str(text), (min(b[0] for b in boxes), min(b[1] for b in boxes),
                                               max(b[2] for b in boxes), max(b[3] for b in boxes)), 0.9))
        return out


class _RapidOcr(_Engine):
    name = "rapidocr"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415 - optional

        self._engine = RapidOCR()

    def read(self, rgb: np.ndarray) -> list[OcrLine]:
        # BGR input; the angle classifier is skipped (screen text is upright): about 15% faster.
        result, _elapsed = self._engine(np.ascontiguousarray(rgb[:, :, ::-1]), use_cls=False)
        out: list[OcrLine] = []
        for box, text, conf in result or []:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            out.append(OcrLine(str(text), (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))), float(conf)))
        return out


_engine_lock = threading.Lock()
_engine: _Engine | None = None
_engine_tried = False
_cache: OrderedDict[str, list[OcrLine]] = OrderedDict()
_force_engine: _Engine | None = None            # tests


def set_engine(engine: _Engine | None) -> None:
    """Tests (and callers that want a specific engine) install one; None restores the automatic choice."""
    global _engine, _engine_tried, _force_engine
    with _engine_lock:
        _force_engine = engine
        _engine, _engine_tried = None, False
        _cache.clear()


def get_engine() -> _Engine | None:
    """The best available engine, loaded once; None when no OCR library is installed."""
    global _engine, _engine_tried
    with _engine_lock:
        if _force_engine is not None:
            return _force_engine
        if _engine is not None or _engine_tried:
            return _engine
        _engine_tried = True
        for factory in ((_WinOcr, _RapidOcr) if sys.platform == "win32" else (_RapidOcr,)):
            try:
                _engine = factory()
                log.info("OCR engine: %s", _engine.name)
                break
            except Exception as exc:  # noqa: BLE001 - not installed, no model, unsupported
                log.info("OCR engine %s unavailable: %s", factory.__name__, exc)
        return _engine


def available() -> bool:
    return get_engine() is not None


def _signature(rgb: np.ndarray) -> str:
    """A cheap fingerprint of an image: the same screen reads the same text. Coarse on purpose, so a
    blinking caret or a clock tick does not count as a different screen."""
    small = np.ascontiguousarray(rgb[::8, ::8].mean(axis=2).astype(np.uint8) >> 4)
    return hashlib.blake2b(small.tobytes() + str(rgb.shape).encode(), digest_size=12).hexdigest()


# ---------------------------------------------------------------------------------------- reading
def ocr_text(rgb: np.ndarray, *, key: str | None = None) -> list[OcrLine]:
    """The lines of text in an RGB image, top to bottom (boxes in the image's own pixels).

    Cached by a fingerprint of the image (or ``key``), so asking again about an unchanged screen is free.
    Returns [] when no engine is available or reading fails. Never raises.
    """
    engine = get_engine()
    if engine is None or rgb.size == 0:
        return []
    sig = key or _signature(rgb)
    with _engine_lock:
        hit = _cache.get(sig)
        if hit is not None:
            _cache.move_to_end(sig)
            return list(hit)
    h, w = rgb.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    work = rgb
    if scale < 1.0:
        from PIL import Image  # noqa: PLC0415

        work = np.asarray(Image.fromarray(rgb).resize((round(w * scale), round(h * scale)), Image.Resampling.BILINEAR))
    try:
        lines = engine.read(work)
    except Exception as exc:  # noqa: BLE001
        log.warning("OCR failed (%s): %s", engine.name, exc)
        if engine.name == "windows":
            # The Windows recogniser is not usable from this process: use RapidOCR from now on.
            global _engine, _engine_tried
            with _engine_lock:
                _engine, _engine_tried = None, False
                if _force_engine is None:
                    try:
                        _engine = _RapidOcr()
                        _engine_tried = True
                    except Exception:  # noqa: BLE001
                        _engine_tried = True
        return []
    if scale < 1.0:
        lines = [OcrLine(ln.text, tuple(round(v / scale) for v in ln.box), ln.conf) for ln in lines]   # type: ignore[arg-type]
    lines = sorted((ln for ln in lines if ln.conf >= MIN_CONF and len(ln.text.strip()) >= MIN_CHARS),
                   key=lambda ln: (ln.box[1] // 12, ln.box[0]))
    with _engine_lock:
        _cache[sig] = lines
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    return list(lines)


def needs_ocr(n_controls: int, process_exe: str, browsers: Sequence[str] | set[str]) -> bool:
    """Does the accessibility tree look too thin to find things by?"""
    if n_controls < OCR_MIN_CONTROLS:
        return True
    return process_exe in browsers and n_controls < OCR_MIN_CONTROLS_BROWSER


@dataclass(frozen=True)
class OcrRow:
    text: str                       # cleaned, short
    center: tuple[int, int]         # native desktop pixels
    rect: tuple[int, int, int, int]  # native desktop pixels
    conf: float


def to_rows(lines: Sequence[OcrLine], origin: tuple[int, int], *, scale: float = 1.0,
            secret_rects: Sequence[Any] = (), existing: Sequence[Any] = (), limit: int = MAX_ROWS,
            text_limit: int = 48) -> list[OcrRow]:
    """Element-table rows from OCR lines.

    ``origin``: the native pixel that image pixel (0, 0) shows; ``scale``: image px per native px.
    Lines that touch a secret area are dropped (their text must never reach the model); lines already
    named by a UI Automation control at the same spot are dropped (no duplicate rows); the text is
    cleaned like any other untrusted name.
    """
    rows: list[OcrRow] = []
    for ln in lines:
        left = origin[0] + round(ln.box[0] / scale)
        top = origin[1] + round(ln.box[1] / scale)
        right = origin[0] + round(ln.box[2] / scale)
        bottom = origin[1] + round(ln.box[3] / scale)
        rect = (left, top, right, bottom)
        if secret_rects and redact.rect_hits(rect, list(secret_rects)):
            continue
        text = redact.clean_control_name(ln.text, text_limit)
        if len(text) < MIN_CHARS or not any(ch.isalnum() for ch in text):
            continue
        cx, cy = (left + right) // 2, (top + bottom) // 2
        folded = text.casefold()
        if any(_names_it(el, folded, cx, cy) for el in existing):
            continue
        rows.append(OcrRow(text, (cx, cy), rect, ln.conf))
        if len(rows) >= limit:
            break
    return rows


def _names_it(el: Any, folded_text: str, cx: int, cy: int) -> bool:
    name = (getattr(el, "name", "") or "").casefold()
    r = getattr(el, "rect", None)
    if r is None or not name:
        return False
    inside = r.left - 4 <= cx <= r.right + 4 and r.top - 4 <= cy <= r.bottom + 4
    return inside and (folded_text in name or name in folded_text)


def timed(rgb: np.ndarray) -> tuple[list[OcrLine], float]:
    t0 = time.perf_counter()
    lines = ocr_text(rgb)
    return lines, (time.perf_counter() - t0) * 1000
