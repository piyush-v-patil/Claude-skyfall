"""The zoom action: a small area of the screen at full detail.

Claude sees the screen at a reduced size, so tiny checkboxes, tray icons and small text are hard to hit
or read. ``zoom`` re-crops the area from the live capture at native resolution (never a blurry crop of
the reduced screenshot), scales it for the model, and records exactly how the picture maps back to the
desktop so a click inside it lands on the right native pixel.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

import redact

Rect = tuple[int, int, int, int]

ZOOM_MAX_EDGE = 1000        # longest side of the picture sent
ZOOM_MAX_UPSCALE = 3.0      # a tiny area is enlarged at most this much
ZOOM_MIN_SIDE = 64          # native px: smaller areas are widened around their centre
ZOOM_CONTEXT = 12           # native px of margin around an element, so its edges are visible
ZOOM_QUALITY = 90           # sharper than the screenshot: it exists to show detail
ZOOM_MEDIA_TYPE = "image/jpeg"   # also how history pruning tells a zoom from a screenshot (WebP)


@dataclass(frozen=True)
class ZoomView:
    image: bytes                 # JPEG
    width: int                   # picture size in px
    height: int
    region: Rect                 # the native desktop area shown (left, top, right, bottom)
    native_per_px: float         # native px per picture px (same on both axes)
    redacted: int = 0            # secret areas blacked out inside it

    def to_native(self, x: float, y: float) -> tuple[int, int]:
        """A point in the zoom picture -> the native desktop pixel."""
        x = min(max(x, 0.0), self.width - 1)
        y = min(max(y, 0.0), self.height - 1)
        return round(self.region[0] + (x + 0.5) * self.native_per_px - 0.5), \
            round(self.region[1] + (y + 0.5) * self.native_per_px - 0.5)

    def describe(self) -> str:
        left, top, right, bottom = self.region
        return (f"zoom of native region [{left},{top},{right},{bottom}] shown at {self.width}x{self.height} px "
                f"({self.native_per_px:.3g} native px per picture px); click inside it with source \"zoom\" and "
                f"x/y in this picture, or by element_id")


def clamp_region(region: Rect, bounds: Rect, pad: int = 0) -> Rect | None:
    """``region`` widened by ``pad``, kept at least ZOOM_MIN_SIDE across, and inside ``bounds``; None if it
    does not touch the screen at all."""
    left, top, right, bottom = region[0] - pad, region[1] - pad, region[2] + pad, region[3] + pad
    if right <= bounds[0] or left >= bounds[2] or bottom <= bounds[1] or top >= bounds[3]:
        return None
    if right - left < ZOOM_MIN_SIDE:
        mid = (left + right) / 2
        left, right = round(mid - ZOOM_MIN_SIDE / 2), round(mid + ZOOM_MIN_SIDE / 2)
    if bottom - top < ZOOM_MIN_SIDE:
        mid = (top + bottom) / 2
        top, bottom = round(mid - ZOOM_MIN_SIDE / 2), round(mid + ZOOM_MIN_SIDE / 2)
    # Slide, rather than squash, a region that hangs over the edge.
    width, height = right - left, bottom - top
    left = min(max(left, bounds[0]), max(bounds[0], bounds[2] - width))
    top = min(max(top, bounds[1]), max(bounds[1], bounds[3] - height))
    right, bottom = min(bounds[2], left + width), min(bounds[3], top + height)
    return (left, top, right, bottom)


def render_zoom(frame_rgb: np.ndarray, origin: tuple[int, int], region: Rect,
                secret_rects: list[Rect] | None = None, max_edge: int = ZOOM_MAX_EDGE) -> ZoomView:
    """Crop ``region`` (native desktop pixels) out of a full-resolution capture whose pixel (0, 0) is the
    native pixel ``origin``, black out secrets, and scale it to fit ``max_edge``."""
    h, w = frame_rgb.shape[:2]
    left, top = region[0] - origin[0], region[1] - origin[1]
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(w, region[2] - origin[0]), min(h, region[3] - origin[1])
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("that area is not on the captured screen")
    shown = (x0 + origin[0], y0 + origin[1], x1 + origin[0], y1 + origin[1])
    crop = frame_rgb[y0:y1, x0:x1]
    hidden = 0
    if secret_rects:
        redacted = redact.apply_redaction(crop, (shown[0], shown[1]), secret_rects)
        hidden = sum(1 for r in secret_rects if redact.rect_hits(shown, [r]))
        crop = redacted
    cw, ch = crop.shape[1], crop.shape[0]
    scale = min(ZOOM_MAX_UPSCALE, max_edge / max(cw, ch))
    out_w, out_h = max(1, round(cw * scale)), max(1, round(ch * scale))
    img = Image.fromarray(crop)
    if (out_w, out_h) != (cw, ch):
        img = img.resize((out_w, out_h), Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=ZOOM_QUALITY, subsampling=0)      # no colour smearing around small text
    return ZoomView(buf.getvalue(), out_w, out_h, shown, cw / out_w, hidden)
