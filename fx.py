"""Soft light for the overlay: real Gaussian-like shadows, glow masks and bloom sprites.

QPainter has no blur, and stacking translucent outlines bands visibly. These are drawn
once into images with numpy (an anti-aliased rounded-rectangle distance field, softened
by three box blurs, which is very close to a Gaussian) and cached by size, so the
per-frame cost is a single image draw.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PySide6.QtGui import QColor, QImage


def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    if r < 1:
        return a
    k = 2 * r + 1
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad), axis=axis, dtype=np.float32)
        a = (c[k:] - c[:-k]) / k if axis == 0 else (c[:, k:] - c[:, :-k]) / k
    return a


def _rrect_alpha(w: int, h: int, x: float, y: float, rw: float, rh: float, radius: float) -> np.ndarray:
    """Anti-aliased coverage (0..1) of a rounded rectangle, from its signed distance field."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = x + rw / 2, y + rh / 2
    qx = np.abs(xx + 0.5 - cx) - (rw / 2 - radius)
    qy = np.abs(yy + 0.5 - cy) - (rh / 2 - radius)
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    inside = np.minimum(np.maximum(qx, qy), 0)
    return np.clip(0.5 - (outside + inside - radius), 0.0, 1.0)


def _to_qimage(alpha: np.ndarray, rgb: tuple[int, int, int]) -> QImage:
    a = np.clip(alpha, 0.0, 1.0)
    h, w = a.shape
    px = np.empty((h, w, 4), np.uint8)               # premultiplied RGBA
    for i, c in enumerate(rgb):
        px[..., i] = (a * c + 0.5).astype(np.uint8)
    px[..., 3] = (a * 255 + 0.5).astype(np.uint8)
    return QImage(px.data, w, h, 4 * w, QImage.Format.Format_RGBA8888_Premultiplied).copy()


@lru_cache(maxsize=96)
def soft_rrect(w: int, h: int, radius: float, blur: int, rgb: tuple[int, int, int] = (0, 0, 0),
               opacity: float = 1.0, spread: float = 0.0) -> tuple[QImage, int]:
    """A blurred rounded rectangle (w x h, grown by ``spread``) and the margin to draw it at.

    Draw it at (x - margin, y - margin) for a shape whose top-left is (x, y).
    """
    m = max(2, int(blur * 2.2 + spread))
    full_w, full_h = w + 2 * m, h + 2 * m
    a = _rrect_alpha(full_w, full_h, m - spread, m - spread, w + 2 * spread, h + 2 * spread,
                     min(radius + spread, (h + 2 * spread) / 2))
    r = max(1, int(round(blur / 2.2)))
    for _ in range(3):
        a = _box_blur(a, r)
    return _to_qimage(a * opacity, rgb), m


@lru_cache(maxsize=32)
def bloom_sprite(color: str, size: int = 48) -> QImage:
    """A particle of light: a hot white core inside a soft halo of ``color``."""
    c = QColor(color)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.hypot(xx + 0.5 - size / 2, yy + 0.5 - size / 2) / (size / 2)
    halo = np.exp(-(d / 0.42) ** 2) * 0.55
    core = np.exp(-(d / 0.11) ** 2)
    alpha = np.clip(halo + core, 0, 1)
    rgb_w = core / np.maximum(alpha, 1e-4)             # how white each pixel is
    px = np.empty((size, size, 4), np.uint8)
    for i, ch in enumerate((c.red(), c.green(), c.blue())):
        val = ch + (255 - ch) * rgb_w
        px[..., i] = (val * alpha + 0.5).astype(np.uint8)
    px[..., 3] = (alpha * 255 + 0.5).astype(np.uint8)
    return QImage(px.data, size, size, 4 * size, QImage.Format.Format_RGBA8888_Premultiplied).copy()
