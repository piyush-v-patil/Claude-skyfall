"""What Claude is never shown, and how on-screen names are made safe to show.

Two jobs, both required (no switch):

* Secrets. Password fields (and fields named like a password, card number, one-time code...) are
  blacked out of every screenshot, zoom and OCR result before it leaves this PC. If a password field
  has keyboard focus and Windows cannot say where it is, the whole screenshot is withheld instead.
* Names. Control names, window titles and OCR text come from other programs and web pages, so they
  are untrusted: odd characters are stripped, emails, links, long numbers and token-like strings are
  replaced by a short placeholder, and everything is trimmed.

Nothing here touches Qt or Windows: it works on rectangles in native desktop pixels and on arrays.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

Rect = tuple[int, int, int, int]            # left, top, right, bottom

# A field with one of these in its name holds something secret. Only value fields are matched by name:
# a button called "Forgot password?" or a page titled "Password reset" is not itself a secret.
SECRET_NAME_RE = re.compile(
    r"(?i)(?<![a-z])(?:pass(?:word|code|phrase|wd)|secret|token|api[ _-]?key|private key|card number|"
    r"credit card|debit card|cvv|cvc|security code|one[- ]time|otp|verification code|"
    r"recovery (?:code|key)|seed phrase|ssn|social security|pin code|pin)(?![a-z])")
SECRET_VALUE_TYPES = {"Edit", "ComboBox"}
REDACT_PAD = 6                               # px of margin around a blacked-out field


@dataclass
class Redaction:
    rects: list[Rect] = field(default_factory=list)   # native desktop pixels, padded and merged
    withhold: str = ""                                # non-empty: send no screenshot at all (why)


def is_secret_element(el: Any) -> bool:
    """Is this UI element a place where a secret is typed or shown?"""
    if getattr(el, "is_password", False):
        return True
    return getattr(el, "type", "") in SECRET_VALUE_TYPES and bool(SECRET_NAME_RE.search(getattr(el, "name", "") or ""))


def merge_rects(rects: Iterable[Rect], gap: int = 0) -> list[Rect]:
    """Union of rectangles that overlap or lie within ``gap`` px of each other."""
    out: list[Rect] = []
    for r in rects:
        cur = r
        merged = True
        while merged:
            merged = False
            for other in out:
                if (cur[0] <= other[2] + gap and other[0] <= cur[2] + gap
                        and cur[1] <= other[3] + gap and other[1] <= cur[3] + gap):
                    out.remove(other)
                    cur = (min(cur[0], other[0]), min(cur[1], other[1]), max(cur[2], other[2]), max(cur[3], other[3]))
                    merged = True
                    break
        out.append(cur)
    return out


def secret_regions(elements: Sequence[Any], focused: Any = None, pad: int = REDACT_PAD) -> Redaction:
    """What to black out for this observation.

    ``elements``: the UIA element table (each with .rect, .is_password, .type, .name).
    ``focused``: what Windows says has keyboard focus (.is_password, .type, .name, .rect as a
    left/top/right/bottom tuple or None), or None when unknown. A focused secret field whose position
    is unknown makes the whole screenshot unsafe to send.
    """
    rects: list[Rect] = []
    for el in elements:
        if is_secret_element(el):
            r = el.rect
            rects.append((int(r.left) - pad, int(r.top) - pad, int(r.right) + pad, int(r.bottom) + pad))
    withhold = ""
    if focused is not None and is_secret_element(focused):
        fr = getattr(focused, "rect", None)
        if fr is not None:
            rects.append((int(fr[0]) - pad, int(fr[1]) - pad, int(fr[2]) + pad, int(fr[3]) + pad))
        else:
            withhold = "a password field has keyboard focus and its position is unknown"
    return Redaction(merge_rects(rects, gap=pad), withhold)


def apply_redaction(rgb: np.ndarray, origin: tuple[int, int], rects: Sequence[Rect], scale: float = 1.0) -> np.ndarray:
    """A copy of ``rgb`` with each rectangle (native desktop pixels) painted black.

    ``origin``: the native pixel that array pixel (0, 0) shows. ``scale``: array pixels per native pixel
    (1.0 for a full-resolution capture). Returns ``rgb`` itself, unchanged, when nothing overlaps.
    """
    h, w = rgb.shape[:2]
    boxes: list[tuple[int, int, int, int]] = []
    for left, top, right, bottom in rects:
        x0 = max(0, math.floor((left - origin[0]) * scale))
        y0 = max(0, math.floor((top - origin[1]) * scale))
        x1 = min(w, math.ceil((right - origin[0]) * scale))
        y1 = min(h, math.ceil((bottom - origin[1]) * scale))
        if x1 > x0 and y1 > y0:
            boxes.append((x0, y0, x1, y1))
    if not boxes:
        return rgb
    out = rgb.copy()
    for x0, y0, x1, y1 in boxes:
        out[y0:y1, x0:x1] = 0
    return out


def rect_hits(rect: Rect, regions: Sequence[Rect]) -> bool:
    """Does ``rect`` touch any of ``regions``?"""
    return any(rect[0] < r[2] and r[0] < rect[2] and rect[1] < r[3] and r[1] < rect[3] for r in regions)


# ------------------------------------------------------------------------------------------ names
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad\u061c\u180e"
                               "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"))
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|dev|ai|app|co|me|ly)\b/\S*")
_DIGITS_RE = re.compile(r"(?<![\w])(?:\d[ -]?){9,}\d(?![\w])")
_WORDLIKE_RE = re.compile(r"[A-Za-z0-9+/=_-]{24,}")


def _entropy(s: str) -> float:
    counts = Counter(s)
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def _looks_like_token(s: str) -> bool:
    """A long run of random-looking letters and digits (an API key, a session id...), not a long word."""
    if not (re.search(r"[A-Za-z]", s) and re.search(r"\d", s)):
        return False
    if s.lower().startswith(("sk-", "ghp_", "gho_", "xox", "akia", "eyj")):
        return True
    return _entropy(s) >= 4.2


def _scrub_tokens(text: str) -> str:
    return _WORDLIKE_RE.sub(lambda m: "[token]" if _looks_like_token(m.group(0)) else m.group(0), text)


def clean_control_name(text: str, limit: int = 64) -> str:
    """Make a control name, window title or OCR text safe to show to the model."""
    t = unicodedata.normalize("NFKC", text or "").translate(_INVISIBLE)
    t = "".join(ch if (ch.isprintable() or ch in " \n\t") else " " for ch in t)
    t = _EMAIL_RE.sub("[email]", t)
    t = _URL_RE.sub("[link]", t)
    t = _DIGITS_RE.sub("[number]", t)
    t = _scrub_tokens(t)
    t = " ".join(t.split())
    if len(t) > limit:
        t = t[: max(1, limit - 1)].rstrip() + "\u2026"
    return t
