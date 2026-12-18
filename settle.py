"""Waiting for the screen to settle, noticing actions that did nothing, and spotting a stuck loop.

Pure numpy and plain Python: the clock, the frame source and the sleeping are passed in, so all of it is
tested and measured without a screen. perception.py and agent.py plug the real ones in.

Three jobs:

* ``wait_until_still``: after an action, look again as soon as the screen has stopped moving. How long it
  must stay still, and how long to give up, depends on the kind of action (``profile_for``): a click on a
  menu item settles in well under a tenth of a second, opening an app or submitting a form needs longer, so
  a page that pauses while loading is not mistaken for "done".
* ``step_effect``: did an action change anything that can be seen? Small controls (a checkbox, a tick, a
  toggle) are judged on a box around the target, so a change too small to move the whole-screen average
  still counts, and a screen that really did nothing is reported as such.
* ``StuckTracker``: the same action with no effect again and again becomes a warning, then a switch to the
  stronger model, then a question to the user.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

# ------------------------------------------------------------------ settling


@dataclass(frozen=True)
class SettleProfile:
    quiet_motion_ms: int      # after something moved: how long the screen must then stay still
    quiet_idle_ms: int        # if nothing has moved yet: how long to wait for the app to start reacting
    cap_ms: int               # never wait longer than this for one action


DEFAULT_PROFILE = SettleProfile(50, 90, 1200)
PROFILES: dict[str, SettleProfile] = {
    "click": SettleProfile(50, 80, 1200),
    "double_click": SettleProfile(50, 80, 1200),
    "right_click": SettleProfile(50, 80, 1000),
    "middle_click": SettleProfile(80, 120, 1500),
    "drag": SettleProfile(80, 100, 1200),
    "scroll": SettleProfile(40, 60, 800),
    "type": SettleProfile(40, 60, 800),
    "type_submit": SettleProfile(200, 250, 3000),     # text ending in Enter: a page or a search may load
    "hotkey": SettleProfile(80, 110, 1500),
    "hotkey_enter": SettleProfile(200, 250, 3000),
    "hotkey_switch": SettleProfile(150, 200, 2000),   # win, alt+tab...: another window comes up
    "open_app": SettleProfile(300, 400, 4000),
    "open_url": SettleProfile(300, 450, 4000),
    "focus_window": SettleProfile(120, 150, 1500),
    "move": SettleProfile(40, 60, 300),
    "point": SettleProfile(40, 60, 300),
    "clear_marks": SettleProfile(40, 60, 300),
    "wait": SettleProfile(40, 60, 300),
}
_SWITCH_KEYS = {"win", "lwin", "rwin", "alt", "tab"}
_ENTER_KEYS = {"enter", "return"}


def profile_for(step_type: str, keys: list[str] | None = None, text: str | None = None) -> SettleProfile:
    """How to wait after this kind of action."""
    if step_type == "type" and (text or "").endswith("\n"):
        return PROFILES["type_submit"]
    if step_type == "hotkey" and keys:
        names = {k.strip().lower() for k in keys}
        if names & _ENTER_KEYS:
            return PROFILES["hotkey_enter"]
        if names & _SWITCH_KEYS:
            return PROFILES["hotkey_switch"]
    return PROFILES.get(step_type, DEFAULT_PROFILE)


def slower(a: SettleProfile, b: SettleProfile) -> SettleProfile:
    """The more patient of two profiles (a batch waits for its slowest part)."""
    return SettleProfile(max(a.quiet_motion_ms, b.quiet_motion_ms), max(a.quiet_idle_ms, b.quiet_idle_ms),
                         max(a.cap_ms, b.cap_ms))


class FrameSource(Protocol):
    def latest(self) -> tuple[int, np.ndarray] | None:
        """(sequence number, rgb frame) of the newest frame, or None. The sequence changes only when the
        screen produced a new frame (desktop duplication delivers frames only when something changed)."""


@dataclass
class Settled:
    frame: tuple[int, np.ndarray] | None     # the last frame seen
    settled: bool                            # False: gave up at the cap
    moved: bool                              # did the screen move at all
    elapsed_ms: float


def wait_until_still(source: FrameSource, profile: SettleProfile, *, diff: Callable[[np.ndarray, np.ndarray], float],
                     clock: Callable[[], float], sleep: Callable[[float], None],
                     should_abort: Callable[[], bool] = lambda: False, baseline: tuple[int, np.ndarray] | None = None,
                     poll_ms: float = 20.0, threshold: float = 1.5) -> Settled:
    """Return the first frame after the screen has stopped moving (or the newest one at the cap).

    ``diff`` is the mean absolute difference of two frames (perception's ``ops.diff``): small things that
    never stop, a caret blinking or a spinner, stay under ``threshold`` and are not waited for.
    """
    start = clock()
    prev = baseline if baseline is not None else source.latest()
    cur = prev
    moved = False
    last_motion = start
    while True:
        if should_abort():
            return Settled(cur, False, moved, clock() - start)
        sleep(poll_ms / 1000.0)
        now = clock()
        cur = source.latest() or cur
        if cur is not None and (prev is None or cur[0] != prev[0]):
            mae = diff(prev[1], cur[1]) if prev is not None else 255.0
            if mae >= threshold:
                moved = True
                last_motion = now
            prev = cur
        elapsed = now - start
        if moved:
            if now - last_motion >= profile.quiet_motion_ms:
                return Settled(cur, True, True, elapsed)
        elif elapsed >= profile.quiet_idle_ms:
            return Settled(cur, True, False, elapsed)
        if elapsed >= profile.cap_ms:
            return Settled(cur, False, moved, elapsed)


# -------------------------------------------------------- did anything change?
SIG_W, SIG_H = 64, 40
TILE_LEVEL = 2.5          # mean grey-level change that makes a tile "changed"
GLOBAL_MIN_TILES = 2      # a clock ticking in a corner is one tile; a menu opening is many
ROI_LEVEL = 12            # per-pixel change that counts inside the box around the target
ROI_MIN_SHARE = 0.004     # a tick in a checkbox is ~2% of its box; a caret in a wide field is ~0.1%
ROI_PAD = 10


def signature(rgb: np.ndarray) -> np.ndarray:
    """A small grey picture of the screen (40 x 64 tiles), cheap to make and to compare."""
    h, w = rgb.shape[:2]
    sy, sx = max(1, h // (SIG_H * 4)), max(1, w // (SIG_W * 4))
    small = rgb[::sy, ::sx].astype(np.int16).sum(axis=2) // 3
    th, tw = small.shape[0] // SIG_H, small.shape[1] // SIG_W
    if th < 1 or tw < 1:                                    # a tiny frame (tests): use it as it is
        return small.astype(np.float32)
    small = small[:th * SIG_H, :tw * SIG_W]
    return small.reshape(SIG_H, th, SIG_W, tw).mean(axis=(1, 3)).astype(np.float32)


def tile_changes(a: np.ndarray, b: np.ndarray) -> int:
    """How many of the signature tiles changed noticeably."""
    sa, sb = signature(a), signature(b)
    if sa.shape != sb.shape:
        return SIG_W * SIG_H
    return int((np.abs(sa - sb) > TILE_LEVEL).sum())


Roi = tuple[int, int, int, int]      # left, top, right, bottom in frame pixels


def roi_share(a: np.ndarray, b: np.ndarray, roi: Roi) -> float:
    """Share of pixels in the box that changed noticeably."""
    h, w = a.shape[:2]
    left, top, right, bottom = roi
    left, top = max(0, left - ROI_PAD), max(0, top - ROI_PAD)
    right, bottom = min(w, right + ROI_PAD), min(h, bottom + ROI_PAD)
    if right - left < 2 or bottom - top < 2:
        return 0.0
    ca, cb = a[top:bottom, left:right], b[top:bottom, left:right]
    step = 2 if (right - left) * (bottom - top) > 120_000 else 1
    ca, cb = ca[::step, ::step], cb[::step, ::step]
    return float((np.abs(ca.astype(np.int16) - cb.astype(np.int16)).max(axis=2) > ROI_LEVEL).mean())


@dataclass(frozen=True)
class Effect:
    changed: bool
    roi_share: float
    tiles: int


def step_effect(before: np.ndarray, after: np.ndarray, roi: Roi | None = None,
                foreground_changed: bool = False) -> Effect:
    """Did the action change anything visible? Deliberately generous: anything moving anywhere counts as
    "something happened", so a no-effect report means the screen really stayed as it was."""
    if before.shape != after.shape or foreground_changed:
        return Effect(True, 1.0, SIG_W * SIG_H)
    share = roi_share(before, after, roi) if roi is not None else 0.0
    tiles = tile_changes(before, after)
    return Effect(share >= ROI_MIN_SHARE or tiles >= GLOBAL_MIN_TILES, share, tiles)


# Controls whose click changes only focus (a caret you cannot see when it is blinking off): never judged.
FOCUS_ONLY_TYPES = frozenset({"Edit", "Document", "ComboBox", "Text", "Pane", "Group", "Window", "Custom"})
_ENTER_ONLY = {"enter", "return"}


def judged_kind(step_type: str, keys: list[str] | None, text: str | None, control_type: str = "") -> str | None:
    """"click" | "submit" | "type" | "scroll" for the actions whose effect is worth checking, else None."""
    if step_type in ("click", "double_click", "right_click", "middle_click"):
        return None if control_type in FOCUS_ONLY_TYPES else "click"
    if step_type == "hotkey" and keys and {k.strip().lower() for k in keys} & _ENTER_ONLY:
        return "submit"
    if step_type == "type" and text and text.strip():
        return "type"
    if step_type == "scroll":
        return "scroll"
    return None


def action_key(step_type: str, label: str, native: tuple[int, int] | None, text: str | None) -> tuple:
    """What "the same action" means for stuck detection: the target's name (or a coarse spot), not its
    element id, which is renumbered at every look."""
    if step_type == "type":
        return ("type", re.sub(r"\s+", " ", (text or "").strip().lower())[:40])
    if label:
        return (step_type, label.strip().lower()[:40])
    if native is not None:
        return (step_type, native[0] // 24, native[1] // 24)
    return (step_type,)


# ------------------------------------------------------------------- stuck loops
@dataclass(frozen=True)
class Verdict:
    count: int
    level: int            # 0 fine, 1 warn Claude, 2 also switch to the stronger model, 3 ask the user


class StuckTracker:
    """The same action, with no visible effect, again and again."""

    def __init__(self, warn_at: int = 2, escalate_at: int = 3, stop_at: int = 4) -> None:
        self.warn_at, self.escalate_at, self.stop_at = warn_at, escalate_at, stop_at
        self._key: tuple | None = None
        self._count = 0

    def reset(self) -> None:
        self._key, self._count = None, 0

    def record(self, key: tuple, had_effect: bool) -> Verdict:
        if had_effect:
            self.reset()
            return Verdict(0, 0)
        if key == self._key:
            self._count += 1
        else:
            self._key, self._count = key, 1
        level = 3 if self._count >= self.stop_at else 2 if self._count >= self.escalate_at else (
            1 if self._count >= self.warn_at else 0)
        return Verdict(self._count, level)


def describe(kind: str, label: str) -> str:
    """What the action was, for the note Claude gets: "click on “Send”", "Enter", "typing"."""
    target = f" on “{label}”" if label else ""
    if kind == "click":
        return f"click{target}"
    if kind == "scroll":
        return "scroll (nothing moved: probably already at the end)"
    return {"submit": "Enter", "type": "typing"}.get(kind, kind)


def noop_note(items: list[dict]) -> str:
    """For Claude, in screen_context: which of this turn's actions visibly changed nothing."""
    parts = [f"step {it['i'] + 1}: {describe(it['kind'], it.get('label', ''))}" for it in items[:4]]
    more = f" (+{len(items) - 4} more)" if len(items) > 4 else ""
    return "no visible change after " + "; ".join(parts) + more + ". It may not have worked."
