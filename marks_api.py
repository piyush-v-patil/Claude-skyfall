"""What the agent tells the overlay about on-screen marks: no Qt here, so agent.py stays light.

A mark is pinned to an Anchor: a UI element's rectangle (physical pixels, as UI Automation reports
it) or a single point. The overlay draws rings, notes and review cards next to it (marks.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Anchor:
    """Where a mark belongs. Coordinates are physical desktop pixels."""

    rect: tuple[int, int, int, int] | None = None     # left, top, right, bottom of the element
    x: int | None = None                               # or a single point (vision clicks)
    y: int | None = None
    element_id: str = ""                               # "e12" from the latest UIA walk, if any
    hwnd: int = 0                                      # the element's top-level window
    pid: int = 0                                       # and its process (window-move tracking)

    @property
    def point(self) -> tuple[int, int]:
        if self.rect is not None:
            left, top, right, bottom = self.rect
            return (left + right) // 2, (top + bottom) // 2
        return int(self.x or 0), int(self.y or 0)


@dataclass
class MarkInfo:
    """A persistent mark as Claude is told about it (marks are kept out of its screenshots)."""

    id: str
    kind: str                     # "point" (guide / answer)
    text: str = ""
    number: int | None = None
    element_id: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def compact(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "text": self.text}
        if self.number is not None:
            d["n"] = self.number
        if self.element_id:
            d["on"] = self.element_id
        return d
