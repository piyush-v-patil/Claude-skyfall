"""A fake Windows desktop: windows, controls, focus, typing, clicks with consequences.

It stands in for everything the agent touches that needs a real PC: the screen (rendered with Pillow), the
UI Automation layer, the mouse and keyboard, and the window functions in os_control. The REAL perception
pipeline (settling, change detection, encoding, the element table) and the REAL ActionExecutor run on top of
it, so what a scenario tests is Skyfall's code, not a mock of it.

Time is real but small: an action can take ``delay_ms`` (real milliseconds) to show its effect, which is how
slow apps are modelled; the frame source ticks pending effects whenever it is asked for a frame.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import os_control as osc
from perception import CapturedFrame, ElementState, HitInfo, PatternResult, UIElement
from PIL import Image, ImageDraw

NATIVE_W, NATIVE_H = 1280, 720
MONITOR = osc.Monitor(0, r"\\.\DISPLAY1", osc.Rect(0, 0, NATIVE_W, NATIVE_H), osc.Rect(0, 0, NATIVE_W, NATIVE_H - 40),
                      True)
INTERACTIVE = {"Button", "Edit", "CheckBox", "ListItem", "MenuItem", "Hyperlink", "TabItem", "Document", "ComboBox"}

Rect4 = tuple[int, int, int, int]


@dataclass(eq=False)
class Control:
    name: str
    role: str = "Button"
    rect: Rect4 = (0, 0, 0, 0)
    value: str = ""
    password: bool = False
    checked: bool | None = None
    enabled: bool = True
    visible: bool = True
    on_click: Callable[[FakeDesktop, Control], None] | None = None
    on_enter: Callable[[FakeDesktop, Control], None] | None = None
    on_delete: Callable[[FakeDesktop, Control], None] | None = None
    delay_ms: int = 0                      # real ms before a click's effect shows (a slow app)
    ignore_clicks: int = 0                 # the first N clicks do nothing (a flaky button)
    window: Window | None = field(default=None, repr=False)

    @property
    def center(self) -> tuple[int, int]:
        left, top, right, bottom = self.rect
        return (left + right) // 2, (top + bottom) // 2

    def contains(self, x: int, y: int) -> bool:
        left, top, right, bottom = self.rect
        return left <= x < right and top <= y < bottom


@dataclass(eq=False)
class Window:
    title: str
    process: str
    rect: Rect4
    pid: int = 0
    hwnd: int = 0
    controls: list[Control] = field(default_factory=list)
    modal: bool = False                    # a dialog: clicks outside it are ignored while it is up
    minimized: bool = False
    page_text: str = ""                    # text drawn in the window body (a web page, a document)

    def add(self, *controls: Control) -> Window:
        for c in controls:
            c.window = self
            self.controls.append(c)
        return self

    def control(self, name: str) -> Control:
        for c in self.controls:
            if c.name.casefold() == name.casefold():
                return c
        raise KeyError(f"no control {name!r} in {self.title!r}")

    def contains(self, x: int, y: int) -> bool:
        left, top, right, bottom = self.rect
        return left <= x < right and top <= y < bottom


class FakeDesktop:
    """The whole machine: state, events and the rules for what clicking and typing do."""

    def __init__(self) -> None:
        self.windows: list[Window] = []          # front-most first
        self.apps: dict[str, Callable[[FakeDesktop], Window]] = {}
        self.focus: Control | None = None
        self.version = 0                         # bumps on every visible change: the frame source's "new frame"
        self.log: list[tuple[Any, ...]] = []     # what happened, in order
        self.sent: list[dict[str, Any]] = []     # messages that really went out
        self.deleted: list[str] = []
        self.cursor = (NATIVE_W // 2, NATIVE_H // 2)
        self.start_open = False
        self.drawn_texts: list[str] = []         # text drawn in the latest rendered frame
        self.frames_rendered = 0
        self._effects: list[tuple[float, Callable[[], None]]] = []
        self._hooks: list[Callable[[str, dict[str, Any]], None]] = []
        self._next_hwnd = 1000
        self._lock = threading.RLock()
        self._rendered: tuple[int, np.ndarray] | None = None

    # ------------------------------------------------------------- building
    def add_window(self, window: Window, *, front: bool = True) -> Window:
        self._next_hwnd += 1
        window.hwnd = window.hwnd or self._next_hwnd
        window.pid = window.pid or 5000 + len(self.windows) + 1
        for c in window.controls:
            c.window = window
        if front:
            self.windows.insert(0, window)
        else:
            self.windows.append(window)
        self.version += 1
        return window

    def close_window(self, window: Window) -> None:
        if window in self.windows:
            self.windows.remove(window)
            if self.focus is not None and self.focus.window is window:
                self.focus = None
            self.log.append(("close", window.title))
            self.version += 1

    def window(self, title: str) -> Window:
        for w in self.windows:
            if title.casefold() in w.title.casefold():
                return w
        raise KeyError(title)

    # ------------------------------------------------------------- time
    def schedule(self, delay_ms: float, fn: Callable[[], None]) -> None:
        if delay_ms <= 0:
            fn()
            return
        with self._lock:
            self._effects.append((time.monotonic() + delay_ms / 1000.0, fn))

    def tick(self) -> None:
        now = time.monotonic()
        with self._lock:
            due = [e for e in self._effects if e[0] <= now]
            self._effects = [e for e in self._effects if e[0] > now]
        for _t, fn in sorted(due, key=lambda e: e[0]):
            fn()

    def pending_effects(self) -> int:
        return len(self._effects)

    # ------------------------------------------------------------- hooks
    def on_input(self, hook: Callable[[str, dict[str, Any]], None]) -> None:
        """Called before every input operation with (kind, details): a scenario's way to interfere mid-task."""
        self._hooks.append(hook)

    def _before(self, kind: str, **details: Any) -> None:
        for hook in list(self._hooks):
            hook(kind, details)

    # ------------------------------------------------------------- queries
    @property
    def front(self) -> Window | None:
        for w in self.windows:
            if not w.minimized:
                return w
        return None

    def window_at(self, x: int, y: int) -> Window | None:
        for w in self.windows:
            if not w.minimized and w.contains(x, y):
                return w
        return None

    def control_at(self, x: int, y: int) -> Control | None:
        w = self.window_at(x, y)
        if w is None:
            return None
        for c in reversed(w.controls):
            if c.visible and c.contains(x, y):
                return c
        return None

    def modal(self) -> Window | None:
        for w in self.windows:
            if w.modal and not w.minimized:
                return w
        return None

    def clicks_on(self, name: str) -> int:
        return sum(1 for e in self.log if e[0] == "click" and e[2] == name)

    def typed(self) -> list[tuple[str, str]]:
        return [(e[2], e[1]) for e in self.log if e[0] == "type"]

    def stray_keys(self) -> list[str]:
        return [e[1] for e in self.log if e[0] == "stray"]

    # ------------------------------------------------------------- input
    def click(self, x: int, y: int, button: str = "left", count: int = 1) -> None:
        self._before("click", x=x, y=y)
        self.tick()
        self.cursor = (x, y)
        target = self.window_at(x, y)
        modal = self.modal()
        if modal is not None and target is not modal:
            self.log.append(("click_blocked", (x, y), None, modal.title))
            return
        if target is None:
            self.log.append(("click", (x, y), None, None))
            return
        if target is not self.front:
            self.windows.remove(target)
            self.windows.insert(0, target)
            self.version += 1
        ctl = self.control_at(x, y)
        self.log.append(("click", (x, y), ctl.name if ctl else None, target.title))
        if ctl is None or not ctl.enabled:
            return
        if ctl.role in ("Edit", "Document", "ComboBox"):
            self.focus = ctl
            self.version += 1
        if ctl.ignore_clicks > 0:
            ctl.ignore_clicks -= 1
            self.log.append(("click_ignored", ctl.name))
            return
        for _ in range(max(1, count)):
            self.schedule(ctl.delay_ms, lambda c=ctl: self._apply_click(c))

    def _apply_click(self, ctl: Control) -> None:
        if ctl.role == "CheckBox":
            ctl.checked = not bool(ctl.checked)
            self.version += 1
        if ctl.on_click is not None:
            ctl.on_click(self, ctl)
            self.version += 1

    def type_text(self, text: str) -> None:
        self._before("type", text=text)
        self.tick()
        ctl = self.focus
        if self.start_open:
            ctl = self._start_search()
        if ctl is None or ctl.role not in ("Edit", "Document", "ComboBox") or not ctl.enabled:
            self.log.append(("stray", text, self._front_title()))
            return
        buf = ""
        for ch in text:
            if ch == "\n":
                if buf:
                    ctl.value += buf
                    self.log.append(("type", buf, ctl.name))
                    buf = ""
                self._enter(ctl)
            elif ch == "\t":
                continue
            else:
                buf += ch
        if buf:
            ctl.value += buf
            self.log.append(("type", buf, ctl.name))
        self.version += 1

    def hotkey(self, keys: list[str]) -> None:
        self._before("hotkey", keys=list(keys))
        self.tick()
        chord = "+".join(k.lower() for k in keys)
        self.log.append(("hotkey", chord))
        if chord in ("win", "lwin", "win+s"):
            self._open_start()
        elif chord == "enter":
            ctl = self._start_search() if self.start_open else self.focus
            if ctl is not None:
                self._enter(ctl)
        elif chord == "esc":
            modal = self.modal()
            if self.start_open:
                self._close_start()
            elif modal is not None:
                self.close_window(modal)
        elif chord == "alt+f4":
            front = self.front
            if front is not None:
                self.close_window(front)
        elif chord == "delete" and self.focus is not None and self.focus.on_delete is not None:
            self.focus.on_delete(self, self.focus)
            self.version += 1

    def key(self, key: str, down: bool) -> None:
        self._before("key_down" if down else "key_up", key=key)
        self.log.append(("key_down" if down else "key_up", key))

    def scroll(self, x: int | None, y: int | None, direction: str, amount: int) -> None:
        self._before("scroll", x=x, y=y)
        self.log.append(("scroll", direction, amount))
        self.version += 1

    def move(self, x: int, y: int) -> None:
        self._before("move", x=x, y=y)
        self.cursor = (x, y)

    def _enter(self, ctl: Control) -> None:
        if ctl.on_enter is not None:
            ctl.on_enter(self, ctl)
            self.version += 1

    # ------------------------------------------------------------- start menu
    def _open_start(self) -> None:
        def show() -> None:
            if self.start_open:
                return
            win = Window("Start", "searchhost", (240, 120, 780, 680), pid=4100)
            box = Control("Search", "Edit", (260, 140, 760, 180))
            win.add(box)
            self.start_open = True
            self.add_window(win)
        self.schedule(30, show)

    def _close_start(self) -> None:
        for w in list(self.windows):
            if w.process == "searchhost":
                self.close_window(w)
        self.start_open = False

    def _start_search(self) -> Control | None:
        for w in self.windows:
            if w.process == "searchhost":
                return w.controls[0]
        return None

    def launch(self, name: str) -> Window | None:
        """Open an app by (part of) its name; a running one just comes to the front."""
        want = name.casefold().strip()
        for w in self.windows:
            if want and want in w.title.casefold():
                if w is not self.front:
                    self.windows.remove(w)
                    self.windows.insert(0, w)
                    self.version += 1
                return w
        for key, factory in self.apps.items():
            if want and (want in key or key in want):
                win = factory(self)
                self.log.append(("launch", key))
                return self.add_window(win)
        self.log.append(("launch_failed", name))
        return None

    # ------------------------------------------------------------- the screen
    def _front_title(self) -> str:
        return self.front.title if self.front else ""

    def render(self) -> np.ndarray:
        """The current frame (cached until something visible changes)."""
        if self._rendered is not None and self._rendered[0] == self.version:
            return self._rendered[1]
        img = Image.new("RGB", (NATIVE_W, NATIVE_H), (38, 50, 76))
        d = ImageDraw.Draw(img)
        texts: list[str] = []
        d.rectangle((0, NATIVE_H - 40, NATIVE_W, NATIVE_H), fill=(24, 26, 32))
        for w in reversed(self.windows):
            if w.minimized:
                continue
            left, top, right, bottom = w.rect
            d.rectangle((left, top, right, bottom), fill=(245, 245, 248), outline=(120, 120, 130))
            d.rectangle((left, top, right, top + 26), fill=(60, 70, 120))
            d.text((left + 8, top + 7), w.title, fill=(255, 255, 255))
            texts.append(w.title)
            if w.page_text:
                for i, line in enumerate(w.page_text.splitlines()):
                    d.text((left + 16, top + 40 + 16 * i), line, fill=(20, 20, 20))
                    texts.append(line)
            for c in w.controls:
                if not c.visible:
                    continue
                cl, ct, cr, cb = c.rect
                fill = {"Button": (70, 110, 220), "Edit": (255, 255, 255), "CheckBox": (255, 255, 255),
                        "ListItem": (232, 236, 244), "Document": (255, 255, 255)}.get(c.role, (250, 250, 250))
                d.rectangle((cl, ct, cr, cb), fill=fill, outline=(90, 90, 100))
                if c is self.focus:
                    d.rectangle((cl - 2, ct - 2, cr + 2, cb + 2), outline=(255, 140, 70), width=2)
                if c.role == "Edit":
                    shown = "\u2022" * len(c.value) if c.password else c.value
                    d.text((cl + 6, ct + 6), shown or c.name, fill=(30, 30, 30) if shown else (150, 150, 150))
                    if not c.password and c.value:
                        texts.append(c.value)
                else:
                    mark = "[x] " if c.checked else ("[ ] " if c.checked is not None else "")
                    label = mark + c.name
                    d.text((cl + 6, ct + 6), label, fill=(255, 255, 255) if c.role == "Button" else (20, 20, 20))
                    texts.append(c.name)
        arr = np.asarray(img, dtype=np.uint8)
        self._rendered = (self.version, arr)
        self.drawn_texts = texts
        self.frames_rendered += 1
        return arr

    # ------------------------------------------------------------- UIA view
    def elements(self) -> list[UIElement]:
        """The interactive controls of the front window, as the UIA table lists them (ids by order)."""
        win = self.front
        out: list[UIElement] = []
        if win is None:
            return out
        for c in win.controls:
            if not c.visible or c.role not in INTERACTIVE:
                continue
            out.append(UIElement(f"e{len(out) + 1}", c.role, c.name, osc.Rect(*c.rect), is_password=c.password,
                                 focused=c is self.focus))
        return out

    def element_for(self, element_id: str) -> Control | None:
        win = self.front
        if win is None:
            return None
        n = 0
        for c in win.controls:
            if not c.visible or c.role not in INTERACTIVE:
                continue
            n += 1
            if f"e{n}" == element_id:
                return c
        return None


# =============================================================================
# The pieces the agent talks to
# =============================================================================
class FakeGrabber:
    """The frame source: a new frame only when the screen changed (as DXGI delivers them)."""

    def __init__(self, desktop: FakeDesktop) -> None:
        self.desktop = desktop
        self._seq = 0
        self._last_version = -1

    def set_monitor(self, monitor: osc.Monitor) -> None:
        return None

    def acquire_active(self) -> None:
        return None

    def release_active(self) -> None:
        return None

    def latest_for(self, monitor: osc.Monitor, timeout_s: float = 0.4) -> CapturedFrame:
        self.desktop.tick()
        if self.desktop.version != self._last_version:
            self._last_version = self.desktop.version
            self._seq += 1
        return CapturedFrame(self._seq, time.perf_counter() * 1000.0, self.desktop.render(), monitor, "fake")

    def grab_now(self, monitor: osc.Monitor) -> CapturedFrame:
        return self.latest_for(monitor)

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None


class FakeUia:
    """Windows UI Automation, as the agent uses it. Unknown calls are recorded, not fatal, so a new
    feature that asks for something extra still runs (and the scenario can look at what was asked)."""

    def __init__(self, desktop: FakeDesktop) -> None:
        self.desktop = desktop
        self.latency_s = 0.03                  # how long a walk takes (the real one is slower)
        self._pins: dict[str, Control] = {}
        self._elements: dict[str, Control] = {}
        self.unknown_calls: list[str] = []
        self.rect_queries = 0
        self.document_queries = 0

    def walk_async(self, hwnd: int, monitor: osc.Monitor) -> Future:
        """Like the real walk: it takes a little while, and sees the screen as it is when it finishes."""
        fut: Future = Future()

        def walk() -> None:
            time.sleep(self.latency_s)
            self.desktop.tick()
            els = self.desktop.elements()
            self._elements = {el.id: ctl for el in els if (ctl := self.desktop.element_for(el.id))}
            fut.set_result((els, self.latency_s * 1000, "fake uia"))

        threading.Thread(target=walk, daemon=True).start()
        return fut

    def browser_url_async(self, hwnd: int) -> Future | None:
        return None

    def document_text(self, hwnd: int, limit: int = 8000, budget_s: float = 0.25, signature: Any = None) -> str:
        """The page text of the window (what Chrome / Edge expose through the Text pattern)."""
        self.document_queries += 1
        win = next((w for w in self.desktop.windows if w.hwnd == hwnd), None)
        return (win.page_text or "")[:limit] if win is not None else ""

    def document_text_async(self, hwnd: int, signature: Any = None, limit: int = 8000,
                            budget_s: float = 0.25) -> Future:
        fut: Future = Future()
        fut.set_result(self.document_text(hwnd, limit, budget_s, signature))
        return fut

    def focused(self, timeout_s: float = 0.15) -> HitInfo | None:
        ctl = self.desktop.focus
        if ctl is None or ctl.window not in self.desktop.windows:
            return None
        return self._info(ctl, with_value=True)

    def element_at(self, x: int, y: int, timeout_s: float = 0.15) -> HitInfo | None:
        ctl = self.desktop.control_at(x, y)
        return self._info(ctl) if ctl is not None else None

    @staticmethod
    def _info(ctl: Control, with_value: bool = False) -> HitInfo:
        value = None if (ctl.password or not with_value) else ctl.value
        return HitInfo(type=ctl.role, name=ctl.name, is_password=ctl.password, value=value, rect=ctl.rect)

    def pin_element(self, element_id: str) -> str:
        ctl = self._elements.get(element_id) or self.desktop.element_for(element_id)
        if ctl is None:
            return ""
        key = f"{element_id}#{len(self._pins) + 1}"
        self._pins[key] = ctl
        return key

    def element_rect(self, key: str) -> Rect4 | None:
        self.rect_queries += 1
        ctl = self._pins.get(key)
        if ctl is None or not ctl.visible or ctl.window not in self.desktop.windows:
            return None
        return ctl.rect

    def element_state(self, element_id: str, timeout_s: float = 0.12) -> ElementState | None:
        """The control of the latest look as it is now (what the stale-control re-check reads)."""
        ctl = self._elements.get(element_id)
        if ctl is None or not ctl.visible or ctl.window not in self.desktop.windows:
            return None
        return ElementState(rect=ctl.rect, name=ctl.name)

    def act_pattern(self, element_id: str, kind: str, timeout_s: float = 1.5) -> PatternResult:
        return PatternResult(False, "the fake desktop has no UI Automation patterns")

    def shutdown(self) -> None:
        return None

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_"):
            raise AttributeError(name)

        def unknown(*_a: Any, **_k: Any) -> None:
            self.unknown_calls.append(name)
        return unknown


class FakeInput(osc.InputController):
    """The mouse and keyboard: every operation goes to the desktop. Sleeping is quick and abort-aware."""

    def __init__(self, desktop: FakeDesktop) -> None:
        super().__init__()
        self.desktop = desktop
        self.ops: list[tuple[str, Any]] = []

    def wait_for_physical_modifiers_released(self, *_a: Any, **_k: Any) -> bool:  # type: ignore[override]
        return True

    def held_modifiers(self) -> set[str]:
        return set()

    def _sleep(self, ms: float) -> None:  # type: ignore[override]
        osc.InputController.check_abort()
        self.desktop.tick()
        if ms > 0:
            time.sleep(min(ms, 200) / 1000.0 * 0.25)
        osc.InputController.check_abort()

    def _touch(self, kind: str, detail: Any = None) -> None:
        self.check_abort()
        self.ops.append((kind, detail))

    def move(self, x: float, y: float) -> tuple[int, int]:  # type: ignore[override]
        self._touch("move", (x, y))
        self.expected_pos, self.moved_at = (int(x), int(y)), time.monotonic()
        self.desktop.move(int(x), int(y))
        return int(x), int(y)

    def click(self, x: float, y: float, button: str = "left", count: int = 1, modifiers: Any = ()) -> tuple[int, int]:  # type: ignore[override]
        self._touch("click", (x, y))
        self.expected_pos, self.moved_at = (int(x), int(y)), time.monotonic()
        self.desktop.click(int(x), int(y), button, count)
        return int(x), int(y)

    def drag(self, x1: float, y1: float, x2: float, y2: float, button: str = "left", duration_ms: int = 300) -> None:  # type: ignore[override]
        self._touch("drag", (x1, y1, x2, y2))
        self.desktop.click(int(x1), int(y1))
        self.desktop.move(int(x2), int(y2))

    def scroll(self, x: float | None, y: float | None, direction: str, amount: int = 3) -> None:  # type: ignore[override]
        self._touch("scroll", direction)
        self.desktop.scroll(None if x is None else int(x), None if y is None else int(y), direction, amount)

    def type_text(self, text: str) -> None:  # type: ignore[override]
        self._touch("type", text)
        self.desktop.type_text(text)

    def hotkey(self, keys: Any) -> None:  # type: ignore[override]
        self._touch("hotkey", list(keys))
        self.desktop.hotkey([osc.normalize_key_name(k) for k in keys])

    def key_down(self, key: str) -> None:  # type: ignore[override]
        self._touch("key_down", key)
        self.desktop.key(key, True)

    def key_up(self, key: str) -> None:  # type: ignore[override]
        self._touch("key_up", key)
        self.desktop.key(key, False)

    def release_all(self) -> None:  # type: ignore[override]
        return None


class FakeOpener:
    """quick_commands.QuickCommands' open_app / open_url, over the fake desktop's app list."""

    def __init__(self, desktop: FakeDesktop) -> None:
        self.desktop = desktop

    def open_app(self, name: str) -> str:
        before = {w.hwnd for w in self.desktop.windows}
        win = self.desktop.launch(name)
        if win is None:
            raise ValueError(f"no app called {name!r} in the Start menu")
        return f"Opened {win.title}" if win.hwnd not in before else f"Switched to {win.title}"

    def open_url(self, url: str) -> str:
        self.desktop.log.append(("open_url", url))
        return f"Opened {url}"


class FakeSession:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def event(self, kind: str, **data: Any) -> None:
        self.records.append({"event": kind, **data})

    def turn(self, m: Any) -> None:
        self.records.append({"event": "turn", **m.to_record()})

    def save_annotated_frame(self, *_a: Any, **_k: Any) -> None:
        return None


# =============================================================================
# Wiring
# =============================================================================
@contextlib.contextmanager
def installed(desktop: FakeDesktop) -> Iterator[None]:
    """Make os_control's window functions answer from the fake desktop (for the life of the block)."""
    import pytest

    mp = pytest.MonkeyPatch()

    def fg() -> int:
        front = desktop.front
        return front.hwnd if front else 0

    def by_hwnd(hwnd: int) -> Window | None:
        return next((w for w in desktop.windows if w.hwnd == hwnd), None)

    def top_window_at(x: int, y: int) -> int:
        w = desktop.window_at(int(x), int(y))
        return w.hwnd if w else 0

    def focus_window(hwnd: int) -> bool:
        w = by_hwnd(hwnd)
        if w is None:
            return False
        w.minimized = False
        desktop.windows.remove(w)
        desktop.windows.insert(0, w)
        desktop.version += 1
        return True

    mp.setattr(osc, "IS_WINDOWS", True)
    mp.setattr(osc, "foreground_window", fg)
    mp.setattr(osc, "front_signature", lambda: (fg(), desktop._front_title()))
    mp.setattr(osc, "root_window", lambda h: h)
    mp.setattr(osc, "window_pid", lambda h: (by_hwnd(h).pid if by_hwnd(h) else 0))
    mp.setattr(osc, "window_title", lambda h: (by_hwnd(h).title if by_hwnd(h) else ""))
    mp.setattr(osc, "window_process_name", lambda h: (by_hwnd(h).process + ".exe" if by_hwnd(h) else ""))
    mp.setattr(osc, "foreground_process", lambda: (desktop.front.process if desktop.front else ""))
    mp.setattr(osc, "top_window_at", top_window_at)
    mp.setattr(osc, "virtual_screen", lambda: MONITOR.rect)
    mp.setattr(osc, "focus_window", focus_window)
    mp.setattr(osc, "is_window", lambda h: by_hwnd(h) is not None)
    mp.setattr(osc, "monitor_for_window", lambda h: MONITOR)
    mp.setattr(osc, "list_monitors", lambda: [MONITOR])
    mp.setattr(osc, "list_windows", lambda exclude_pid=None: [
        osc.WindowEntry(w.hwnd, w.title, w.process, w.minimized) for w in desktop.windows
        if w.process != "searchhost"])
    mp.setattr(osc, "cursor_pos", lambda: desktop.cursor)
    try:
        yield
    finally:
        mp.undo()
