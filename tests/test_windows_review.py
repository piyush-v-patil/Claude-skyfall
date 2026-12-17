"""Fixes from the Windows / Qt review: a steady top bar, an exact click ring, a calm resting orb,
and a pointer watch that isn't fooled by the secure desktop or "Snap To"."""

from __future__ import annotations

import os
import sys
import time
import types
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QRect
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent as agent_mod
import cursor_label as cl
import fx
import os_control as osc
import overlay as ov
import subtitles as sb
from config import SkyfallConfig
from perception import Observation, UIElement

SCREEN = QRect(0, 0, 1600, 900)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


# ---------------------------------------------------------------- 1. steady top bar
def test_streamed_intent_never_resizes_or_sways_the_bar(qapp: QApplication) -> None:
    bar = sb.SubtitleBar()
    bar.screen_rect = SCREEN
    words = [
        "Opening", "Spotify", "and", "searching", "for", "your", "focus", "playlist", "so", "it", "can", "start",
        "playing", "now",
    ]
    bar.show_intent(words[0])
    size, pos = bar.size(), bar.pos()
    boxes = []
    text = words[0]
    for w in words[1:]:
        text += " " + w
        bar.show_intent(text)
        assert bar.size() == size and bar.pos() == pos          # the window itself never moves or resizes
        boxes.append(bar.box_size())
    widths = [b[0] for b in boxes]
    assert widths == sorted(widths)                              # only ever grows while shown
    cap = bar._max_text_w() + 2 * sb.PAD_X + 18
    assert all(w % sb.WIDTH_STEP == 0 or w == round(cap) for w in widths)
    assert len(set(boxes)) <= 5                                  # a handful of sizes, not one per word


def test_bar_resets_its_size_for_new_text_and_after_hiding(qapp: QApplication) -> None:
    bar = sb.SubtitleBar()
    bar.screen_rect = SCREEN
    bar.show_intent("a fairly long line of text about what Skyfall is doing right now")
    wide = bar.box_size()[0]
    bar.show_user("hi")                                          # a new kind of text: its own size
    assert bar.box_size()[0] < wide
    bar._reveal = bar._target = 0.0                              # fully faded out
    bar._after_anim()                                            # hidden: starts fresh next time
    assert bar._box is None and bar._area is None


def test_shadow_cache_is_not_flooded(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: set[tuple[int, int]] = set()
    real = fx.soft_rrect

    def spy(w: int, h: int, *a: Any, **k: Any) -> Any:
        sizes.add((w, h))
        return real(w, h, *a, **k)

    monkeypatch.setattr(fx, "soft_rrect", spy)
    bar = sb.SubtitleBar()
    bar.screen_rect = SCREEN
    text = ""
    for w in [
        "Opening", "Spotify", "and", "searching", "for", "your", "focus", "playlist", "so", "it", "can", "start",
        "playing", "now", "while", "I", "check", "the", "volume",
    ]:
        text = f"{text} {w}".strip()
        bar.show_intent(text)
        bar.repaint()
    assert len(sizes) <= 5


# ---------------------------------------------------------------- 4. one screen per appearance
def test_bar_stays_on_the_screen_it_appeared_on(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    left = types.SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 1600, 900))
    right = types.SimpleNamespace(availableGeometry=lambda: QRect(1600, 0, 1920, 1080))
    current = {"s": left}
    monkeypatch.setattr(sb, "screen_for_cursor", lambda: current["s"])
    bar = sb.SubtitleBar()
    bar.show_intent("Opening Spotify")
    first = bar.pos()
    current["s"] = right                                         # Skyfall moved the pointer to the other monitor
    bar.show_intent("Opening Spotify and searching")
    bar.set_status("Working")
    assert bar.pos() == first and bar.x() < 1600
    bar._reveal = bar._target = 0.0                              # fully faded out
    bar._after_anim()
    bar.show_intent("Next task")                                 # a fresh appearance follows the pointer
    assert bar.x() >= 1600


# ---------------------------------------------------------------- 2+3. click ring
def test_physical_points_map_to_qt_coordinates_per_screen() -> None:
    primary = types.SimpleNamespace(geometry=lambda: QRect(0, 0, 1920, 1080), devicePixelRatio=lambda: 1.0)
    hidpi = types.SimpleNamespace(geometry=lambda: QRect(1920, 0, 1707, 960), devicePixelRatio=lambda: 1.5)
    screens = [primary, hidpi]
    assert cl.native_to_logical(100, 200, screens) == QPoint(100, 200)
    assert cl.native_to_logical(1920 + 300, 150, screens) == QPoint(1920 + 200, 100)
    assert cl.native_to_logical(1920 + 2550, 1430, screens) == QPoint(1920 + 1700, 953)


class FakeInput:
    def __init__(self) -> None:
        self.clicks: list[tuple[int, int]] = []

    def wait_for_physical_modifiers_released(self, *a: Any) -> bool:
        return True

    def check_abort(self) -> None: ...
    def release_all(self) -> None: ...
    def _sleep(self, ms: float) -> None: ...
    def held_modifiers(self) -> set[str]:
        return set()

    def click(self, x: int, y: int, **kw: Any) -> None:
        self.clicks.append((x, y))

    def hotkey(self, keys: list[str]) -> None: ...


class ClickUI(agent_mod.NullUI):
    def __init__(self) -> None:
        self.points: list[tuple[int, int]] = []
        self.outlined: list[tuple[int, int, int, int] | None] = []

    def clicked(self, x: int, y: int) -> None:
        self.points.append((x, y))

    def highlight(self, anchor) -> None:  # noqa: ANN001
        self.outlined.append(anchor.rect)


def test_executor_reports_every_click_by_type_with_its_exact_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_mod, "MARK_GAP_S", 0.0)          # steps run instantly here
    ex = agent_mod.ActionExecutor(SkyfallConfig(USE_GPU=False, CONFIRM_DESTRUCTIVE=False),
                                  types.SimpleNamespace(uia=None), agent_mod.NullUI())
    ex.input = FakeInput()  # type: ignore[assignment]
    ex.ui = ClickUI()
    mon = osc.Monitor(0, r"\\.\DISPLAY1", osc.Rect(0, 0, 1920, 1080), osc.Rect(0, 0, 1920, 1040), True)
    obs = Observation(seq=1, captured_ms=0.0, monitor=mon, frame=np.zeros((4, 4, 3), np.uint8), image=b"",
                      img_w=1920, img_h=1080, fg_hwnd=0, window_title="t", process="p",
                      elements=[UIElement("e1", "Button", "Send", osc.Rect(100, 100, 140, 120)),
                                UIElement("e2", "ListItem", "File", osc.Rect(480, 390, 520, 410))])
    batch = agent_mod.ActionBatch.model_validate({"stop_condition": "x", "actions": [
        {"type": "click", "element_id": "e1", "label": "Press the Send button"},     # Claude's own label
        {"type": "hotkey", "keys": ["ctrl", "s"]},
        {"type": "right_click", "element_id": "e2"},
        {"type": "click", "x": 900, "y": 600, "source": "vision"}]})
    ex.run(batch, obs)
    # Clicked elements are outlined (whatever Claude called the step); a spot with no element gets the ring
    # at its exact point.
    assert ex.ui.outlined == [(100, 100, 140, 120), (480, 390, 520, 410)]
    assert ex.ui.points == [(900, 600)]


def test_controller_flashes_the_ring_where_skyfall_clicked(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    ctl = ov.OverlayController(accent="#FF8A4C", position="bottom_center", autohide_s=4,
                               on_command=lambda _t: None, on_stop=lambda: None, on_quit=lambda: None,
                               on_open_logs=lambda: None, text_surfaces="split")
    seen: list[QPoint] = []
    monkeypatch.setattr(ctl.click_ring, "flash_at", seen.append)
    ctl.plan(["Press the Send button"])
    ctl.step(0, "running")
    ctl.clicked(300, 200)
    ctl.step(0, "done")
    for _ in range(3):
        qapp.processEvents()
    assert len(seen) == 1                                        # from the click itself, not the label text


# ---------------------------------------------------------------- 5. calm resting orb
def test_resting_orb_breathes_slowly_then_holds_still(qapp: QApplication) -> None:
    w = ov.OverlayWindow("#FF8A4C", "bottom_center", 4.0, idle_handle=True, style="orb")
    w.set_state("idle", {})
    assert w._breath.isActive() and w._breath.interval() == ov.BREATH_INTERVAL_MS >= 100
    w._breath_until = time.monotonic() - 1
    w._breathe()
    assert not w._breath.isActive()                              # settled after a while
    w.hover = True
    w.leaveEvent(QEvent(QEvent.Type.Leave))
    assert w._breath.isActive()                                  # the pointer passing by wakes it again
    w.set_suppressed(True)
    assert not w._breath.isActive()
    w.set_state("idle", {})
    assert not w._breath.isActive()                              # never in game mode


# ---------------------------------------------------------------- 6. pointer watch
class Inp:
    expected_pos = None
    moved_at = 0.0


def test_watch_ignores_an_unreadable_pointer() -> None:
    pos: dict[str, Any] = {"p": (500, 500)}
    watch = osc.CursorWatch(Inp(), pos=lambda: pos["p"], snap_to=False)  # type: ignore[arg-type]
    watch._baseline = (500, 500)
    pos["p"] = None                                              # UAC prompt / lock screen
    assert not watch.check()
    pos["p"] = (900, 900)
    assert watch.check()


def test_snap_to_default_button_is_not_mistaken_for_the_user() -> None:
    pos = {"p": (500, 500)}
    fg = {"h": 1}
    watch = osc.CursorWatch(Inp(), pos=lambda: pos["p"], foreground=lambda: fg["h"],  # type: ignore[arg-type]
                            snap_to=True)
    watch._baseline, watch._last_fg = (500, 500), 1
    fg["h"], pos["p"] = 2, (1200, 700)                           # a dialog opened and Windows moved the pointer
    assert not watch.check()
    assert not watch.check()
    pos["p"] = (1400, 900)                                       # then the user really moves it
    assert watch.check()
    no_snap = osc.CursorWatch(Inp(), pos=lambda: (1200, 700), foreground=lambda: 3,  # type: ignore[arg-type]
                              snap_to=False)
    no_snap._baseline = (500, 500)
    assert no_snap.check()                                       # without the setting it counts as usual
