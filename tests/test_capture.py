"""Screen capture after idle: a still screen must still produce a frame (DXGI only reports changes)."""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os_control as osc
import perception
from config import SkyfallConfig

MON = osc.Monitor(0, r"\\.\DISPLAY1", osc.Rect(0, 0, 64, 32), osc.Rect(0, 0, 64, 30), True)


class StillScreenCamera:
    """Like dxcam: the first grab returns the desktop, later ones None until something changes."""

    def __init__(self) -> None:
        self.frame = np.full((32, 64, 3), 7, np.uint8)
        self.changed = True
        self.grabs = 0

    def grab(self, copy: bool = True, new_frame_only: bool = True) -> np.ndarray | None:
        self.grabs += 1
        if self.changed:
            self.changed = False
            return self.frame.copy()
        return None if new_frame_only else self.frame.copy()

    def release(self) -> None:
        pass


@pytest.fixture
def grabber(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    g = perception.FrameGrabber(SkyfallConfig())
    cam = StillScreenCamera()
    monkeypatch.setattr(g, "_camera_for", lambda _m: cam)
    g.set_monitor(MON)
    g._thread = threading.Thread(target=g._run, daemon=True)
    g._thread.start()
    yield g, cam
    g._stop.set()
    g._wake.set()
    g._thread.join(timeout=2)


def test_still_screen_after_idle_still_gives_a_frame(grabber) -> None:  # noqa: ANN001
    g, cam = grabber
    g.acquire_active()                       # first command: captures the desktop
    first = g.latest_for(MON, 1.0)
    assert first is not None
    g.release_active()
    time.sleep(0.3)                          # idle: nothing captured, nothing changes on screen
    grabs_while_idle = cam.grabs
    time.sleep(0.6)
    assert cam.grabs == grabs_while_idle     # no capture at all while idle

    g.acquire_active()                       # second command on the same, unchanged screen
    second = g.latest_for(MON, 1.0)
    assert second is not None, "no frame for an unchanged screen (the reported bug)"
    assert second.seq > first.seq            # a fresh publication, not the stale buffer entry
    assert np.array_equal(second.rgb, cam.frame)
    g.release_active()


def test_screen_that_changed_while_idle_is_captured_fresh(grabber) -> None:  # noqa: ANN001
    g, cam = grabber
    g.acquire_active()
    assert g.latest_for(MON, 1.0) is not None
    g.release_active()
    time.sleep(0.3)
    cam.frame = np.full((32, 64, 3), 200, np.uint8)
    cam.changed = True                       # a window opened while Skyfall was idle
    g.acquire_active()
    fresh = g.latest_for(MON, 1.0)
    assert fresh is not None and int(fresh.rgb[0, 0, 0]) == 200
    g.release_active()
