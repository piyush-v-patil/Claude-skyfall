"""Push-to-talk triggers: dedicated keys, mouse buttons and a microphone's own switch."""

from __future__ import annotations

import dataclasses
import os
import sys
import threading
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main
import os_control as osc
from config import SkyfallConfig
from voice_input import SWITCH_ARMED_S, AudioRecorder

WM_KEYDOWN, WM_KEYUP = 0x0100, 0x0101


def test_bindings() -> None:
    assert osc.parse_talk_binding("ctrl+shift+space")[0] == "keys"
    assert osc.parse_talk_binding("f13") == ("keys", frozenset(), 0x7C)
    assert osc.parse_talk_binding("vk135")[2] == 135
    assert osc.parse_talk_binding("mouse5") == ("mouse", frozenset(), 2)
    assert osc.parse_talk_binding("micswitch")[0] == "micswitch"
    for typing_key in ("space", "a", "enter", "7"):
        with pytest.raises(ValueError):
            osc.parse_talk_binding(typing_key)
    assert osc.key_spec({"shift", "ctrl"}, 0x20) == "ctrl+shift+space"
    assert osc.key_spec((), 0xA3) == "rctrl"
    assert osc.talk_binding_label("rctrl") == "Right Ctrl"
    assert osc.talk_binding_label("vk200") == "key code 200"


def test_config_accepts_dedicated_keys_and_rejects_typing_keys() -> None:
    dataclasses.replace(SkyfallConfig(), HOTKEY_VOICE="f13").validate()
    dataclasses.replace(SkyfallConfig(), HOTKEY_VOICE="mouse4").validate()
    with pytest.raises(ValueError):
        dataclasses.replace(SkyfallConfig(), HOTKEY_VOICE="space").validate()


@pytest.fixture
def hotkeys(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    monkeypatch.setattr(osc, "_mods_down", frozenset)
    events: list[str] = []
    hk = osc.GlobalHotkeys("ctrl+shift+space", "ctrl+shift+enter", 600,
                           on_voice_press=lambda: events.append("press"),
                           on_voice_release=lambda: events.append("release"),
                           on_text=lambda: None, on_kill=lambda: None, on_confirm=lambda _a: None)

    def drain() -> None:
        while not hk._queue.empty():
            fn = hk._queue.get_nowait()
            if fn is not None:
                fn()

    return hk, events, drain


def key(vk: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(vkCode=vk, dwExtraInfo=0)


def test_detect_captures_a_dedicated_key_then_it_works(hotkeys) -> None:  # noqa: ANN001
    hk, events, drain = hotkeys
    found: list[str | None] = []
    hk.capture_next(found.append)
    hk._filter(WM_KEYDOWN, key(0x7C))                  # F13 from a push-to-talk pedal
    hk._filter(WM_KEYUP, key(0x7C))
    drain()
    assert found == ["f13"] and events == []          # captured, not treated as talking
    hk.set_voice_hotkey("f13")
    hk._filter(WM_KEYDOWN, key(0x7C))
    hk._filter(WM_KEYDOWN, key(0x7C))                  # auto-repeat while held
    hk._filter(WM_KEYUP, key(0x7C))
    drain()
    assert events == ["press", "release"]


def test_detect_captures_a_lone_modifier(hotkeys) -> None:  # noqa: ANN001
    hk, _events, drain = hotkeys
    found: list[str | None] = []
    hk.capture_next(found.append)
    hk._filter(WM_KEYDOWN, key(0xA3))
    hk._filter(WM_KEYUP, key(0xA3))
    drain()
    assert found == ["rctrl"]


def test_esc_cancels_detect(hotkeys) -> None:  # noqa: ANN001
    hk, _events, drain = hotkeys
    found: list[str | None] = []
    hk.capture_next(found.append)
    hk._filter(WM_KEYDOWN, key(0x1B))
    drain()
    assert found == [None]


def test_mouse_button_push_to_talk(hotkeys) -> None:  # noqa: ANN001
    hk, events, drain = hotkeys
    hk.set_voice_hotkey("mouse4")
    btn = types.SimpleNamespace(mouseData=1 << 16, dwExtraInfo=0)
    hk._mouse_filter(0x0200, btn)                      # a move: ignored
    hk._mouse_filter(0x020B, btn)                      # XBUTTON1 down
    hk._mouse_filter(0x020C, btn)                      # up
    hk._mouse_filter(0x020B, types.SimpleNamespace(mouseData=2 << 16, dwExtraInfo=0))   # other button
    drain()
    assert events == ["press", "release"]
    hk._filter(WM_KEYDOWN, key(0x20))                  # the old key combo no longer talks
    drain()
    assert events == ["press", "release"]


def test_mic_switch_detection() -> None:
    rec = AudioRecorder(SkyfallConfig())
    seen: list[bool] = []
    done = threading.Event()

    def on_switch(on: bool) -> None:
        seen.append(on)
        done.set()

    rec.on_switch = on_switch
    block = 320
    rng = np.random.default_rng(0)
    noise = lambda: (rng.standard_normal(block) * 1e-3).astype(np.float32)  # noqa: E731
    silence = np.zeros(block, np.float32)

    for _ in range(100):                               # an always-open mic: never triggers
        rec._track_switch(noise(), block)
    assert seen == []
    for _ in range(int(SWITCH_ARMED_S * 50) + 2):      # muted (digital silence)...
        rec._track_switch(silence, block)
    done.clear()
    rec._track_switch(noise(), block)                  # ...switch pressed: sound arrives
    assert done.wait(1) and seen == [True]
    for _ in range(10):
        rec._track_switch(noise(), block)
    done.clear()
    for _ in range(25):                                # released: silence again
        rec._track_switch(silence, block)
    assert done.wait(1) and seen == [True, False]


def test_detect_routine_reports_the_pressed_button(hotkeys) -> None:  # noqa: ANN001
    hk, _events, _drain = hotkeys
    threading.Thread(target=hk._dispatch_loop, daemon=True).start()
    app = types.SimpleNamespace(voice=None, hotkeys=hk)

    def press_soon(vk: int) -> None:
        threading.Timer(0.2, lambda: (hk._filter(WM_KEYDOWN, key(vk)), hk._filter(WM_KEYUP, key(vk)))).start()

    press_soon(0x7C)
    assert main.SkyfallApp.detect_talk_button(app, 3.0) == {"spec": "f13", "label": "F13"}
    press_soon(0x41)                                   # "A" alone: refused with a reason
    result = main.SkyfallApp.detect_talk_button(app, 3.0)
    assert result["spec"] is None and "typing" in result["error"]
    assert main.SkyfallApp.detect_talk_button(app, 0.3) == {"spec": None, "error": "No button press was detected."}
    hk._queue.put(None)
