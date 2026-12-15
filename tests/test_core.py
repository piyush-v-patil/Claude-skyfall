"""Platform-independent unit tests (run anywhere: ``python -m pytest -q``).

They cover the parts most likely to silently misbehave: coordinate maths,
image sizing vs. the API's resize rules, action validation, history pruning,
model routing and the destructive-action gate.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os_control as osc
from agent import (
    ActionBatch,
    ActionStep,
    ModelRouter,
    assess_risk,
    observation_blocks,
    prune_history,
    step_label,
    tool_result,
)
from config import SkyfallConfig, load_config
from perception import (
    CpuOps,
    FrameGrabber,
    Observation,
    Perception,
    UIElement,
    api_resized_size,
    encode_webp,
    fit_image_size,
)


# ----------------------------------------------------------------- config
def test_default_config_is_valid() -> None:
    SkyfallConfig().validate()


def test_env_override_and_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKYFALL_USE_GPU", "0")
    monkeypatch.setenv("SKYFALL_MAX_TURNS", "7")
    cfg = load_config()
    assert cfg.USE_GPU is False
    assert cfg.MAX_TURNS == 7


def test_invalid_config_rejected() -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(SkyfallConfig(), FAST_EFFORT="minimal").validate()


# ------------------------------------------------------------ image sizing
@pytest.mark.parametrize("w,h", [(3840, 2160), (2560, 1440), (1920, 1080), (3440, 1440), (1080, 1920)])
def test_screenshot_is_never_resized_by_api(w: int, h: int) -> None:
    sw, sh = fit_image_size(w, h, 1568)
    assert max(sw, sh) <= 1568
    assert api_resized_size(sw, sh) == (sw, sh)  # API passes it through untouched


def test_4k_maps_to_1568x882() -> None:
    assert fit_image_size(3840, 2160, 1568) == (1568, 882)


def test_api_resize_standard_tier_example() -> None:
    # Documented example: standard tier turns 1920x1080 into 1456x819.
    assert api_resized_size(1920, 1080, max_edge=1568, max_tokens=1568) == (1456, 819)


# ------------------------------------------------------------- coordinates
def _obs(monitor_rect: osc.Rect, img: tuple[int, int]) -> Observation:
    mon = osc.Monitor(1, r"\\.\DISPLAY2", monitor_rect, monitor_rect, False)
    return Observation(seq=1, captured_ms=0.0, monitor=mon, frame=np.zeros((4, 4, 3), np.uint8),
                       image=b"", img_w=img[0], img_h=img[1], fg_hwnd=1, window_title="t", process="p",
                       elements=[UIElement("e1", "Button", "Save", osc.Rect(-3000, 100, -2900, 140))])


def test_vision_to_native_on_left_secondary_4k_monitor() -> None:
    obs = _obs(osc.Rect(-3840, 0, 0, 2160), (1568, 882))
    x0, y0 = obs.image_to_native(0, 0)  # centre of image pixel 0 -> within 2 native px of the corner
    assert -3840 <= x0 <= -3838 and 0 <= y0 <= 2
    x, y = obs.image_to_native(784, 441)
    assert abs(x - (-1920)) <= 2 and abs(y - 1080) <= 2
    bx, by = obs.image_to_native(1567, 881)
    assert -3 <= bx < 0 and 2156 <= by < 2160


def test_round_trip_native_image_native() -> None:
    obs = _obs(osc.Rect(2560, -200, 5120, 1240), (1568, 882))
    for nx, ny in [(2600, -150), (4000, 500), (5100, 1200)]:
        ix, iy = obs.native_to_image(nx, ny)
        rx, ry = obs.image_to_native(ix, iy)
        assert abs(rx - nx) <= 2 and abs(ry - ny) <= 2


def test_element_lookup_and_compact_context() -> None:
    obs = _obs(osc.Rect(-3840, 0, 0, 2160), (1568, 882))
    el = obs.element("e1")
    assert el is not None and el.center == (-2950, 120)
    ctx = obs.context()
    assert ctx["uia_elements"][0] == {"id": "e1", "t": "Button", "n": "Save", "c": [-2950, 120]}


def test_absolute_normalisation_corners() -> None:
    vs = osc.Rect(-1920, -300, 3840, 1440)
    assert osc.to_absolute(-1920, -300, vs) == (0, 0)
    assert osc.to_absolute(3839, 1439, vs) == (65535, 65535)
    ax, _ = osc.to_absolute(0, 0, vs)
    assert abs(ax - round(1920 * 65535 / 5759)) <= 1


def test_key_names_and_hotkey_parsing() -> None:
    assert osc.vk_for("Enter") == 0x0D
    assert osc.vk_for("escape") == 0x1B
    assert osc.vk_for("F5") == 0x74
    assert osc.vk_for("pgdn") == 0x22
    mods, key = osc.parse_hotkey("ctrl+shift+space")
    assert mods == frozenset({"ctrl", "shift"}) and key == 0x20
    with pytest.raises(ValueError):
        osc.vk_for("hyperkey")


# ---------------------------------------------------------------- actions
def test_action_validation() -> None:
    ActionStep(type="click", element_id="e3")
    ActionStep(type="click", x=10, y=20, source="vision")
    ActionStep(type="hotkey", keys=["ctrl", "l"])
    with pytest.raises(ValueError):
        ActionStep(type="click")
    with pytest.raises(ValueError):
        ActionStep(type="drag", element_id="e1")
    with pytest.raises(ValueError):
        ActionStep(type="hotkey", keys=["ctrl", "nonsense"])
    with pytest.raises(ValueError):
        ActionStep(type="type", text="")
    with pytest.raises(ValueError):
        ActionBatch.model_validate({"actions": [], "stop_condition": "x"})
    batch = ActionBatch.model_validate({"actions": [{"type": "click", "element_id": "e1"},
                                                    {"type": "type", "text": "weather"},
                                                    {"type": "hotkey", "keys": ["enter"]}],
                                        "stop_condition": "results visible"})
    assert len(batch.actions) == 3 and batch.expect_change is True


def test_step_labels() -> None:
    obs = _obs(osc.Rect(0, 0, 1920, 1080), (1456, 819))
    assert step_label(ActionStep(type="click", element_id="e1"), obs) == "Click “Save”"
    assert step_label(ActionStep(type="hotkey", keys=["ctrl", "l"]), obs) == "Press Ctrl+L"
    assert step_label(ActionStep(type="type", text="hi\n"), obs) == "Type “hi⏎”"


# ---------------------------------------------------------------- safety
def test_risk_gate() -> None:
    assert assess_risk(ActionStep(type="hotkey", keys=["shift", "delete"]), "", "", "Explorer", None)
    assert assess_risk(ActionStep(type="hotkey", keys=["alt", "f4"]), "", "", "*notes.txt - Notepad", None)
    assert assess_risk(ActionStep(type="hotkey", keys=["delete"]), "", "", "Explorer", "ListItem")
    assert assess_risk(ActionStep(type="hotkey", keys=["delete"]), "", "", "Notepad", "Document") is None
    assert assess_risk(ActionStep(type="click", element_id="e1"), "Delete", "Button", "Mail", None)
    assert assess_risk(ActionStep(type="click", element_id="e1"), "Don't save", "Button", "Word", None)
    assert assess_risk(ActionStep(type="click", element_id="e1"), "Close", "Button", "*draft - Notepad", None)
    assert assess_risk(ActionStep(type="click", element_id="e1"), "Close", "Button", "draft - Notepad", None) is None
    assert assess_risk(ActionStep(type="click", element_id="e1"), "Search", "Edit", "Chrome", None) is None


# ---------------------------------------------------------------- routing
def test_router_keywords_and_escalation() -> None:
    cfg = SkyfallConfig()
    r = ModelRouter(cfg)
    assert r.pick(0, "open notepad")[0] == cfg.FAST_MODEL
    assert r.pick(0, "copy the table from excel then paste it into word")[0] == cfg.REASONING_MODEL
    assert r.pick(1, "x")[0] == cfg.FAST_MODEL
    r.record(changed=False, expect_change=True, escalate_flag=False)
    assert r.pick(2, "x")[0] == cfg.FAST_MODEL
    r.record(changed=False, expect_change=True, escalate_flag=False)
    assert r.pick(3, "x")[0] == cfg.REASONING_MODEL      # 2 no-change turns -> escalate once
    assert r.pick(4, "x")[0] == cfg.FAST_MODEL
    r.record(changed=True, expect_change=True, escalate_flag=True)
    assert r.pick(5, "x")[0] == cfg.REASONING_MODEL      # model asked for it


# ---------------------------------------------------------------- history
def test_prune_keeps_newest_images_only() -> None:
    obs = _obs(osc.Rect(0, 0, 1920, 1080), (1456, 819))
    obs.image = encode_webp(np.zeros((8, 8, 3), np.uint8), 75, 0)
    img, ctx = observation_blocks(obs, 0)
    messages: list[dict] = [{"role": "user", "content": [img, {"type": "text", "text": "cmd"}, ctx]}]
    for turn in range(1, 5):
        messages.append({"role": "assistant", "content": [{"type": "text", "text": "ok"}]})
        res = tool_result(f"t{turn}", "{}")
        res["content"].extend(observation_blocks(obs, turn))
        messages.append({"role": "user", "content": [res]})
    pruned = prune_history(messages, 2)
    assert pruned == 6  # 3 images + 3 context tables
    images = [b for _, _, b in __import__("agent")._iter_blocks(messages) if b.get("type") == "image"]
    assert len(images) == 2
    assert messages[0]["content"][0] == {"type": "text", "text": "[Older screenshot pruned]"}
    assert messages[0]["content"][2]["text"] == "[UI context from turn 0 pruned]"
    assert prune_history(messages, 2) == 0  # idempotent


# ---------------------------------------------------------------- vision ops
def test_cpu_ops() -> None:
    ops = CpuOps(stride=8)
    a = np.zeros((2160, 3840, 3), np.uint8)
    b = a.copy()
    assert ops.diff(a, b) == 0.0
    b[:, :, :] = 10
    assert abs(ops.diff(a, b) - 10.0) < 1e-6
    small = ops.downscale(a, (1568, 882))
    assert small.shape == (882, 1568, 3)
    assert len(encode_webp(small, 75, 0)) > 0


def test_risk_gate_accounts_for_held_modifiers() -> None:
    assert assess_risk(ActionStep(type="hotkey", keys=["f4"]), "", "", "Notes", None, {"lalt"})
    assert assess_risk(ActionStep(type="key_down", keys=["delete"]), "", "", "Notes", "Edit", {"shift"})
    assert assess_risk(ActionStep(type="hotkey", keys=["ralt", "f4"]), "", "", "Notes", None)
    assert assess_risk(ActionStep(type="hotkey", keys=["ctrl", "del"]), "", "", "Notes", "Edit") is None


def test_unchanged_desktop_after_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    obs = _obs(osc.Rect(0, 0, 4, 4), (4, 4))
    grabber = FrameGrabber(SkyfallConfig(USE_GPU=False))
    camera = SimpleNamespace(grab=lambda *, copy, new_frame_only: None if new_frame_only else obs.frame,
                             release=lambda: None)
    monkeypatch.setattr(osc, "list_monitors", lambda: [obs.monitor])
    monkeypatch.setattr(grabber, "_camera_for", lambda _: camera)
    perception = SimpleNamespace(target_window=lambda: obs.fg_hwnd, grabber=grabber, ops=CpuOps(1),
                                 cfg=SkyfallConfig(USE_GPU=False))
    grabber.acquire_active()
    grabber.start()
    try:
        first = grabber.latest_for(obs.monitor, 2)
        assert first and first.seq == obs.seq
        assert Perception.is_stale(perception, obs)
        grabber.release_active()
        grabber.acquire_active()
        second = grabber.latest_for(obs.monitor, 2)
        assert second and second.seq > first.seq
        assert not Perception.is_stale(perception, obs)
    finally:
        grabber.release_active()
        grabber.stop()
