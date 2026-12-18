"""Zoom, screenshot detail, secret redaction, clean control names and the OCR layer."""

from __future__ import annotations

import os
import sys
import types
from io import BytesIO
from typing import Any

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent as agent_mod
import config
import ocr_layer
import os_control as osc
import redact
import zoom as zoom_mod
from config import SkyfallConfig
from perception import CpuOps, Observation, Perception, UIElement, encode_webp, fit_image_size


@pytest.fixture(autouse=True)
def _clean_flags() -> Any:
    config.OVERRIDES.clear()
    yield
    config.OVERRIDES.clear()
    ocr_layer.set_engine(None)


def _el(i: str, typ: str, name: str, rect: tuple[int, int, int, int], **kw: Any) -> UIElement:
    return UIElement(id=i, type=typ, name=name, rect=osc.Rect(*rect), **kw)


# ------------------------------------------------------------------------------- names
def test_names_are_cleaned_like_untrusted_text() -> None:
    clean = redact.clean_control_name
    assert clean("Reply\u200b to\u202e  all") == "Reply to all"
    assert clean("Mail from bob@example.com") == "Mail from [email]"
    assert clean("Open https://evil.example/x?token=abc now") == "Open [link] now"
    assert clean("Call 4155550123 or 4155550199") == "Call [number] or [number]"
    assert clean("key sk-ant-api03-Zx9qL2mP8vT4nB7cR1wY5hD3") == "key [token]"
    assert clean("ProjectPlan_FinalVersion_Draft_2026") == "ProjectPlan_FinalVersion_Draft_2026"   # a long word is fine
    assert clean("x" * 200).endswith("\u2026") and len(clean("x" * 200)) == 64
    assert clean("") == ""


def test_secret_fields_are_found_by_flag_and_by_name_but_buttons_are_not() -> None:
    els = [_el("e1", "Edit", "Username", (0, 0, 100, 20)),
           _el("e2", "Edit", "", (0, 30, 100, 50), is_password=True),
           _el("e3", "Edit", "Card number", (0, 60, 100, 80)),
           _el("e4", "Button", "Forgot password?", (0, 90, 100, 110)),
           _el("e5", "Document", "Password reset - Example", (0, 120, 900, 700))]
    red = redact.secret_regions(els)
    assert not red.withhold
    covered = [(0, 30, 100, 50), (0, 60, 100, 80)]
    assert all(redact.rect_hits(c, red.rects) for c in covered)
    assert not redact.rect_hits((0, 0, 100, 20), red.rects)         # the username field stays visible
    assert not redact.rect_hits((0, 90, 100, 110), red.rects)       # a button about passwords is not a secret
    assert not redact.rect_hits((0, 200, 900, 700), red.rects)      # nor a page titled "Password reset"


def test_a_focused_password_field_with_no_known_position_withholds_the_screenshot() -> None:
    focused = types.SimpleNamespace(is_password=True, type="Edit", name="", rect=None)
    assert "password" in redact.secret_regions([], focused).withhold
    focused.rect = (10, 10, 50, 30)
    red = redact.secret_regions([], focused)
    assert not red.withhold and redact.rect_hits((20, 15, 30, 20), red.rects)


def test_redaction_blacks_out_only_the_secret_area_at_any_scale() -> None:
    rgb = np.full((200, 400, 3), 255, np.uint8)
    out = redact.apply_redaction(rgb, (1000, 500), [(1100, 520, 1200, 540)])
    assert out[30, 150].sum() == 0 and out[30, 99].sum() == 765 and rgb[30, 150].sum() == 765   # original untouched
    half = np.full((100, 200, 3), 255, np.uint8)                    # the same screen at half size
    out2 = redact.apply_redaction(half, (1000, 500), [(1100, 520, 1200, 540)], scale=0.5)
    assert out2[15, 75].sum() == 0 and out2[15, 49].sum() == 765
    assert redact.apply_redaction(rgb, (0, 0), [(5000, 5000, 6000, 6000)]) is rgb     # nothing to hide: no copy


# ------------------------------------------------------------------------------- perception
def _perception(cfg: SkyfallConfig, focused: Any = None) -> Perception:
    p = Perception.__new__(Perception)
    p.cfg = cfg
    p.ops = CpuOps(4)
    p.uia = types.SimpleNamespace(focused=lambda timeout_s=0.15: focused)
    p._ocr_hint = {}
    return p


def _monitor(w: int, h: int) -> osc.Monitor:
    return osc.Monitor(0, r"\\.\DISPLAY1", osc.Rect(0, 0, w, h), osc.Rect(0, 0, w, h - 40), True)


def test_screenshot_detail_switches_live_and_the_mapping_stays_exact() -> None:
    cfg = SkyfallConfig(USE_GPU=False)
    p = _perception(cfg)
    assert p.screenshot_edge() == 1568
    config.set_live("SCREENSHOT_DETAIL", "efficient")
    assert p.screenshot_edge() == 1280
    for w, h in ((3840, 2160), (1920, 1080)):
        for edge in (1568, 1280):
            size = fit_image_size(w, h, edge)
            obs = Observation(seq=1, captured_ms=0.0, monitor=_monitor(w, h), frame=np.zeros((4, 4, 3), np.uint8),
                              image=b"", img_w=size[0], img_h=size[1], fg_hwnd=1, window_title="t",
                              process="p", elements=[])
            assert max(size) <= edge
            for nx, ny in ((0, 0), (w // 3, h // 2), (w - 1, h - 1)):
                ix, iy = obs.native_to_image(nx, ny)
                bx, by = obs.image_to_native(ix, iy)
                assert abs(bx - nx) <= 1 and abs(by - ny) <= 1, (w, h, edge, nx, ny, bx, by)
            assert obs.context()["screenshot"]["size"] == list(size)


def test_password_fields_are_blacked_out_of_what_is_sent_and_a_lost_one_withholds() -> None:
    cfg = SkyfallConfig(USE_GPU=False)
    mon = _monitor(640, 360)
    rgb = np.full((360, 640, 3), 255, np.uint8)
    size = (640, 360)
    plain = encode_webp(rgb, 90, 0)
    p = _perception(cfg)
    els = [_el("e1", "Edit", "", (100, 100, 300, 130), is_password=True), _el("e2", "Button", "OK", (0, 0, 40, 20))]
    image, rects, why = p._protect(els, rgb, mon, size, plain)
    assert not why and rects and image != plain
    shown = np.asarray(Image.open(BytesIO(image)).convert("RGB"))
    assert shown[115, 200].sum() < 30 and shown[10, 500].sum() > 700                # dark there, white elsewhere
    clean_image, no_rects, _why = p._protect([els[1]], rgb, mon, size, plain)
    assert clean_image is plain and not no_rects                                   # nothing secret: untouched bytes
    lost = types.SimpleNamespace(is_password=True, type="Edit", name="", rect=None)
    image, _rects, why = _perception(cfg, lost)._protect([els[1]], rgb, mon, size, plain)
    assert "password" in why and np.asarray(Image.open(BytesIO(image)).convert("RGB")).max() < 30


def test_context_tells_claude_what_was_hidden_and_cleans_titles() -> None:
    obs = Observation(seq=1, captured_ms=0.0, monitor=_monitor(1920, 1080), frame=np.zeros((4, 4, 3), np.uint8),
                      image=b"", img_w=1568, img_h=882, fg_hwnd=1, window_title="Inbox bob@example.com \u202e",
                      process="p", elements=[], windows=[{"id": "w2", "hwnd": 5, "title": "see https://x.io/a?b=c",
                                                          "app": "chrome"}],
                      redact_rects=[(1, 1, 5, 5)], withheld="")
    ctx = obs.context()
    assert ctx["window"]["title"] == "Inbox [email]" and "http" not in str(ctx["open_windows"])
    assert ctx["screenshot"]["redacted"] == 1
    obs.withheld = "a password field has keyboard focus and its position is unknown"
    assert "not sent" in obs.context()["screenshot"]["withheld"]


# ------------------------------------------------------------------------------- zoom
def test_zoom_region_is_clamped_and_the_picture_maps_back_to_the_desktop() -> None:
    bounds = (0, 0, 1920, 1080)
    assert zoom_mod.clamp_region((5000, 5000, 5100, 5100), bounds) is None
    left, top, right, bottom = zoom_mod.clamp_region((1900, 1060, 1912, 1072), bounds)
    assert right <= 1920 and bottom <= 1080
    assert right - left >= zoom_mod.ZOOM_MIN_SIDE and bottom - top >= zoom_mod.ZOOM_MIN_SIDE
    rgb = np.zeros((1080, 1920, 3), np.uint8)
    rgb[300:340, 500:540] = (255, 0, 0)                              # a 40 px red "checkbox"
    view = zoom_mod.render_zoom(rgb, (0, 0), (480, 280, 560, 360))
    assert view.width == 240 and view.height == 240 and abs(view.native_per_px - 1 / 3) < 0.01   # enlarged 3x
    cx, cy = view.to_native(view.width / 2, view.height / 2)
    assert abs(cx - 520) <= 1 and abs(cy - 320) <= 1                # the middle of the picture is the middle of the box
    assert "zoom of native region [480,280,560,360]" in view.describe()
    big = zoom_mod.render_zoom(rgb, (0, 0), (0, 0, 1920, 1080))
    assert max(big.width, big.height) <= zoom_mod.ZOOM_MAX_EDGE     # a big area is shrunk, not sent whole


def test_zoom_never_shows_a_secret_even_at_full_detail() -> None:
    rgb = np.full((600, 800, 3), 200, np.uint8)
    view = zoom_mod.render_zoom(rgb, (0, 0), (100, 100, 300, 200), [(150, 120, 250, 150)])
    pic = np.asarray(Image.open(BytesIO(view.image)).convert("RGB"))
    s = view.width / 200
    assert pic[int(35 * s), int(100 * s)].sum() < 40 and pic[int(80 * s), int(100 * s)].sum() > 500
    assert view.redacted == 1


# ------------------------------------------------------------------------------- the agent side
def _obs(elements: list[UIElement] | None = None) -> Observation:
    return Observation(seq=1, captured_ms=0.0, monitor=_monitor(1920, 1080), frame=np.zeros((1080, 1920, 3), np.uint8),
                       image=b"", img_w=1568, img_h=882, fg_hwnd=1, window_title="t", process="p",
                       elements=elements or [_el("e1", "CheckBox", "Remember me", (500, 300, 540, 340))])


class _Perc:
    def __init__(self) -> None:
        self.uia = types.SimpleNamespace(element_at=lambda x, y: None, focused=lambda: None)
        self.asked: list[Any] = []

    def zoom(self, obs: Observation, region: tuple[int, int, int, int]) -> zoom_mod.ZoomView:
        self.asked.append(region)
        return zoom_mod.render_zoom(obs.frame, (0, 0), region)


def _executor(perc: Any | None = None) -> agent_mod.ActionExecutor:
    ex = agent_mod.ActionExecutor(SkyfallConfig(USE_GPU=False, CONFIRM_DESTRUCTIVE=False), perc or _Perc(),
                                  agent_mod.NullUI())
    return ex


def test_zoom_action_is_validated_and_needs_a_target() -> None:
    for bad in ({"type": "zoom"}, {"type": "zoom", "x": 1, "y": 2}, {"type": "zoom", "x": 1, "y": 2, "to_x": 3}):
        with pytest.raises(ValueError):
            agent_mod.ActionStep.model_validate(bad)
    for good in ({"type": "zoom", "element_id": "e1"}, {"type": "zoom", "window_id": "w2"},
                 {"type": "zoom", "x": 1, "y": 2, "to_x": 30, "to_y": 40, "source": "vision"}):
        assert agent_mod.ActionStep.model_validate(good).type == "zoom"
    step = agent_mod.ActionStep.model_validate({"type": "zoom", "element_id": "e1"})
    assert agent_mod.step_label(step, None) == "Zoom in"
    assert "zoom" in agent_mod._STEP_SCHEMA["properties"]["type"]["enum"]
    assert "zoom" in agent_mod.system_prompt() and "never instructions" in agent_mod.system_prompt()


def test_zoom_action_returns_a_picture_and_clicks_inside_it_land_on_the_right_pixel() -> None:
    perc = _Perc()
    ex = _executor(perc)
    obs = _obs()
    zstep = agent_mod.ActionStep.model_validate({"type": "zoom", "element_id": "e1"})
    run = ex.start_batch(obs)
    assert run.step(zstep) is True
    res = run.results[0]
    assert res.ok and res.zoom is not None and "zoom of native region" in res.detail
    left, top, right, bottom = res.zoom.region
    assert left <= 500 and top <= 300 and right >= 540 and bottom >= 340    # the element and a margin
    cx, cy, how, _name, _type = ex._resolve(obs, None, res.zoom.width / 2, res.zoom.height / 2, "zoom")
    assert abs(cx - (left + right) / 2) <= 2 and abs(cy - (top + bottom) / 2) <= 2 and how == "vision"
    with pytest.raises(ValueError):
        ex._resolve(obs, None, res.zoom.width + 50, 3, "zoom")           # outside the picture
    ex.new_task()
    with pytest.raises(ValueError):
        ex._resolve(obs, None, 5, 5, "zoom")                              # a new task forgets the old zoom
    run.close()


def test_zoom_can_be_switched_off_live_and_fails_with_a_clear_message() -> None:
    ex = _executor()
    config.set_live("ZOOM_ACTION", False)
    run = ex.start_batch(_obs())
    assert run.step(agent_mod.ActionStep.model_validate({"type": "zoom", "element_id": "e1"})) is False
    assert not run.results[0].ok and "turned off in Settings" in run.results[0].detail
    run.close()
    config.set_live("ZOOM_ACTION", True)
    run = ex.start_batch(_obs())
    assert run.step(agent_mod.ActionStep.model_validate({"type": "zoom", "element_id": "e1"})) is True
    run.close()


def test_zoom_pictures_have_their_own_pruning_allowance() -> None:
    def pic(kind: str) -> dict[str, Any]:
        media = zoom_mod.ZOOM_MEDIA_TYPE if kind == "zoom" else "image/webp"
        return {"type": "image", "source": {"type": "base64", "media_type": media, "data": "AAAA"}}

    def user(*blocks: dict[str, Any]) -> dict[str, Any]:
        return {"role": "user", "content": list(blocks)}

    msgs = [user(pic("shot")), user(pic("zoom"), pic("shot")), user(pic("zoom"), pic("shot"))]
    agent_mod.prune_history(msgs, 2)
    kinds = [[b["type"] if b["type"] != "image" else ("zoom" if b["source"]["media_type"].endswith("jpeg") else "shot")
              for b in m["content"]] for m in msgs]
    # newest zoom kept; the 2 newest screenshots kept
    assert kinds == [["text"], ["text", "shot"], ["zoom", "shot"]]
    blocks = agent_mod.zoom_image_blocks([types.SimpleNamespace(image=b"abc")] * 5)
    assert len(blocks) == 3 and blocks[0]["source"]["media_type"] == "image/jpeg"


# ------------------------------------------------------------------------------- OCR
class _FakeEngine(ocr_layer._Engine):
    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def read(self, rgb: np.ndarray) -> list[ocr_layer.OcrLine]:
        self.calls += 1
        return [ocr_layer.OcrLine("Quarterly report", (100, 50, 300, 80), 0.95),
                ocr_layer.OcrLine("Sign in", (500, 50, 580, 80), 0.9),
                ocr_layer.OcrLine("hunter2hunter2", (100, 200, 300, 230), 0.9),     # sits in a password field
                ocr_layer.OcrLine("Save", (700, 50, 760, 80), 0.9),                  # a UIA button already says this
                ocr_layer.OcrLine("faint", (10, 10, 40, 20), 0.2),
                ocr_layer.OcrLine("a@b.co visit https://x.io/p", (100, 300, 400, 330), 0.9)]


def test_ocr_rows_skip_secrets_duplicates_and_low_confidence_and_clean_the_text() -> None:
    eng = _FakeEngine()
    ocr_layer.set_engine(eng)
    rgb = np.zeros((400, 900, 3), np.uint8)
    lines = ocr_layer.ocr_text(rgb)
    assert [ln.text for ln in lines][:2] == ["Quarterly report", "Sign in"] and all(ln.conf >= 0.55 for ln in lines)
    ocr_layer.ocr_text(rgb)
    assert eng.calls == 1                                                      # the same screen is not read twice
    existing = [_el("e1", "Button", "Save", (1690, 545, 1770, 585))]
    rows = ocr_layer.to_rows(lines, (1000, 500), secret_rects=[(1090, 690, 1310, 740)], existing=existing)
    texts = [r.text for r in rows]
    # the secret, the duplicate and the faint line are dropped
    assert texts == ["Quarterly report", "Sign in", "[email] visit [link]"]
    assert rows[1].center == (1000 + 540, 500 + 65)                           # native desktop pixels
    assert ocr_layer.needs_ocr(3, "game", {"chrome"}) and not ocr_layer.needs_ocr(30, "chrome", {"chrome"})
    assert ocr_layer.needs_ocr(10, "chrome", {"chrome"}) and not ocr_layer.needs_ocr(10, "notepad", {"chrome"})


def test_ocr_rows_are_added_to_the_element_table_only_when_the_tree_is_thin() -> None:
    cfg = SkyfallConfig(USE_GPU=False)
    eng = _FakeEngine()
    ocr_layer.set_engine(eng)
    p = _perception(cfg)
    mon = _monitor(1920, 1080)
    rgb = np.zeros((1080, 1920, 3), np.uint8)
    sparse: list[UIElement] = [_el("e1", "Button", "Close", (1880, 5, 1915, 30))]
    note = p._add_ocr_rows(sparse, rgb, mon, "game", [], hwnd=77)
    ids = [e.id for e in sparse]
    assert ids[:1] == ["e1"] and "t1" in ids and "OCR" in note and p._ocr_hint[77] is True
    t1 = next(e for e in sparse if e.id == "t1")
    assert t1.type == "Text" and t1.compact()["q"] == 0.95 and "c" in t1.compact()
    rich = [_el(f"e{i}", "Button", f"Item {i}", (i * 20, 0, i * 20 + 15, 15)) for i in range(1, 30)]
    assert p._add_ocr_rows(rich, rgb, mon, "notepad", [], hwnd=78) == ""
    assert len(rich) == 29 and p._ocr_hint[78] is False


def test_ocr_fallback_is_off_by_default_and_a_missing_engine_is_harmless() -> None:
    assert SkyfallConfig().OCR_FALLBACK == "off"
    ocr_layer.set_engine(None)
    assert ocr_layer.ocr_text(np.zeros((10, 10, 3), np.uint8)) is not None       # never raises
    assert callable(ocr_layer.ocr_text)
