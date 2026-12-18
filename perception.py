"""Perception: DXGI ring-buffer capture, motion settlement, GPU/CPU resize + WebP,
and a bounded Windows UI Automation tree walk.

Pipeline for one observation (all in native, physical virtual-desktop pixels)::

    FrameGrabber (thread, dxcam -> mss fallback, 30 FPS while a task or voice command runs; off when idle)
        │  ring buffer of CapturedFrame(seq, t_ms, rgb, monitor)
        ▼
    wait_for_settle()   MAE on strided frames every 20 ms (CUDA or NumPy int16)
        ▼
    downscale + WebP    F.interpolate(antialias) on CUDA, or Pillow reduce+bilinear
        ║ (in parallel)
    UiaWalker           one COM thread, FindAllBuildCache per BFS level,
                        depth <= 7, <= 75 interactive elements, ~30 ms budget

The screenshot size is chosen so that Claude never resizes it server-side
(see :func:`fit_image_size`), so image pixel (x, y) maps back to native space
with a single scale factor per axis and no hidden rounding.
"""

from __future__ import annotations

import base64
import collections
import io
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

import ocr_layer
import os_control as osc
import redact
import settle as settle_mod
import zoom as zoom_mod
from config import SkyfallConfig, flag
from marks_api import RECT_UNKNOWN
from telemetry import Stopwatch, now_ms

log = logging.getLogger("skyfall.perception")

# Claude 4.7-and-later models (Haiku 5.5 / Sonnet 5.5 included) use the high-res
# vision tier: 2576 px long edge, 4784 visual tokens of 28x28 px.
VISION_MAX_EDGE = 2576
VISION_MAX_TOKENS = 4784
VISION_PATCH = 28
EFFICIENT_LONG_EDGE = 1280      # "Efficient" screenshot detail: fewer image tokens; zoom shows small things


# =============================================================================
# Image sizing
# =============================================================================
def _fits(w: int, h: int, max_edge: int, max_tokens: int) -> bool:
    return (math.ceil(w / VISION_PATCH) * VISION_PATCH <= max_edge
            and math.ceil(h / VISION_PATCH) * VISION_PATCH <= max_edge
            and math.ceil(w / VISION_PATCH) * math.ceil(h / VISION_PATCH) <= max_tokens)


def api_resized_size(width: int, height: int, max_edge: int = VISION_MAX_EDGE,
                     max_tokens: int = VISION_MAX_TOKENS) -> tuple[int, int]:
    """The size the API would resize an image to (mirrors the documented algorithm)."""
    if _fits(width, height, max_edge, max_tokens):
        return width, height
    if height > width:
        h, w = api_resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _fits(mid, max(round(mid / aspect), 1), max_edge, max_tokens):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def fit_image_size(width: int, height: int, target_long_edge: int) -> tuple[int, int]:
    """Downscale to ``target_long_edge`` (never upscale), then make sure the result
    is something the API passes through untouched."""
    scale = min(1.0, target_long_edge / max(width, height))
    w = max(1, round(width * scale))
    h = max(1, round(height * scale))
    return api_resized_size(w, h)


# =============================================================================
# Compute backends (identical contracts)
# =============================================================================
class CpuOps:
    name = "cpu"

    def __init__(self, stride: int) -> None:
        self.stride = stride

    def diff(self, a: np.ndarray, b: np.ndarray) -> float:
        """Mean absolute error on a strided view; int16 avoids uint8 wrap-around."""
        if a.shape != b.shape:
            return 255.0
        s = self.stride
        return float(np.abs(a[::s, ::s].astype(np.int16) - b[::s, ::s].astype(np.int16)).mean())

    def downscale(self, frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        w, h = size
        if frame.shape[1] == w and frame.shape[0] == h:
            return frame
        img = Image.fromarray(frame)
        # reducing_gap: integer box-reduce first (cheap, anti-aliased), then bilinear.
        return np.asarray(img.resize((w, h), Image.Resampling.BILINEAR, reducing_gap=2.0))


class TorchOps:
    """CUDA path: pinned-memory async upload, strided MAE and antialiased resize on GPU."""

    name = "cuda"

    def __init__(self, device: str, stride: int) -> None:
        import torch  # noqa: PLC0415 - optional dependency
        import torch.nn.functional as F  # noqa: N812, PLC0415

        self.torch = torch
        self.F = F
        self.device = torch.device(device)
        self.stride = stride
        self._pinned: dict[tuple[int, ...], Any] = {}
        self._lock = threading.Lock()
        # Warm up kernels so the first real frame doesn't pay JIT / cuDNN setup.
        dummy = np.zeros((216, 384, 3), dtype=np.uint8)
        self.diff(dummy, dummy)
        self.downscale(dummy, (192, 108))

    def trim(self) -> None:
        """Give cached GPU and pinned memory back (game mode)."""
        with self._lock:
            self._pinned.clear()
            self.torch.cuda.empty_cache()

    def _upload(self, arr: np.ndarray):  # noqa: ANN202 - torch.Tensor
        torch = self.torch
        arr = np.ascontiguousarray(arr)
        key = arr.shape
        pinned = self._pinned.get(key)
        if pinned is None:
            if len(self._pinned) > 6:
                self._pinned.clear()
            pinned = torch.empty(key, dtype=torch.uint8, pin_memory=True)
            self._pinned[key] = pinned
        pinned.numpy()[...] = arr
        gpu = torch.empty(key, dtype=torch.uint8, device=self.device)
        gpu.copy_(pinned, non_blocking=True)
        return gpu

    def diff(self, a: np.ndarray, b: np.ndarray) -> float:
        if a.shape != b.shape:
            return 255.0
        s = self.stride
        with self._lock, self.torch.inference_mode():
            ga = self._upload(a[::s, ::s])
            gb = self._upload(b[::s, ::s])
            return float((ga.float() - gb.float()).abs_().mean().item())

    def downscale(self, frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        w, h = size
        if frame.shape[1] == w and frame.shape[0] == h:
            return frame
        with self._lock, self.torch.inference_mode():
            g = self._upload(frame)
            x = g.permute(2, 0, 1).unsqueeze(0).float()
            y = self.F.interpolate(x, size=(h, w), mode="bilinear", antialias=True, align_corners=False)
            out = y.clamp_(0, 255).round_().to(self.torch.uint8).squeeze(0).permute(1, 2, 0).contiguous()
            return out.cpu().numpy()


def make_ops(cfg: SkyfallConfig) -> CpuOps | TorchOps:
    if cfg.USE_GPU:
        try:
            return TorchOps(cfg.CUDA_DEVICE, cfg.GPU_DIFF_STRIDE)
        except Exception as exc:  # noqa: BLE001 - fall back with identical API
            log.warning("CUDA vision ops unavailable (%s) - using NumPy/Pillow.", exc)
    return CpuOps(cfg.CPU_DIFF_STRIDE)


def encode_webp(rgb: np.ndarray, quality: int, method: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "WEBP", quality=quality, method=method)
    return buf.getvalue()


# =============================================================================
# Frame capture
# =============================================================================
@dataclass
class CapturedFrame:
    seq: int
    t_ms: float
    rgb: np.ndarray
    monitor: osc.Monitor
    backend: str


IDLE_RELEASE_S = 10.0   # release DXGI duplication after this long without a task


class FrameGrabber:
    """Background capture thread with a small ring buffer.

    dxcam (DXGI Desktop Duplication) is primary. DXGI throws ACCESS_LOST /
    INVALID_CALL while the secure desktop (UAC, Ctrl+Alt+Del) is up or after a
    mode change; on any failure we drop to mss (GDI BitBlt) and retry DXGI every
    second, keeping the last good frame available the whole time.
    """

    def __init__(self, cfg: SkyfallConfig) -> None:
        self.cfg = cfg
        self._buf: collections.deque[CapturedFrame] = collections.deque(maxlen=8)
        self._cond = threading.Condition()
        self._seq = 0
        self._monitor: osc.Monitor | None = None
        self._monitor_lock = threading.Lock()
        self._active_refs = 0
        self._active_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cameras: dict[str, Any] = {}       # monitor device name -> DXCamera
        self._dx_failed_until = 0.0
        self._dx_available = True
        self._wake = threading.Event()
        self._need_fresh = False      # just woke from idle: publish a current frame even if nothing moved
        self.backend = "none"

    # ---------------------------------------------------------------- control
    def start(self) -> None:
        mons = osc.list_monitors()
        primary = next((m for m in mons if m.primary), mons[0])
        self.set_monitor(primary)
        self._thread = threading.Thread(target=self._run, name="frame-grabber", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        for cam in self._cameras.values():
            try:
                cam.release()
            except Exception:  # noqa: BLE001
                pass
        self._cameras.clear()

    def set_monitor(self, monitor: osc.Monitor) -> None:
        with self._monitor_lock:
            self._monitor = monitor

    def acquire_active(self) -> None:
        with self._active_lock:
            if self._active_refs == 0 and self.cfg.CAPTURE_IDLE_FPS == 0:
                # Frames left over from the last task may be minutes old: never serve them.
                with self._cond:
                    self._buf.clear()
                self._need_fresh = True
            self._active_refs += 1
        self._wake.set()

    def release_active(self) -> None:
        with self._active_lock:
            self._active_refs = max(0, self._active_refs - 1)

    @property
    def active(self) -> bool:
        return self._active_refs > 0

    # ------------------------------------------------------------- buffer API
    def latest(self) -> CapturedFrame | None:
        with self._cond:
            return self._buf[-1] if self._buf else None

    def latest_for(self, monitor: osc.Monitor, timeout_s: float = 0.4) -> CapturedFrame | None:
        """Newest frame of ``monitor``; waits briefly right after a monitor switch."""
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while True:
                for f in reversed(self._buf):
                    if f.monitor.rect == monitor.rect:
                        return f
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)

    def grab_now(self, monitor: osc.Monitor) -> CapturedFrame | None:
        """One-off GDI screenshot on the calling thread: the fallback when the capture loop has nothing."""
        try:
            import mss  # noqa: PLC0415

            r = monitor.rect
            with mss.mss() as m:
                shot = m.grab({"left": r.left, "top": r.top, "width": r.width, "height": r.height})
            bgra = np.frombuffer(shot.raw, dtype=np.uint8).reshape(shot.height, shot.width, 4)
            self._push(np.ascontiguousarray(bgra[:, :, 2::-1]), monitor, "mss")
        except Exception as exc:  # noqa: BLE001 - secure desktop, monitor gone
            log.warning("fallback screenshot failed: %s", exc)
            return None
        return self.latest_for(monitor, 0.0)

    # ------------------------------------------------------------------ loop
    def _push(self, rgb: np.ndarray, monitor: osc.Monitor, backend: str) -> None:
        with self._cond:
            self._seq += 1
            self._buf.append(CapturedFrame(self._seq, now_ms(), rgb, monitor, backend))
            self._cond.notify_all()

    def _camera_for(self, monitor: osc.Monitor):  # noqa: ANN202 - dxcam.DXCamera
        cam = self._cameras.get(monitor.device)
        if cam is not None and not getattr(cam, "is_released", False):
            return cam
        import dxcam  # noqa: PLC0415 - Windows-only

        for device_idx in range(4):
            for output_idx in range(8):
                try:
                    candidate = dxcam.create(device_idx=device_idx, output_idx=output_idx,
                                             output_color="RGB", processor_backend="numpy")
                except (IndexError, RuntimeError):
                    break
                except Exception:  # noqa: BLE001 - unknown dxcam failure for this output
                    continue
                name = getattr(getattr(candidate, "_output", None), "devicename", "")
                if name:
                    self._cameras[name] = candidate
                if name == monitor.device or (
                        not name and (candidate.width, candidate.height) == (monitor.rect.width,
                                                                              monitor.rect.height)):
                    self._cameras[monitor.device] = candidate
                    return candidate
            else:
                continue
        raise RuntimeError(f"no DXGI output matches monitor {monitor.device}")

    def _release_camera(self, monitor: osc.Monitor) -> None:
        cam = self._cameras.pop(monitor.device, None)
        if cam is not None:
            try:
                cam.release()
            except Exception:  # noqa: BLE001
                pass

    def _run(self) -> None:
        mss_inst = None
        last_frame_for: dict[str, np.ndarray] = {}
        idle_since: float | None = None
        while not self._stop.is_set():
            # Sample once. The last active reference can disappear mid-iteration.
            fps = self.cfg.CAPTURE_FPS if self.active else self.cfg.CAPTURE_IDLE_FPS
            if not fps:
                # Idle: capture nothing, and after a while hand the desktop-duplication
                # handles back so full-screen games keep their fast presentation path.
                now = time.monotonic()
                idle_since = idle_since or now
                if (self._cameras or mss_inst is not None) and now - idle_since > IDLE_RELEASE_S:
                    for cam in self._cameras.values():
                        try:
                            cam.release()
                        except Exception:  # noqa: BLE001
                            pass
                    self._cameras.clear()
                    mss_inst = None
                    last_frame_for.clear()
                self._wake.wait(0.5)
                self._wake.clear()
                continue
            idle_since = None
            tick = time.perf_counter()
            with self._monitor_lock:
                monitor = self._monitor
            period = 1.0 / fps
            if monitor is None:
                time.sleep(period)
                continue

            frame: np.ndarray | None = None
            backend = "dxgi"
            use_dx = self._dx_available and time.monotonic() >= self._dx_failed_until
            if use_dx:
                try:
                    cam = self._camera_for(monitor)
                    frame = cam.grab(copy=True, new_frame_only=True)
                    if frame is None and monitor.device not in last_frame_for:
                        frame = cam.grab(copy=True, new_frame_only=False)
                except ImportError:
                    log.warning("dxcam not installed - using mss capture")
                    self._dx_available = False
                except Exception as exc:  # noqa: BLE001 - DXGI transient (UAC, mode change)
                    log.debug("DXGI capture failed (%s); falling back to mss for 1s", exc)
                    self._release_camera(monitor)
                    self._dx_failed_until = time.monotonic() + 1.0
                    use_dx = False
            if not use_dx:
                backend = "mss"
                try:
                    if mss_inst is None:
                        import mss  # noqa: PLC0415

                        mss_inst = mss.mss()
                    r = monitor.rect
                    shot = mss_inst.grab({"left": r.left, "top": r.top, "width": r.width, "height": r.height})
                    bgra = np.frombuffer(shot.raw, dtype=np.uint8).reshape(shot.height, shot.width, 4)
                    frame = np.ascontiguousarray(bgra[:, :, 2::-1])
                    prev = last_frame_for.get(monitor.device)
                    if prev is not None and prev.shape == frame.shape and np.array_equal(
                            prev[::16, ::16], frame[::16, ::16]):
                        frame = None  # unchanged - behave like DXGI (no new frame)
                except Exception as exc:  # noqa: BLE001 - secure desktop blocks GDI too
                    log.debug("mss capture failed: %s", exc)
                    mss_inst = None
                    frame = None

            if frame is None and self._need_fresh:
                # DXGI (and the mss check) say nothing changed since our last grab of this
                # monitor, so that frame is still exactly what is on screen: publish it.
                frame = last_frame_for.get(monitor.device)
                if frame is None and backend == "dxgi" and use_dx:
                    try:
                        frame = self._camera_for(monitor).grab(copy=True, new_frame_only=False)
                    except Exception:  # noqa: BLE001 - next loop retries
                        frame = None
            if frame is not None:
                self._need_fresh = False
                last_frame_for[monitor.device] = frame
                self.backend = backend
                self._push(frame, monitor, backend)

            elapsed = time.perf_counter() - tick
            if period > elapsed:
                self._stop.wait(period - elapsed)


# =============================================================================
# UI Automation
# =============================================================================
UIA_BoundingRectanglePropertyId = 30001
UIA_ControlTypePropertyId = 30003
UIA_NamePropertyId = 30005
UIA_HasKeyboardFocusPropertyId = 30008
UIA_IsEnabledPropertyId = 30010
UIA_AutomationIdPropertyId = 30011
UIA_IsPasswordPropertyId = 30019
UIA_IsOffscreenPropertyId = 30022
TreeScope_Element = 1
TreeScope_Children = 2
CLSCTX_INPROC_SERVER = 1

CONTROL_TYPES = {
    50000: "Button", 50001: "Calendar", 50002: "CheckBox", 50003: "ComboBox", 50004: "Edit",
    50005: "Hyperlink", 50006: "Image", 50007: "ListItem", 50008: "List", 50009: "Menu",
    50010: "MenuBar", 50011: "MenuItem", 50012: "ProgressBar", 50013: "RadioButton",
    50014: "ScrollBar", 50015: "Slider", 50016: "Spinner", 50017: "StatusBar", 50018: "Tab",
    50019: "TabItem", 50020: "Text", 50021: "ToolBar", 50022: "ToolTip", 50023: "Tree",
    50024: "TreeItem", 50025: "Custom", 50026: "Group", 50027: "Thumb", 50028: "DataGrid",
    50029: "DataItem", 50030: "Document", 50031: "SplitButton", 50032: "Window", 50033: "Pane",
    50034: "Header", 50035: "HeaderItem", 50036: "Table", 50037: "TitleBar", 50038: "Separator",
    50039: "SemanticZoom", 50040: "AppBar",
}
INTERACTIVE_TYPES = {50000, 50002, 50003, 50004, 50005, 50007, 50011, 50013, 50015, 50019,
                     50024, 50031, 50035}
# Leaves we never descend into (their children are rarely separately actionable).
NO_DESCEND_TYPES = {50000, 50002, 50004, 50005, 50013, 50015, 50020, 50006, 50012, 50014,
                    50022, 50027, 50031, 50038}


@dataclass
class UIElement:
    id: str
    type: str
    name: str
    rect: osc.Rect
    is_password: bool = False
    focused: bool = False
    automation_id: str = ""
    conf: float | None = None       # OCR rows only: how sure the reader is (0..1)

    @property
    def center(self) -> tuple[int, int]:
        return self.rect.center

    def compact(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "t": self.type, "n": self.name, "c": list(self.center)}
        if self.conf is not None:
            d["q"] = round(self.conf, 2)
        if self.is_password:
            d["pw"] = True
        if self.focused:
            d["focus"] = True
        return d


@dataclass
class HitInfo:
    type: str = ""
    name: str = ""
    is_password: bool = False
    value: str | None = None        # the text in it (ValuePattern); only read for the focused element
    rect: tuple[int, int, int, int] | None = None   # left, top, right, bottom (physical px), for marks


_OCR_ID = re.compile(r"t\d+")


def is_ocr_row_id(element_id: str) -> bool:
    """"t1", "t12": a text row read by OCR (see Perception._add_ocr_rows), not a UI Automation control."""
    return bool(_OCR_ID.fullmatch(element_id or ""))


@dataclass(frozen=True)
class ElementState:
    """What a control looks like right now (UI Automation), to compare with what Claude was shown."""
    rect: tuple[int, int, int, int]          # physical px
    name: str
    enabled: bool = True


@dataclass(frozen=True)
class PatternResult:
    """The outcome of acting on a control through Windows' own accessibility actions."""
    ok: bool                 # it worked (and, where it can be read back, the read-back agrees)
    detail: str = ""
    uncertain: bool = False  # it may have happened (a timeout): never follow with a mouse click


# UI Automation pattern ids and the properties that say a control supports them.
_PATTERN_ID = {"invoke": 10000, "selitem": 10010, "expand": 10005, "toggle": 10015, "value": 10002}
_PATTERN_AVAILABLE = {"invoke": 30031, "selitem": 30036, "expand": 30028, "toggle": 30041, "value": 30043}
_PATTERN_IFACE = {"invoke": "IUIAutomationInvokePattern", "selitem": "IUIAutomationSelectionItemPattern",
                  "expand": "IUIAutomationExpandCollapsePattern", "toggle": "IUIAutomationTogglePattern",
                  "value": "IUIAutomationValuePattern"}
# Which pattern(s) a click on this kind of control can use instead of the mouse, in order of preference.
CLICK_PATTERNS: dict[str, tuple[str, ...]] = {
    "Button": ("invoke",), "SplitButton": ("invoke",), "MenuItem": ("invoke",), "Hyperlink": ("invoke",),
    "CheckBox": ("toggle",), "RadioButton": ("selitem", "invoke"), "TabItem": ("selitem",),
    "ListItem": ("selitem",), "ComboBox": ("expand",),
}

BROWSERS = {"chrome", "msedge", "firefox", "brave", "opera", "vivaldi", "arc", "chromium", "librewolf", "waterfox"}
ADDRESS_BAR_NAMES = ("Address and search bar", "Search with Google or enter address", "Search or enter address",
                     "Address field", "Search or enter web address")
UIA_ValueValuePropertyId = 30045
UIA_TextPatternId = 10014
UIA_DocumentControlTypeId = 50030
UIA_TextControlTypeId = 50020
TreeScope_Descendants = 4
_SECRET_PARAMS = re.compile(r"(?i)^(?:.*token.*|.*secret.*|.*password.*|.*passwd.*|key|api_?key|auth.*|session.*|sig|"
                            r"signature|code|state|access_?token|id_?token|otp|pin)$")


def clean_url(url: str, limit: int = 200) -> str:
    """The address as shown, minus anything secret-looking in its query (tokens, keys, codes)."""
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit  # noqa: PLC0415

    url = url.strip()
    try:
        parts = urlsplit(url if "://" in url else f"https://{url}")
        query = [(k, "hidden" if _SECRET_PARAMS.match(k) else v)
                 for k, v in parse_qsl(parts.query, keep_blank_values=True)]
        url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))
    except ValueError:
        pass
    return url[:limit]


def _is_password(el) -> bool:  # noqa: ANN001 - IUIAutomationElement
    try:
        return bool(el.CurrentIsPassword)
    except Exception:  # noqa: BLE001
        return False


class UiaWalker:
    """All COM work happens on one dedicated MTA thread (COM objects are thread-bound)."""

    def __init__(self, cfg: SkyfallConfig) -> None:
        self.cfg = cfg
        self._uia = None
        self._mod = None
        self._cache = None
        self._cond_children = None
        self._init_error: str | None = None
        self._busy = threading.Event()
        # The latest walk's elements ("e12" -> COM element), so a mark can follow an element as it moves;
        # pinned ones ("e12#3") outlive later walks until evicted (a persistent mark keeps its element).
        self._walk_map: dict[str, Any] = {}
        self._pins: collections.OrderedDict[str, Any] = collections.OrderedDict()
        self._rect_future: Future | None = None
        self._pin_seq = 0
        self._doc_cache: tuple[tuple[Any, ...], str] | None = None   # (hwnd, title, signature) -> page text
        self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="uia",
                                        initializer=self._init_com)

    def _init_com(self) -> None:
        try:
            import comtypes  # noqa: PLC0415
            import comtypes.client  # noqa: PLC0415

            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
            comtypes.client.GetModule("UIAutomationCore.dll")
            from comtypes.gen import UIAutomationClient as UIA  # noqa: N814, PLC0415  # noqa: PLC0415

            self._mod = UIA
            try:
                uia = comtypes.client.CreateObject(UIA.CUIAutomation8, interface=UIA.IUIAutomation2,
                                                   clsctx=CLSCTX_INPROC_SERVER)
                # Bound how long a hung target app can stall a call.
                uia.ConnectionTimeout = 1000
                uia.TransactionTimeout = max(100, self.cfg.UIA_HARD_TIMEOUT_MS)
            except Exception:  # noqa: BLE001 - Windows < 8 has no CUIAutomation8
                uia = comtypes.client.CreateObject(UIA.CUIAutomation, interface=UIA.IUIAutomation,
                                                   clsctx=CLSCTX_INPROC_SERVER)
            cache = uia.CreateCacheRequest()
            for pid in (UIA_NamePropertyId, UIA_ControlTypePropertyId, UIA_BoundingRectanglePropertyId,
                        UIA_IsEnabledPropertyId, UIA_IsPasswordPropertyId, UIA_HasKeyboardFocusPropertyId,
                        UIA_AutomationIdPropertyId, UIA_IsOffscreenPropertyId):
                cache.AddProperty(pid)
            cache.TreeScope = TreeScope_Element
            self._cond_children = uia.CreateAndCondition(
                uia.ControlViewCondition,
                uia.CreatePropertyCondition(UIA_IsOffscreenPropertyId, False))
            self._cache = cache
            self._uia = uia
        except Exception as exc:  # noqa: BLE001 - UIA is optional; vision still works
            self._init_error = str(exc)
            log.warning("UI Automation unavailable (%s) - vision-only grounding.", exc)

    # ---------------------------------------------------------- public API
    def walk_async(self, hwnd: int, monitor: osc.Monitor) -> Future | None:
        if self._busy.is_set():
            return None  # a previous walk is stuck on a hung app; don't queue behind it
        return self._exec.submit(self._walk, hwnd, monitor)

    def browser_url_async(self, hwnd: int) -> Future | None:
        """The address bar of the browser window ``hwnd`` (runs after any walk on the UIA thread)."""
        if self._busy.is_set():
            return None
        return self._exec.submit(self._browser_url, hwnd)

    DOC_TEXT_LIMIT = 8000

    def document_text_async(self, hwnd: int, signature: Any = None, limit: int = DOC_TEXT_LIMIT,
                            budget_s: float = 0.25) -> Future | None:
        """The page / document text visible in window ``hwnd`` (see ``_document_text``). The answer is
        remembered for the same window, title and ``signature`` (a cheap hash of the frame), so a screen that
        has not changed is not read twice. None when the UIA thread is busy with a hung app."""
        if self._busy.is_set():
            return None
        try:
            return self._exec.submit(self._document_text, hwnd, signature, limit, budget_s)
        except RuntimeError:
            return None

    def document_text(self, hwnd: int, limit: int = DOC_TEXT_LIMIT, budget_s: float = 0.25,
                      signature: Any = None) -> str:
        """Blocking form of ``document_text_async``: '' if nothing could be read in time. Never raises."""
        fut = self.document_text_async(hwnd, signature, limit, budget_s)
        if fut is None:
            return ""
        try:
            return fut.result(timeout=budget_s + 0.1) or ""
        except Exception:  # noqa: BLE001 - slow or hung app: no text this time
            return ""

    def element_at(self, x: int, y: int, timeout_s: float = 0.15) -> HitInfo | None:
        try:
            return self._exec.submit(self._hit_test, x, y).result(timeout=timeout_s)
        except (FutureTimeout, RuntimeError):
            return None

    MAX_PINS = 16

    def pin_element(self, element_id: str) -> str:
        """Keep the latest walk's ``element_id`` for later rect look-ups; -> its pin key ("e12#3"),
        or "" if it is not in the latest walk."""
        el = self._walk_map.get(element_id)
        if el is None:
            return ""
        self._pin_seq += 1
        key = f"{element_id}#{self._pin_seq}"
        self._pins[key] = el
        while len(self._pins) > self.MAX_PINS:
            self._pins.popitem(last=False)
        return key

    def unpin(self, key: str) -> None:
        self._pins.pop(key, None)

    def element_rect(self, key: str, timeout_s: float = 0.12) -> tuple[int, int, int, int] | str | None:
        """Where an element is now (physical px): a pin key, or an id from the latest walk.
        None if it is gone or offscreen; RECT_UNKNOWN if the lookup couldn't run or finish in time."""
        el = self._pins.get(key) if "#" in key else self._walk_map.get(key)
        if el is None:
            return None
        # Never queue behind Skyfall's own screen reads, and never more than one lookup at a time: a
        # backlog here would delay focused() / element_at(), which the typing checks rely on.
        if self._busy.is_set():
            return RECT_UNKNOWN
        pending = self._rect_future
        if pending is not None and not pending.done():
            return RECT_UNKNOWN
        try:
            self._rect_future = fut = self._exec.submit(self._rect_of, el)
            return fut.result(timeout=timeout_s)
        except (FutureTimeout, RuntimeError):
            return RECT_UNKNOWN              # slow (a busy or hung app): keep the mark where it was

    def focused(self, timeout_s: float = 0.15) -> HitInfo | None:
        try:
            return self._exec.submit(self._focused).result(timeout=timeout_s)
        except (FutureTimeout, RuntimeError):
            return None

    def element_state(self, element_id: str, timeout_s: float = 0.12) -> ElementState | str | None:
        """How a control of the latest look is now: its rectangle and name. None if it is gone or
        offscreen; RECT_UNKNOWN if the lookup could not run or finish in time (then nothing is known).
        Used just before acting, to notice that the screen moved on since Claude's screenshot."""
        el = self._walk_map.get(element_id)
        if el is None:
            return RECT_UNKNOWN if is_ocr_row_id(element_id) else None     # OCR rows are not UIA controls
        if self._busy.is_set():
            return RECT_UNKNOWN
        pending = self._rect_future
        if pending is not None and not pending.done():
            return RECT_UNKNOWN
        try:
            self._rect_future = fut = self._exec.submit(self._state_of, el)
            return fut.result(timeout=timeout_s)
        except (FutureTimeout, RuntimeError):
            return RECT_UNKNOWN

    def act_pattern(self, element_id: str, kind: str, timeout_s: float = 1.5) -> PatternResult:
        """Press / toggle / select / expand a control of the latest look through its UI Automation pattern.
        Runs on the UIA thread, with a time limit: a modal dialog can leave Invoke hanging."""
        el = self._walk_map.get(element_id)
        if el is None or self._uia is None:
            return PatternResult(False, "no such control")
        try:
            return self._exec.submit(self._pattern_job, el, kind).result(timeout=timeout_s)
        except FutureTimeout:
            return PatternResult(True, f"{kind} sent, no answer yet (a dialog may have opened)", uncertain=True)
        except RuntimeError:
            return PatternResult(False, "UI Automation is shut down")

    def set_focused_value(self, text: str, timeout_s: float = 1.0) -> PatternResult:
        """Put ``text`` into the focused, empty, plain text box through its Value pattern, and read it back."""
        if self._uia is None:
            return PatternResult(False, "UI Automation unavailable")
        try:
            return self._exec.submit(self._set_value_job, text).result(timeout=timeout_s)
        except FutureTimeout:
            return PatternResult(True, "text sent, no answer yet", uncertain=True)
        except RuntimeError:
            return PatternResult(False, "UI Automation is shut down")

    def shutdown(self) -> None:
        self._exec.shutdown(wait=False, cancel_futures=True)

    # -------------------------------------------------------- COM-thread code
    def _info(self, el) -> HitInfo:  # noqa: ANN001 - IUIAutomationElement
        rect = None
        try:
            r = el.CachedBoundingRectangle
            if int(r.right) - int(r.left) > 1 and int(r.bottom) - int(r.top) > 1:
                rect = (int(r.left), int(r.top), int(r.right), int(r.bottom))
        except Exception:  # noqa: BLE001
            pass
        return HitInfo(type=CONTROL_TYPES.get(int(el.CachedControlType), "Unknown"),
                       name=(el.CachedName or "")[: self.cfg.UIA_NAME_MAX_CHARS],
                       is_password=bool(el.CachedIsPassword), rect=rect)

    def _state_of(self, el) -> ElementState | None:  # noqa: ANN001 - IUIAutomationElement
        rect = self._rect_of(el)
        if rect is None:
            return None
        try:
            name = (el.CurrentName or "")[: self.cfg.UIA_NAME_MAX_CHARS]
            enabled = bool(el.CurrentIsEnabled)
        except Exception:  # noqa: BLE001
            name, enabled = "", True
        return ElementState(rect, name, enabled)

    def _pattern(self, el, kind: str):  # noqa: ANN001, ANN202 - the pattern object, or None
        """The control's pattern of this kind if it supports it (checked first: no exceptions as flow control)."""
        try:
            if not bool(el.GetCurrentPropertyValue(_PATTERN_AVAILABLE[kind])):
                return None
            raw = el.GetCurrentPattern(_PATTERN_ID[kind])
            return raw.QueryInterface(getattr(self._mod, _PATTERN_IFACE[kind]))
        except Exception:  # noqa: BLE001
            return None

    def _pattern_job(self, el, kind: str) -> PatternResult:  # noqa: ANN001
        try:
            if bool(el.CurrentIsPassword):
                return PatternResult(False, "secure field")           # never through patterns
            if not bool(el.CurrentIsEnabled):
                return PatternResult(False, "disabled")
        except Exception:  # noqa: BLE001
            return PatternResult(False, "control not readable")
        pattern = self._pattern(el, kind)
        if pattern is None:
            return PatternResult(False, f"no {kind} pattern")
        try:
            if kind == "invoke":
                pattern.Invoke()
                return PatternResult(True, "invoked")
            if kind == "toggle":
                before = int(pattern.CurrentToggleState)
                pattern.Toggle()
                after = int(pattern.CurrentToggleState)
                return PatternResult(after != before, "toggled" if after != before else "state did not change")
            if kind == "selitem":
                pattern.Select()
                selected = bool(pattern.CurrentIsSelected)
                return PatternResult(selected, "selected" if selected else "not selected after Select")
            if kind == "expand":
                was_open = int(pattern.CurrentExpandCollapseState) in (1, 2)       # expanded / partly
                pattern.Collapse() if was_open else pattern.Expand()
                now_open = int(pattern.CurrentExpandCollapseState) in (1, 2)
                return PatternResult(now_open != was_open, "expanded" if now_open else "collapsed")
        except Exception as exc:  # noqa: BLE001 - the control refused: the caller falls back to a click
            return PatternResult(False, f"{kind} failed: {type(exc).__name__}")
        return PatternResult(False, f"unknown pattern {kind}")

    def _set_value_job(self, text: str) -> PatternResult:
        try:
            el = self._uia.GetFocusedElement()
            if not el or bool(el.CurrentIsPassword):
                return PatternResult(False, "no plain text box in focus")
            pattern = self._pattern(el, "value")
            if pattern is None or bool(pattern.CurrentIsReadOnly):
                return PatternResult(False, "no writable value")
            if str(pattern.CurrentValue or ""):
                return PatternResult(False, "the box is not empty")           # typing would add, not replace
            pattern.SetValue(text)
            back = str(pattern.CurrentValue or "")
        except Exception as exc:  # noqa: BLE001
            return PatternResult(False, f"value failed: {type(exc).__name__}")
        if not back:
            return PatternResult(False, "the box stayed empty")               # nothing was written: type instead
        return PatternResult(True, "filled" if back == text else "filled (the app changed the text)")

    @staticmethod
    def _rect_of(el) -> tuple[int, int, int, int] | None:  # noqa: ANN001 - IUIAutomationElement
        try:
            if el.CurrentIsOffscreen:
                return None
            r = el.CurrentBoundingRectangle
            left, top, right, bottom = int(r.left), int(r.top), int(r.right), int(r.bottom)
        except Exception:  # noqa: BLE001 - the element is gone, or its app is not answering
            return None
        return (left, top, right, bottom) if right - left > 1 and bottom - top > 1 else None

    def _hit_test(self, x: int, y: int) -> HitInfo | None:
        if self._uia is None:
            return None
        try:
            el = self._uia.ElementFromPointBuildCache(self._mod.tagPOINT(int(x), int(y)), self._cache)
            return self._info(el) if el else None
        except Exception:  # noqa: BLE001 - element vanished / app hung
            return None

    def _focused(self) -> HitInfo | None:
        if self._uia is None:
            return None
        try:
            el = self._uia.GetFocusedElementBuildCache(self._cache)
            if not el:
                return None
            info = self._info(el)
            if not info.is_password:
                try:
                    value = el.GetCurrentPropertyValue(UIA_ValueValuePropertyId)
                    info.value = str(value)[:2000] if isinstance(value, str) else None
                except Exception:  # noqa: BLE001 - no ValuePattern
                    pass
            return info
        except Exception:  # noqa: BLE001
            return None

    def _document_text(self, hwnd: int, signature: Any, limit: int, budget_s: float) -> str:
        """Runs on the UIA thread. Visible text of the page: the Document's Text pattern (Chrome and Edge
        138+, Firefox, Word...) or, failing that, the names of visible Text controls. Time-boxed, size-capped,
        never raises, and never reads a password field."""
        if self._uia is None:
            return ""
        try:
            title = osc.window_title(hwnd)
        except Exception:  # noqa: BLE001
            title = ""
        key = (hwnd, title, signature)
        cached = self._doc_cache
        if signature is not None and cached is not None and cached[0] == key:
            return cached[1]
        deadline = time.monotonic() + budget_s
        text = ""
        try:
            text = self._read_document(hwnd, limit, deadline)
        except Exception:  # noqa: BLE001 - UIA is best effort
            text = ""
        text = text[:limit]
        if signature is not None:
            self._doc_cache = (key, text)
        return text

    def _read_document(self, hwnd: int, limit: int, deadline: float) -> str:
        uia = self._uia
        root = uia.ElementFromHandle(hwnd)
        doc_cond = uia.CreatePropertyCondition(UIA_ControlTypePropertyId, UIA_DocumentControlTypeId)
        doc = root.FindFirst(TreeScope_Descendants, doc_cond)
        if doc and not _is_password(doc) and time.monotonic() < deadline:
            try:
                pattern = doc.GetCurrentPattern(UIA_TextPatternId).QueryInterface(self._mod.IUIAutomationTextPattern)
                parts: list[str] = []
                try:
                    ranges = pattern.GetVisibleRanges()
                    for i in range(min(int(ranges.Length), 40)):
                        parts.append(str(ranges.GetElement(i).GetText(limit)))
                        if time.monotonic() > deadline:
                            break
                except Exception:  # noqa: BLE001 - no visible ranges: take the document start
                    parts = [str(pattern.DocumentRange.GetText(limit))]
                text = "\n".join(p for p in parts if p).strip()
                if text:
                    return text
            except Exception:  # noqa: BLE001 - no Text pattern on this document
                pass
        # Fallback: the names of Text controls that are on screen (not password fields).
        if time.monotonic() >= deadline:
            return ""
        cond = uia.CreateAndCondition(uia.CreatePropertyCondition(UIA_ControlTypePropertyId, UIA_TextControlTypeId),
                                      uia.CreatePropertyCondition(UIA_IsOffscreenPropertyId, False))
        found = (doc or root).FindAll(TreeScope_Descendants, cond)
        out: list[str] = []
        size = 0
        for i in range(min(int(found.Length), 400)):
            if time.monotonic() > deadline or size >= limit:
                break
            el = found.GetElement(i)
            if _is_password(el):
                continue
            name = str(el.CurrentName or "").strip()
            if name:
                out.append(name)
                size += len(name) + 1
        return "\n".join(out)

    def _browser_url(self, hwnd: int) -> str | None:
        if self._uia is None:
            return None
        try:
            uia = self._uia
            root = uia.ElementFromHandle(hwnd)
            names = [uia.CreatePropertyCondition(UIA_NamePropertyId, n) for n in ADDRESS_BAR_NAMES]
            names.append(uia.CreatePropertyCondition(UIA_AutomationIdPropertyId, "urlbar-input"))   # Firefox
            any_name = names[0]
            for cond in names[1:]:
                any_name = uia.CreateOrCondition(any_name, cond)
            cond = uia.CreateAndCondition(uia.CreatePropertyCondition(UIA_ControlTypePropertyId, 50004), any_name)
            bar = root.FindFirst(TreeScope_Descendants, cond)
            if not bar:
                return None
            value = bar.GetCurrentPropertyValue(UIA_ValueValuePropertyId)
            return clean_url(str(value)) if value else None
        except Exception:  # noqa: BLE001 - unusual browser build: leave the address out
            return None

    def _walk(self, hwnd: int, monitor: osc.Monitor) -> tuple[list[UIElement], float, str]:
        self._busy.set()
        sw = Stopwatch()
        try:
            if self._uia is None:
                return [], sw.ms, f"uia unavailable: {self._init_error}"
            budget_ms = float(self.cfg.UIA_BUDGET_MS)
            max_elems = self.cfg.UIA_MAX_ELEMENTS
            max_depth = self.cfg.UIA_MAX_DEPTH
            name_max = self.cfg.UIA_NAME_MAX_CHARS
            try:
                root = self._uia.ElementFromHandleBuildCache(hwnd, self._cache)
            except Exception as exc:  # noqa: BLE001
                return [], sw.ms, f"root failed: {exc}"
            try:
                win_rect = osc.window_rect(hwnd)
            except Exception:  # noqa: BLE001
                win_rect = monitor.rect
            visible = win_rect if win_rect.width > 0 and win_rect.height > 0 else monitor.rect

            out: list[UIElement] = []
            walk_map: dict[str, Any] = {}
            queue: collections.deque[tuple[Any, int]] = collections.deque([(root, 0)])
            note = ""
            while queue:
                if len(out) >= max_elems:
                    note = "element cap"
                    break
                if sw.ms > budget_ms:
                    note = "time budget"
                    break
                node, depth = queue.popleft()
                if depth >= max_depth:
                    continue
                try:
                    kids = node.FindAllBuildCache(TreeScope_Children, self._cond_children, self._cache)
                    n = kids.Length if kids else 0
                except Exception:  # noqa: BLE001 - subtree vanished mid-walk
                    continue
                for i in range(n):
                    try:
                        el = kids.GetElement(i)
                        ctype = int(el.CachedControlType)
                        r = el.CachedBoundingRectangle
                        rect = osc.Rect(int(r.left), int(r.top), int(r.right), int(r.bottom))
                    except Exception:  # noqa: BLE001
                        continue
                    has_area = rect.width > 1 and rect.height > 1
                    if ctype in INTERACTIVE_TYPES and has_area and rect.intersects(visible):
                        try:
                            enabled = bool(el.CachedIsEnabled)
                            name = (el.CachedName or "").strip().replace("\n", " ")
                        except Exception:  # noqa: BLE001
                            continue
                        if enabled and (name or ctype in (50004, 50003)):
                            try:
                                is_pw = bool(el.CachedIsPassword)
                                focused = bool(el.CachedHasKeyboardFocus)
                                auto_id = el.CachedAutomationId or ""
                            except Exception:  # noqa: BLE001
                                is_pw, focused, auto_id = False, False, ""
                            out.append(UIElement(
                                id=f"e{len(out) + 1}", type=CONTROL_TYPES.get(ctype, "Unknown"),
                                name=name[:name_max], rect=rect, is_password=is_pw, focused=focused,
                                automation_id=auto_id[:40]))
                            walk_map[out[-1].id] = el
                            if len(out) >= max_elems:
                                break
                    if ctype not in NO_DESCEND_TYPES and (has_area or ctype in (50033, 50026, 50025)):
                        queue.append((el, depth + 1))
            self._walk_map = walk_map
            return out, sw.ms, note
        finally:
            self._busy.clear()


# =============================================================================
# Observation
# =============================================================================
@dataclass
class Observation:
    seq: int
    captured_ms: float
    monitor: osc.Monitor
    frame: np.ndarray = field(repr=False)
    image: bytes = field(repr=False)
    img_w: int
    img_h: int
    fg_hwnd: int
    window_title: str
    process: str
    elements: list[UIElement]
    settle_ms: float = 0.0
    settled: bool = True
    encode_ms: float = 0.0
    uia_ms: float = 0.0
    uia_note: str = ""
    changed: bool | None = None
    change_mae: float | None = None
    capture_backend: str = ""
    browser_url: str | None = None
    windows: list[dict[str, Any]] = field(default_factory=list)   # other open windows: id, hwnd, title, app
    redact_rects: list[tuple[int, int, int, int]] = field(default_factory=list)   # secret areas, native px
    withheld: str = ""              # non-empty: the screenshot was not sent (why)
    ocr_note: str = ""              # which OCR engine added "t#" rows, and how long it took
    page_text: str = field(default="", repr=False)   # UIA page text: Skyfall's own checks only, never sent

    def window_hwnd(self, window_id: str) -> int | None:
        return next((w["hwnd"] for w in self.windows if w["id"] == window_id), None)

    def redacted_frame(self) -> np.ndarray:
        """The full-resolution capture with secret areas blacked out: what anything that reads the screen
        for Skyfall's own checks (OCR for the injection guard...) should look at."""
        return redact.apply_redaction(self.frame, (self.monitor.rect.left, self.monitor.rect.top), self.redact_rects)

    @property
    def scale_x(self) -> float:
        return self.img_w / self.monitor.rect.width

    @property
    def scale_y(self) -> float:
        return self.img_h / self.monitor.rect.height

    def image_to_native(self, x: float, y: float) -> tuple[int, int]:
        """Vision coordinate (screenshot pixels) -> native virtual-desktop pixel."""
        x = min(max(x, 0.0), self.img_w - 1)
        y = min(max(y, 0.0), self.img_h - 1)
        r = self.monitor.rect
        return round(r.left + (x + 0.5) / self.scale_x - 0.5), round(r.top + (y + 0.5) / self.scale_y - 0.5)

    def native_to_image(self, x: float, y: float) -> tuple[float, float]:
        r = self.monitor.rect
        return (x - r.left) * self.scale_x, (y - r.top) * self.scale_y

    def element(self, element_id: str) -> UIElement | None:
        for el in self.elements:
            if el.id == element_id:
                return el
        return None

    def image_b64(self) -> str:
        return base64.standard_b64encode(self.image).decode("ascii")

    def context(self) -> dict[str, Any]:
        r = self.monitor.rect
        # Window titles come from other programs and web pages: untrusted text, cleaned like control names.
        window: dict[str, Any] = {"title": redact.clean_control_name(self.window_title, 120),
                                  "process": self.process}
        if self.browser_url:
            window["url"] = self.browser_url
        ctx: dict[str, Any] = {
            "window": window,
            "screenshot": {
                "size": [self.img_w, self.img_h],
                "monitor_native_rect": [r.left, r.top, r.right, r.bottom],
                "native_px_per_image_px": round(1 / self.scale_x, 4),
                "settled": self.settled,
            },
            "uia_elements": [el.compact() for el in self.elements],
        }
        if self.windows:
            ctx["open_windows"] = [
                {k: (redact.clean_control_name(v, 80) if k == "title" and isinstance(v, str) else v)
                 for k, v in w.items() if k != "hwnd" and v is not False}
                for w in self.windows]
        if self.withheld:
            ctx["screenshot"]["withheld"] = (f"The screenshot was not sent: {self.withheld}. Work from the "
                                             "element list, or ask the user to move away from the field.")
        elif self.redact_rects:
            ctx["screenshot"]["redacted"] = len(self.redact_rects)      # areas blacked out: they hold secrets
        if self.ocr_note:
            ctx["screenshot"]["ocr"] = self.ocr_note
        return ctx


class Perception:
    def __init__(self, cfg: SkyfallConfig) -> None:
        self.cfg = cfg
        self.ops = make_ops(cfg)
        self.grabber = FrameGrabber(cfg)
        self.uia = UiaWalker(cfg)
        self.ignore_hwnds: set[int] = set()
        self._last_target_hwnd = 0
        self._ocr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr")
        self._ocr_hint: dict[int, bool] = {}      # window -> did its last look need OCR (start it early next time)

    def start(self) -> None:
        self.grabber.start()
        log.info("perception online: ops=%s", self.ops.name)

    # ----------------------------------------------------------------- what Claude is shown
    def screenshot_edge(self) -> int:
        """Long edge of the screenshot sent to Claude (Settings: Standard or Efficient, applied live)."""
        edge = self.cfg.TARGET_LONG_EDGE
        if flag(self.cfg, "SCREENSHOT_DETAIL") == "efficient":
            edge = min(edge, EFFICIENT_LONG_EDGE)
        return edge

    def _protect(self, elements: list[UIElement], frame_rgb: np.ndarray, monitor: osc.Monitor,
                 size: tuple[int, int], image: bytes) -> tuple[bytes, list[tuple[int, int, int, int]], str]:
        """Keep secrets off the screenshot: -> (the image to send, secret areas in native px, why withheld).

        Password fields (and fields named like one) are blacked out of the full-resolution frame before it
        is scaled and encoded again. If a password field has keyboard focus and Windows cannot say where it
        is, no screenshot goes out at all. Normally nothing is secret and the image is left untouched.
        """
        focused = None
        if not any(el.focused for el in elements):
            focused = self.uia.focused(0.15)             # a focused field the walk did not list
        red = redact.secret_regions(elements, focused)
        if red.withhold:
            blank = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            return encode_webp(blank, self.cfg.WEBP_QUALITY, self.cfg.WEBP_METHOD), red.rects, red.withhold
        if not red.rects:
            return image, [], ""
        hidden = redact.apply_redaction(frame_rgb, (monitor.rect.left, monitor.rect.top), red.rects)
        small = self.ops.downscale(hidden, size)
        return encode_webp(small, self.cfg.WEBP_QUALITY, self.cfg.WEBP_METHOD), red.rects, ""

    # ------------------------------------------------- for on-screen marks
    def pin_element(self, element_id: str) -> str:
        """Keep an element of the latest look so a persistent mark can follow it (-> key, "" if unknown)."""
        return self.uia.pin_element(element_id)

    def element_rect(self, key: str) -> tuple[int, int, int, int] | str | None:
        """Where an element is now, in physical px (None if gone/offscreen, RECT_UNKNOWN if the lookup
        was busy or slow). The marks layer polls this slowly while a persistent mark is shown."""
        return self.uia.element_rect(key)

    def element_state(self, element_id: str) -> ElementState | str | None:
        """A control of the latest look as it is now (see UiaWalker.element_state)."""
        return self.uia.element_state(element_id)

    def act_pattern(self, element_id: str, kind: str) -> PatternResult:
        """Act on a control of the latest look through Windows' own accessibility action."""
        return self.uia.act_pattern(element_id, kind)

    def set_focused_value(self, text: str) -> PatternResult:
        return self.uia.set_focused_value(text)

    def stop(self) -> None:
        self.grabber.stop()
        self.uia.shutdown()
        self._ocr_pool.shutdown(wait=False, cancel_futures=True)

    def trim_gpu(self) -> None:
        trim = getattr(self.ops, "trim", None)
        if trim is not None:
            try:
                trim()
            except Exception as exc:  # noqa: BLE001
                log.debug("GPU trim failed: %s", exc)

    # ------------------------------------------------------------- helpers
    def _other_windows(self, fg_hwnd: int, limit: int = 10) -> list[dict[str, Any]]:
        """Other open windows (front-most first), so Claude can refer and switch to them."""
        try:
            entries = osc.list_windows()
        except Exception:  # noqa: BLE001
            return []
        out: list[dict[str, Any]] = []
        for w in entries:
            if w.hwnd == fg_hwnd or w.hwnd in self.ignore_hwnds:
                continue
            out.append({"id": f"w{len(out) + 1}", "hwnd": w.hwnd, "title": w.title[:80], "app": w.process,
                        "minimized": w.minimized})
            if len(out) >= limit:
                break
        return out

    def target_window(self) -> int:
        """Foreground window, skipping our own overlay (and remembering the last real one)."""
        hwnd = osc.foreground_window()
        if hwnd and hwnd not in self.ignore_hwnds:
            self._last_target_hwnd = hwnd
            return hwnd
        if osc.is_window(self._last_target_hwnd):
            return self._last_target_hwnd
        return hwnd

    def is_stale(self, obs: Observation) -> bool:
        """True if the screen (or foreground window) changed since ``obs`` was captured."""
        try:
            if self.target_window() != obs.fg_hwnd:
                return True
        except Exception:  # noqa: BLE001
            return True
        latest = self.grabber.latest_for(obs.monitor, 0.05)
        if latest is None or latest.seq <= obs.seq or latest.rgb.shape != obs.frame.shape:
            return True
        return self.ops.diff(obs.frame, latest.rgb) > self.cfg.CHANGE_THRESHOLD

    def latest_frame(self, monitor: osc.Monitor) -> CapturedFrame | None:
        """The newest captured frame of ``monitor`` right now (never waits for one)."""
        try:
            return self.grabber.latest_for(monitor, 0.02)
        except Exception:  # noqa: BLE001 - a stand-in grabber, or capture is down
            return None

    def wait_for_settle(self, monitor: osc.Monitor, start_ms: float,
                        baseline: CapturedFrame | None,
                        should_abort: Callable[[], bool],
                        profile: settle_mod.SettleProfile | None = None) -> tuple[CapturedFrame | None, bool]:
        """Return the first frame after the screen stops moving (or the newest at timeout).

        DXGI only produces a frame when something on screen changed, so "no new
        frame" is itself evidence of stillness. Two regimes:
          * motion was seen  -> settled after SETTLE_STABLE_POLLS quiet polls,
          * no motion at all -> wait a slightly longer quiet window, because the
            app may simply not have started reacting yet.
        """
        cfg = self.cfg
        if profile is not None:
            return self._settle_with_profile(monitor, baseline, should_abort, profile)
        poll = cfg.SETTLE_POLL_MS / 1000.0
        quiet_ms_no_motion = max(cfg.SETTLE_MIN_MS, 120)
        timeout_ms = cfg.SETTLE_TIMEOUT_SEC * 1000.0
        prev = baseline
        stable = 0
        motion_seen = False
        last_change_ms = start_ms
        while True:
            if should_abort():
                return self.grabber.latest_for(monitor, 0.05), False
            time.sleep(poll)
            t = now_ms()
            cur = self.grabber.latest_for(monitor, 0.05)
            if cur is None:
                if t - start_ms > timeout_ms:
                    return None, False
                continue
            if prev is None or cur.seq != prev.seq:
                mae = self.ops.diff(prev.rgb, cur.rgb) if prev is not None else 255.0
                if mae >= cfg.SETTLE_DIFF_THRESHOLD:
                    motion_seen = True
                    stable = 0
                    last_change_ms = t
                else:
                    stable += 1
                prev = cur
            else:
                stable += 1
            elapsed = t - start_ms
            if motion_seen:
                if stable >= cfg.SETTLE_STABLE_POLLS and elapsed >= cfg.SETTLE_MIN_MS:
                    return cur, True
            elif t - last_change_ms >= quiet_ms_no_motion and stable >= cfg.SETTLE_STABLE_POLLS:
                return cur, True
            if elapsed >= timeout_ms:
                return cur, False

    def _settle_with_profile(self, monitor: osc.Monitor, baseline: CapturedFrame | None,
                             should_abort: Callable[[], bool],
                             profile: settle_mod.SettleProfile) -> tuple[CapturedFrame | None, bool]:
        """The adaptive wait: how long to stay still, and when to give up, depends on the action."""
        grabber = self.grabber

        class Source:
            last: CapturedFrame | None = baseline

            def latest(self) -> tuple[int, np.ndarray] | None:
                frame = grabber.latest_for(monitor, 0.05)
                if frame is None:
                    return None
                self.last = frame
                return frame.seq, frame.rgb

        source = Source()
        base = (baseline.seq, baseline.rgb) if baseline is not None else None
        done = settle_mod.wait_until_still(
            source, profile, diff=self.ops.diff, clock=now_ms, sleep=time.sleep, should_abort=should_abort,
            baseline=base, poll_ms=float(self.cfg.SETTLE_POLL_MS), threshold=self.cfg.SETTLE_DIFF_THRESHOLD)
        return source.last, done.settled

    def _ocr_view(self, frame_rgb: np.ndarray, monitor: osc.Monitor, hwnd: int) -> tuple[np.ndarray, tuple[int, int]]:
        """The part of the frame worth reading: the foreground window (never the whole monitor). -> (pixels,
        the native pixel that pixel (0, 0) shows)."""
        mon = monitor.rect
        try:
            wr = osc.window_rect(hwnd)
            left, top = max(mon.left, int(wr.left)), max(mon.top, int(wr.top))
            right, bottom = min(mon.right, int(wr.right)), min(mon.bottom, int(wr.bottom))
        except Exception:  # noqa: BLE001
            left, top, right, bottom = mon.left, mon.top, mon.right, mon.bottom
        if right - left < 64 or bottom - top < 64:
            left, top, right, bottom = mon.left, mon.top, mon.right, mon.bottom
        return frame_rgb[top - mon.top:bottom - mon.top, left - mon.left:right - mon.left], (left, top)

    def _start_ocr(self, frame_rgb: np.ndarray, monitor: osc.Monitor, hwnd: int) -> Future | None:
        """Speculative OCR in parallel with the UI Automation walk, only for a window that needed it last
        time (so a window with a good accessibility tree never pays for it)."""
        if not self._ocr_hint.get(hwnd) or not ocr_layer.available():
            return None
        view, origin = self._ocr_view(frame_rgb, monitor, hwnd)
        return self._ocr_pool.submit(lambda: (*ocr_layer.timed(view), origin))

    def _add_ocr_rows(self, elements: list[UIElement], rgb: np.ndarray, monitor: osc.Monitor, exe: str,
                      secret_rects: list[tuple[int, int, int, int]], hwnd: int = 0,
                      early: Future | None = None) -> str:
        """Thin accessibility tree: read the text on screen and add it as "t#" rows. -> a note for Claude."""
        controls = sum(1 for el in elements if el.type not in ("Text", "Image"))
        needed = ocr_layer.needs_ocr(controls, exe, BROWSERS)
        self._ocr_hint[hwnd] = needed
        if not needed or not ocr_layer.available():
            return ""
        if early is not None:
            try:
                lines, ms, origin = early.result(timeout=5.0)
            except Exception:  # noqa: BLE001 - slow or failed: read again below
                early = None
        if early is None:
            view, origin = self._ocr_view(rgb, monitor, hwnd)
            lines, ms = ocr_layer.timed(view)
        rows = ocr_layer.to_rows(lines, origin, secret_rects=secret_rects, existing=elements)
        for n, row in enumerate(rows, 1):
            r = osc.Rect(*row.rect)
            elements.append(UIElement(id=f"t{n}", type="Text", name=row.text, rect=r, conf=row.conf))
        engine = ocr_layer.get_engine()
        return f"{len(rows)} text rows (t1..) read from the screen by OCR in {ms:.0f} ms" \
               f"{' (' + engine.name + ')' if engine else ''}" if rows else ""

    def zoom(self, obs: Observation, region: tuple[int, int, int, int]) -> zoom_mod.ZoomView:
        """A native-resolution picture of ``region`` (desktop pixels), from the newest frame, with secrets
        blacked out. Raises ValueError if it cannot be shown."""
        if obs.withheld:
            raise ValueError(f"zoom refused: the screenshot is withheld ({obs.withheld})")
        mon = obs.monitor.rect
        shown = zoom_mod.clamp_region(region, (mon.left, mon.top, mon.right, mon.bottom))
        if shown is None:
            raise ValueError("that area is not on the screen being shown")
        frame = self.grabber.latest_for(obs.monitor, 0.05)
        rgb = frame.rgb if frame is not None and frame.monitor.rect == obs.monitor.rect else obs.frame
        return zoom_mod.render_zoom(rgb, (mon.left, mon.top), shown, obs.redact_rects)

    def _start_page_text(self, hwnd: int, rgb: np.ndarray) -> Future | None:
        """Begin reading the window's page text (for the injection guard). Never raises."""
        try:
            start = getattr(self.uia, "document_text_async", None)
            if start is None:
                return None
            sig = hash(np.ascontiguousarray(rgb[::48, ::48]).tobytes())      # cheap fingerprint of this frame
            return start(hwnd, sig)
        except Exception:  # noqa: BLE001
            return None

    def observe(self, *, hwnd: int | None = None, settle_from_ms: float | None = None,
                baseline: Observation | None = None,
                should_abort: Callable[[], bool] = osc.ABORT_EVENT.is_set,
                settle: settle_mod.SettleProfile | None = None) -> Observation:
        hwnd = hwnd or self.target_window()
        try:
            monitor = osc.monitor_for_window(hwnd)
        except Exception:  # noqa: BLE001
            monitor = next(m for m in osc.list_monitors() if m.primary)
        self.grabber.set_monitor(monitor)
        self.grabber.acquire_active()
        try:
            uia_future = self.uia.walk_async(hwnd, monitor)
            try:
                title = osc.window_title(hwnd)
                process = osc.window_process_name(hwnd)
            except Exception:  # noqa: BLE001
                title, process = "", ""
            share = self.cfg.SHARE_WINDOW_CONTEXT
            exe = os.path.basename(process).lower().removesuffix(".exe")
            url_future = self.uia.browser_url_async(hwnd) if share and exe in BROWSERS else None
            windows = self._other_windows(hwnd) if share else []

            sw_settle = Stopwatch()
            settled = True
            if settle_from_ms is not None:
                base_frame = None
                if baseline is not None and baseline.monitor.rect == monitor.rect:
                    base_frame = CapturedFrame(baseline.seq, baseline.captured_ms, baseline.frame,
                                               baseline.monitor, baseline.capture_backend)
                frame, settled = self.wait_for_settle(monitor, settle_from_ms, base_frame, should_abort, settle)
            else:
                # Capture is off while idle, so the first frame can take a moment (DXGI start-up).
                frame = self.grabber.latest_for(monitor, 1.5)
            if frame is None:
                log.warning("capture loop produced no frame - taking a direct screenshot")
                frame = self.grabber.grab_now(monitor)
            settle_ms = sw_settle.ms
            if frame is None:
                raise RuntimeError("no screen frame available (capture backend down?)")

            with Stopwatch() as sw_enc:
                h, w = frame.rgb.shape[:2]
                size = fit_image_size(w, h, self.screenshot_edge())
                small = self.ops.downscale(frame.rgb, size)
                image = encode_webp(small, self.cfg.WEBP_QUALITY, self.cfg.WEBP_METHOD)

            changed: bool | None = None
            mae: float | None = None
            if baseline is not None:
                if baseline.monitor.rect != monitor.rect or baseline.fg_hwnd != hwnd:
                    changed = True
                elif baseline.seq == frame.seq:
                    changed, mae = False, 0.0
                else:
                    mae = self.ops.diff(baseline.frame, frame.rgb)
                    changed = mae > self.cfg.CHANGE_THRESHOLD

            doc_future = None
            if flag(self.cfg, "INJECTION_GUARD") and flag(self.cfg, "PAGE_TEXT_SCAN"):
                doc_future = self._start_page_text(hwnd, frame.rgb)
            ocr_early = self._start_ocr(frame.rgb, monitor, hwnd) if flag(self.cfg, "OCR_FALLBACK") == "auto" else None
            elements: list[UIElement] = []
            uia_ms, uia_note = 0.0, "skipped (previous walk still running)"
            if uia_future is not None:
                try:
                    elements, uia_ms, uia_note = uia_future.result(timeout=self.cfg.UIA_HARD_TIMEOUT_MS / 1000)
                except FutureTimeout:
                    uia_ms, uia_note = float(self.cfg.UIA_HARD_TIMEOUT_MS), "timeout (app not responding)"
                except Exception as exc:  # noqa: BLE001
                    uia_note = f"error: {exc}"
            for el in elements:
                el.name = redact.clean_control_name(el.name)       # names are untrusted text
            image, secret_rects, withheld = self._protect(elements, frame.rgb, monitor, size, image)
            ocr_note = ""
            if flag(self.cfg, "OCR_FALLBACK") == "auto" and not withheld:
                ocr_note = self._add_ocr_rows(elements, frame.rgb, monitor, exe, secret_rects, hwnd, ocr_early)
            page_text = ""
            if doc_future is not None and not withheld:
                try:
                    page_text = doc_future.result(timeout=0.3) or ""
                except Exception:  # noqa: BLE001 - slow page: the next look will have it
                    page_text = ""
            browser_url = None
            if url_future is not None:
                try:
                    browser_url = url_future.result(timeout=0.15)
                except Exception:  # noqa: BLE001 - slow or unusual browser: just leave it out
                    browser_url = None

            return Observation(
                seq=frame.seq, captured_ms=frame.t_ms, monitor=monitor, frame=frame.rgb, image=image,
                img_w=size[0], img_h=size[1], fg_hwnd=hwnd, window_title=title, process=process,
                elements=elements, settle_ms=settle_ms if settle_from_ms is not None else 0.0,
                settled=settled, encode_ms=sw_enc.ms, uia_ms=uia_ms, uia_note=uia_note,
                changed=changed, change_mae=mae, capture_backend=frame.backend,
                browser_url=browser_url, windows=windows, redact_rects=secret_rects, withheld=withheld,
                ocr_note=ocr_note, page_text=page_text)
        finally:
            self.grabber.release_active()
