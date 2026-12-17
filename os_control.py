"""Win32 input injection, DPI awareness, multi-monitor geometry and global hotkeys.

Importing this module (on Windows) immediately makes the process
Per-Monitor-V2 DPI aware, so every coordinate the rest of Claude-Skyfall sees
is a *physical* pixel in virtual-desktop space - the same space ``SendInput``,
DXGI desktop duplication and UI Automation bounding rectangles use. That one
call is what keeps clicks from landing 200px off target at 125-175% scaling.

Coordinate contract (shared with perception.py and agent.py):
    native = physical virtual-desktop pixels. The primary monitor's top-left is
    (0, 0); monitors left of / above it have negative coordinates.

Everything injected by this module carries ``SKYFALL_EXTRA_INFO`` in
``dwExtraInfo`` so the global keyboard hook can tell our synthetic Esc / Enter
presses apart from the user's (otherwise the agent pressing Esc twice would
trip its own kill switch).
"""

from __future__ import annotations

import ctypes
import logging
import os
import queue
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("skyfall.os")

IS_WINDOWS = sys.platform == "win32"

#: Set by the Esc-Esc kill switch (or the overlay's stop button). Every input
#: primitive checks it, and the agent loop polls it between stages.
ABORT_EVENT = threading.Event()
#: Set when the user moves the mouse during a task: the user's hand always wins over Skyfall's.
TAKEOVER_EVENT = threading.Event()

#: Magic value stamped into dwExtraInfo of every event we inject ("SKYF").
SKYFALL_EXTRA_INFO = 0x534B5946


class AbortedError(RuntimeError):
    """Raised inside an action batch when the kill switch fires."""


class TookOverError(AbortedError):
    """The user moved the mouse during a task: Skyfall pauses and leaves the PC to them."""


class InputBlockedError(OSError):
    """SendInput inserted fewer events than requested (UIPI / secure desktop)."""


# =============================================================================
# Win32 structures (64-bit correct: ULONG_PTR is pointer-sized)
# =============================================================================
ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_MOVE_NOCOALESCE = 0x2000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
WHEEL_DELTA = 120

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

MONITORINFOF_PRIMARY = 0x1
MONITOR_DEFAULTTONEAREST = 2
DWMWA_EXTENDED_FRAME_BOUNDS = 9
WDA_NONE = 0x0
WDA_EXCLUDEFROMCAPTURE = 0x11
GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
START_MENU_PROCESSES = {"searchhost", "startmenuexperiencehost", "searchapp", "shellexperiencehost", "searchui"}
SW_RESTORE = 9
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
MAPVK_VK_TO_VSC_EX = 4

WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
LLKHF_INJECTED = 0x10

# =============================================================================
# Library handles + DPI awareness (runs at import, before Qt / dxcam load)
# =============================================================================
if IS_WINDOWS:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    dwmapi = ctypes.WinDLL("dwmapi")
    try:
        shcore = ctypes.WinDLL("shcore")
    except OSError:  # pragma: no cover - pre-8.1 Windows
        shcore = None

    user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
    user32.SendInput.restype = wintypes.UINT
    user32.GetSystemMetrics.argtypes = (ctypes.c_int,)
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
    user32.GetWindowTextLengthW.argtypes = (wintypes.HWND,)
    user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    user32.GetClassNameW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user32.GetWindow.argtypes = (wintypes.HWND, ctypes.c_uint)
    user32.GetAncestor.argtypes = (wintypes.HWND, ctypes.c_uint)
    user32.GetAncestor.restype = wintypes.HWND
    user32.WindowFromPoint.argtypes = (wintypes.POINT,)
    user32.WindowFromPoint.restype = wintypes.HWND
    user32.GetWindow.restype = wintypes.HWND
    user32.GetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int)
    user32.GetWindowLongW.restype = ctypes.c_long
    user32.IsWindowVisible.argtypes = (wintypes.HWND,)
    user32.EnumWindows.argtypes = (ctypes.c_void_p, wintypes.LPARAM)
    user32.IsWindow.argtypes = (wintypes.HWND,)
    user32.IsIconic.argtypes = (wintypes.HWND,)
    user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
    user32.BringWindowToTop.argtypes = (wintypes.HWND,)
    user32.AttachThreadInput.argtypes = (wintypes.DWORD, wintypes.DWORD, wintypes.BOOL)
    user32.MonitorFromWindow.argtypes = (wintypes.HWND, wintypes.DWORD)
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    user32.MonitorFromPoint.argtypes = (wintypes.POINT, wintypes.DWORD)
    user32.MonitorFromPoint.restype = wintypes.HMONITOR
    user32.GetMonitorInfoW.argtypes = (wintypes.HMONITOR, ctypes.POINTER(MONITORINFOEXW))
    user32.GetCursorPos.argtypes = (ctypes.POINTER(wintypes.POINT),)
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.SystemParametersInfoW.argtypes = (wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT)
    user32.SystemParametersInfoW.restype = wintypes.BOOL
    user32.SetCursorPos.argtypes = (ctypes.c_int, ctypes.c_int)
    user32.SetWindowDisplayAffinity.argtypes = (wintypes.HWND, wintypes.DWORD)
    user32.GetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int)
    user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
    user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.MapVirtualKeyW.argtypes = (wintypes.UINT, wintypes.UINT)
    user32.MapVirtualKeyW.restype = wintypes.UINT
    user32.VkKeyScanW.argtypes = (wintypes.WCHAR,)
    user32.VkKeyScanW.restype = ctypes.c_short
    user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
    user32.GetAsyncKeyState.restype = ctypes.c_short
    user32.GetDoubleClickTime.restype = wintypes.UINT
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD))
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    dwmapi.DwmGetWindowAttribute.argtypes = (wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)
    dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long

    _MonitorEnumProc = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
    user32.EnumDisplayMonitors.argtypes = (wintypes.HDC, ctypes.POINTER(wintypes.RECT), _MonitorEnumProc,
                                           wintypes.LPARAM)
else:  # Non-Windows: keep the module importable for unit tests of the pure logic.
    user32 = kernel32 = dwmapi = shcore = None

DPI_MODE = "unaware"


def _enable_dpi_awareness() -> str:
    """Per-Monitor-V2 -> Per-Monitor (shcore 2) -> System aware, first that works."""
    if not IS_WINDOWS:
        return "n/a"
    try:
        user32.SetProcessDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):  # PER_MONITOR_AWARE_V2
            return "per-monitor-v2"
        # ERROR_ACCESS_DENIED (5) means awareness was already set (e.g. by a manifest).
        if ctypes.get_last_error() == 5:
            return "preset"
    except AttributeError:
        pass
    if shcore is not None:
        try:
            if shcore.SetProcessDpiAwareness(2) == 0:  # PROCESS_PER_MONITOR_DPI_AWARE
                return "per-monitor"
        except OSError:
            pass
    try:
        if user32.SetProcessDPIAware():
            return "system"
    except AttributeError:
        pass
    return "unaware"


DPI_MODE = _enable_dpi_awareness()


def _require_windows() -> None:
    if not IS_WINDOWS:
        raise RuntimeError("This operation requires Windows")


# =============================================================================
# Geometry
# =============================================================================
@dataclass(frozen=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def center(self) -> tuple[int, int]:
        return (self.left + self.right) // 2, (self.top + self.bottom) // 2

    def contains(self, x: float, y: float) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom

    def intersects(self, other: Rect) -> bool:
        return not (other.right <= self.left or other.left >= self.right
                    or other.bottom <= self.top or other.top >= self.bottom)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.right, self.bottom


@dataclass(frozen=True)
class Monitor:
    index: int
    device: str
    rect: Rect
    work: Rect
    primary: bool


def virtual_screen() -> Rect:
    _require_windows()
    left = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    top = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    width = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
    height = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
    return Rect(left, top, left + width, top + height)


def _monitor_info(hmon: int) -> MONITORINFOEXW:
    info = MONITORINFOEXW()
    info.cbSize = ctypes.sizeof(MONITORINFOEXW)
    if not user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    return info


def _rect(r: wintypes.RECT) -> Rect:
    return Rect(int(r.left), int(r.top), int(r.right), int(r.bottom))


def list_monitors() -> list[Monitor]:
    _require_windows()
    handles: list[int] = []

    def _cb(hmon, _hdc, _lprect, _lparam) -> bool:  # noqa: ANN001 - ctypes callback
        handles.append(hmon)
        return True

    user32.EnumDisplayMonitors(None, None, _MonitorEnumProc(_cb), 0)
    monitors = []
    for idx, hmon in enumerate(handles):
        info = _monitor_info(hmon)
        monitors.append(Monitor(idx, info.szDevice, _rect(info.rcMonitor), _rect(info.rcWork),
                                bool(info.dwFlags & MONITORINFOF_PRIMARY)))
    return monitors


def monitor_for_window(hwnd: int | None) -> Monitor:
    _require_windows()
    hmon = user32.MonitorFromWindow(hwnd or user32.GetForegroundWindow(), MONITOR_DEFAULTTONEAREST)
    info = _monitor_info(hmon)
    rect = _rect(info.rcMonitor)
    for mon in list_monitors():
        if mon.rect == rect:
            return mon
    return Monitor(0, info.szDevice, rect, _rect(info.rcWork), bool(info.dwFlags & MONITORINFOF_PRIMARY))


def monitor_for_point(x: int, y: int) -> Monitor:
    _require_windows()
    hmon = user32.MonitorFromPoint(wintypes.POINT(int(x), int(y)), MONITOR_DEFAULTTONEAREST)
    info = _monitor_info(hmon)
    rect = _rect(info.rcMonitor)
    for mon in list_monitors():
        if mon.rect == rect:
            return mon
    return Monitor(0, info.szDevice, rect, _rect(info.rcWork), bool(info.dwFlags & MONITORINFOF_PRIMARY))


def to_absolute(x: float, y: float, vs: Rect) -> tuple[int, int]:
    """Physical virtual-desktop pixel -> SendInput normalised 0..65535 coordinate."""
    w = max(vs.width - 1, 1)
    h = max(vs.height - 1, 1)
    nx = round((x - vs.left) * 65535 / w)
    ny = round((y - vs.top) * 65535 / h)
    return max(0, min(65535, nx)), max(0, min(65535, ny))


def clamp_to_screen(x: float, y: float, vs: Rect) -> tuple[int, int]:
    return int(max(vs.left, min(vs.right - 1, round(x)))), int(max(vs.top, min(vs.bottom - 1, round(y))))


def cursor_pos() -> tuple[int, int] | None:
    """The pointer in physical desktop pixels, or None when Windows won't say (the secure desktop:
    a UAC prompt, the lock screen, Ctrl+Alt+Del), rather than a misleading (0, 0)."""
    _require_windows()
    pt = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(pt)):
        return None
    return int(pt.x), int(pt.y)


SPI_GETSNAPTODEFBUTTON = 0x005F


def snap_to_default_button() -> bool:
    """Windows' "Snap To default button" mouse setting: the pointer jumps to each new dialog's button."""
    if not IS_WINDOWS:
        return False
    on = wintypes.BOOL()
    if not user32.SystemParametersInfoW(SPI_GETSNAPTODEFBUTTON, 0, ctypes.byref(on), 0):
        return False
    return bool(on.value)


# =============================================================================
# Windows / focus helpers
# =============================================================================
def foreground_window() -> int:
    _require_windows()
    return int(user32.GetForegroundWindow() or 0)


_SHELL_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}
QUNS_BUSY, QUNS_RUNNING_D3D_FULL_SCREEN, QUNS_PRESENTATION_MODE = 2, 3, 4


def fullscreen_app_in_front(ignore: set[int] | None = None) -> bool:
    """True while a full-screen game or video (exclusive or borderless) is the foreground window."""
    if not IS_WINDOWS:
        return False
    try:
        state = ctypes.c_int(0)
        if ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state)) == 0 and state.value in (
                QUNS_BUSY, QUNS_RUNNING_D3D_FULL_SCREEN, QUNS_PRESENTATION_MODE):
            return True
        hwnd = user32.GetForegroundWindow()
        if not hwnd or (ignore and int(hwnd) in ignore):
            return False
        cls = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, cls, 64)
        if cls.value in _SHELL_CLASSES:          # the desktop itself is "full screen"
            return False
        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return False
        mon = _monitor_info(user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)).rcMonitor
        return (rect.left <= mon.left and rect.top <= mon.top
                and rect.right >= mon.right and rect.bottom >= mon.bottom)
    except Exception:  # noqa: BLE001 - never let a probe break the app
        return False


@dataclass(frozen=True)
class WindowEntry:
    hwnd: int
    title: str
    process: str          # exe name without ".exe", lower case
    minimized: bool


def list_windows(exclude_pid: int | None = None) -> list[WindowEntry]:
    """Top-level app windows as the user sees them (taskbar-like), front-most first."""
    if not IS_WINDOWS:
        return []
    exclude_pid = os.getpid() if exclude_pid is None else exclude_pid
    found: list[WindowEntry] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _lp):  # noqa: ANN001, ANN202
        try:
            if not user32.IsWindowVisible(hwnd) or user32.GetWindow(hwnd, 4):          # GW_OWNER
                return True
            if user32.GetWindowLongW(hwnd, -20) & 0x80:                                 # WS_EX_TOOLWINDOW
                return True
            cloaked = ctypes.c_int(0)
            dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), 4)            # DWMWA_CLOAKED
            if cloaked.value:
                return True
            cls = ctypes.create_unicode_buffer(64)
            user32.GetClassNameW(hwnd, cls, 64)
            if cls.value in _SHELL_CLASSES:
                return True
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            title = window_title(hwnd).strip()
            if pid.value == exclude_pid or not title:
                return True
            exe = os.path.basename(window_process_name(hwnd)).lower().removesuffix(".exe")
            found.append(WindowEntry(int(hwnd), title, exe, bool(user32.IsIconic(hwnd))))
        except Exception:  # noqa: BLE001 - a window that vanished mid-enumeration
            pass
        return True

    user32.EnumWindows(each, 0)
    return found


def window_title(hwnd: int) -> str:
    _require_windows()
    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def window_process_name(hwnd: int) -> str:
    _require_windows()
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value)
        return ""
    finally:
        kernel32.CloseHandle(handle)


def window_rect(hwnd: int) -> Rect:
    """Visible window bounds (DWM extended frame, excludes the invisible resize border)."""
    _require_windows()
    rect = wintypes.RECT()
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect),
                                    ctypes.sizeof(rect)) != 0:
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return _rect(rect)


def is_window(hwnd: int) -> bool:
    return bool(IS_WINDOWS and hwnd and user32.IsWindow(hwnd))


def window_hidden(hwnd: int) -> bool:
    """Minimised, cloaked (another virtual desktop, a suspended app) or gone: nothing of it is on screen."""
    if not IS_WINDOWS or not hwnd:
        return False
    if not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return True
    cloaked = wintypes.DWORD(0)
    dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), 4)                 # DWMWA_CLOAKED
    return bool(cloaked.value)


SPI_GETCLIENTAREAANIMATION = 0x1042


def animations_enabled() -> bool:
    """Windows' "Show animations in Windows" (Accessibility > Visual effects). Off = reduced motion."""
    if not IS_WINDOWS:
        return True
    on = wintypes.BOOL(1)
    if not user32.SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, ctypes.byref(on), 0):
        return True
    return bool(on.value)


# WinEvent constants used to keep on-screen marks next to the window they point into.
EVENT_SYSTEM_FOREGROUND = 0x0003
EVENT_SYSTEM_MOVESIZESTART = 0x000A
EVENT_SYSTEM_MOVESIZEEND = 0x000B
EVENT_SYSTEM_MINIMIZESTART = 0x0016
EVENT_SYSTEM_MINIMIZEEND = 0x0017
EVENT_OBJECT_DESTROY = 0x8001
EVENT_OBJECT_HIDE = 0x8003
EVENT_OBJECT_LOCATIONCHANGE = 0x800B
EVENT_OBJECT_CLOAKED = 0x8017
EVENT_OBJECT_UNCLOAKED = 0x8018
OBJID_WINDOW = 0
WINEVENT_OUTOFCONTEXT = 0x0000
WINEVENT_SKIPOWNPROCESS = 0x0002
# Only whole-window events. Not LOCATIONCHANGE / SHOW / FOCUS / SELECTION...: those fire for the caret
# and every moving child object (hundreds a second in browser and Electron apps while you type or
# scroll), and each would cost a Python callback on the UI thread.
_WINEVENT_RANGES = ((EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND),
                    (EVENT_SYSTEM_MOVESIZESTART, EVENT_SYSTEM_MOVESIZEEND),
                    (EVENT_SYSTEM_MINIMIZESTART, EVENT_SYSTEM_MINIMIZEEND),
                    (EVENT_OBJECT_DESTROY, EVENT_OBJECT_DESTROY),
                    (EVENT_OBJECT_CLOAKED, EVENT_OBJECT_UNCLOAKED))
if IS_WINDOWS:
    _WinEventProc = ctypes.WINFUNCTYPE(None, wintypes.HANDLE, wintypes.DWORD, wintypes.HWND, wintypes.LONG,
                                       wintypes.LONG, wintypes.DWORD, wintypes.DWORD)
    user32.SetWinEventHook.argtypes = (wintypes.DWORD, wintypes.DWORD, wintypes.HMODULE, _WinEventProc,
                                       wintypes.DWORD, wintypes.DWORD, wintypes.DWORD)
    user32.SetWinEventHook.restype = wintypes.HANDLE
    user32.UnhookWinEvent.argtypes = (wintypes.HANDLE,)
    user32.UnhookWinEvent.restype = wintypes.BOOL


class WinEventHook:
    """Window move / size / minimise / cloak / foreground events of ONE process, on the calling thread.

    Must be installed from a thread that runs a message loop (Skyfall's Qt UI thread). Out-of-context
    and limited to the target process, so the mouse cursor's and other apps' location changes never
    reach Python. The callback only gets (event, hwnd) for whole windows and should just set a flag.
    """

    def __init__(self, on_event: Callable[[int, int], None]) -> None:
        self.on_event = on_event
        self.pid = 0
        self._hooks: list[int] = []
        self._proc: Any = None              # the ctypes callback must stay referenced while hooked

    def watch(self, pid: int) -> None:
        if pid == self.pid and self._hooks:
            return
        self.unwatch()
        if not IS_WINDOWS or not pid:
            return
        self.pid = pid

        def _cb(_hook, event, hwnd, id_object, _child, _thread, _time) -> None:  # noqa: ANN001
            if id_object == OBJID_WINDOW and hwnd:
                try:
                    self.on_event(int(event), int(hwnd))
                except Exception:
                    log.debug("win event handler failed", exc_info=True)

        self._proc = _WinEventProc(_cb)
        flags = WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS
        for lo, hi in _WINEVENT_RANGES:
            # Foreground changes come from any process (another app coming to the front hides marks).
            target = 0 if lo == EVENT_SYSTEM_FOREGROUND else pid
            h = user32.SetWinEventHook(lo, hi, None, self._proc, target, 0, flags)
            if h:
                self._hooks.append(int(h))

    def unwatch(self) -> None:
        for h in self._hooks:
            if IS_WINDOWS:
                user32.UnhookWinEvent(h)
        self._hooks = []
        self.pid = 0
        self._proc = None


def focus_window(hwnd: int) -> bool:
    """Bring ``hwnd`` to the foreground despite the foreground-lock timeout."""
    _require_windows()
    if not is_window(hwnd):
        return False
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    if user32.SetForegroundWindow(hwnd):
        return True
    fg = user32.GetForegroundWindow()
    fg_thread = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    me = kernel32.GetCurrentThreadId()
    attached = False
    try:
        if fg_thread and fg_thread != me:
            attached = bool(user32.AttachThreadInput(me, fg_thread, True))
        user32.BringWindowToTop(hwnd)
        ok = bool(user32.SetForegroundWindow(hwnd))
    finally:
        if attached:
            user32.AttachThreadInput(me, fg_thread, False)
    if not ok:
        # Last resort: a synthetic Alt tap grants this process foreground rights.
        _send([_key_input(0x12, False), _key_input(0x12, True)])
        ok = bool(user32.SetForegroundWindow(hwnd))
    return ok


def set_exclude_from_capture(hwnd: int, exclude: bool = True) -> bool:
    """Hide a window (the overlay) from DXGI duplication / screenshots (Win10 2004+)."""
    if not IS_WINDOWS:
        return False
    return bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE if exclude else WDA_NONE))


class CursorWatch:
    """While a task runs, notices the user moving the mouse and hands the PC back to them.

    Polls the pointer (cheap) instead of hooking every mouse event, which can make the cursor
    stutter whenever Python is busy. Skyfall's own moves are known (``InputController.expected_pos``),
    so only a move away from where Skyfall last put the pointer counts.
    """

    POLL_S = 0.04
    THRESHOLD_PX = 48
    GRACE_S = 0.2                       # right after Skyfall moves, the pointer is still settling
    AFTER_PROMPT_S = 1.2                # after Allow / Deny the user's hand is still on the mouse

    def __init__(self, inp: InputController, on_takeover: Callable[[], None] | None = None,
                 pos: Callable[[], tuple[int, int] | None] | None = None,
                 foreground: Callable[[], int] | None = None, snap_to: bool | None = None) -> None:
        self.inp = inp
        self.on_takeover = on_takeover
        self._pos = pos or cursor_pos
        self._foreground = foreground or foreground_window
        self._snap_to = snap_to
        self._last_fg = 0
        self._stop = threading.Event()
        self._paused = 0
        # Early start: True while the talk key/button that started the task is still held. Your hand on
        # the mouse button you talk with is not a takeover; nothing is compared until you let go.
        self.hold_while: Callable[[], bool] | None = None
        self._settle_until = 0.0
        self._baseline: tuple[int, int] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        TAKEOVER_EVENT.clear()
        self._stop.clear()
        self._baseline = self._pos()
        self.inp.expected_pos = None
        if self._snap_to is None:
            self._snap_to = snap_to_default_button()
        if self._snap_to:
            self._last_fg = self._safe_foreground()
        self._thread = threading.Thread(target=self._loop, name="cursor-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
            self._thread = None

    def pause(self) -> None:
        """While the user is meant to use the mouse (an Allow / Deny prompt)."""
        self._paused += 1

    def resume(self) -> None:
        self._paused = max(0, self._paused - 1)
        if not self._paused:
            self._baseline = self._pos()
            self.inp.expected_pos = None
            self._settle_until = time.monotonic() + self.AFTER_PROMPT_S

    def _safe_foreground(self) -> int:
        try:
            return int(self._foreground() or 0)
        except Exception:  # noqa: BLE001
            return 0

    def _rebaseline(self, pos: tuple[int, int] | None) -> None:
        self._baseline = pos
        self.inp.expected_pos = None

    def check(self) -> bool:
        """One poll. True if the user has taken over."""
        if self._paused or time.monotonic() - self.inp.moved_at < self.GRACE_S:
            return False
        pos = self._pos()
        if pos is None:
            return False                 # the secure desktop (UAC, lock screen): nothing to compare
        if self.hold_while is not None:
            try:
                held = bool(self.hold_while())
            except Exception:  # noqa: BLE001
                held = False
            if held:
                self._rebaseline(pos)    # follow the hand until the talk turn ends
                return False
        if time.monotonic() < self._settle_until:
            self._rebaseline(pos)        # just answered a prompt: follow the hand until it rests
            return False
        if self._snap_to:
            # With "Snap To default button" on, Windows itself moves the pointer onto each new
            # dialog's button: a new window in front re-anchors instead of counting as the user.
            fg = self._safe_foreground()
            if fg and fg != self._last_fg:
                self._last_fg = fg
                self._rebaseline(pos)
                return False
        ref = self.inp.expected_pos or self._baseline
        if ref is None:
            self._rebaseline(pos)        # no reference yet (it couldn't be read at the start)
            return False
        x, y = pos
        return abs(x - ref[0]) + abs(y - ref[1]) > self.THRESHOLD_PX

    def _loop(self) -> None:
        while not self._stop.wait(self.POLL_S):
            try:
                if self.check():
                    TAKEOVER_EVENT.set()
                    if self.on_takeover is not None:
                        self.on_takeover()
                    return
            except Exception:
                log.debug("cursor watch failed", exc_info=True)
                return


def set_click_through(hwnd: int, enable: bool) -> None:
    """Toggle WS_EX_TRANSPARENT: clicks pass straight through to whatever is underneath."""
    if not IS_WINDOWS or not hwnd:
        return
    style = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
    style = (style | WS_EX_TRANSPARENT | WS_EX_LAYERED) if enable else (style & ~WS_EX_TRANSPARENT)
    user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style)


def front_signature() -> tuple[int, str]:
    """(window, title) in front: changes when an app comes up, and when a browser opens a new tab."""
    if not IS_WINDOWS:
        return 0, ""
    hwnd = foreground_window()
    return hwnd, (window_title(hwnd) if hwnd else "")


# Window classes of browsers and Chromium/Electron apps: their text boxes are web content, where writing a value
# through accessibility does not tell the page's own scripts (typing must be real key presses there).
WEB_WINDOW_CLASSES = ("Chrome_WidgetWin", "MozillaWindowClass", "ApplicationFrameWindow")


def window_class(hwnd: int) -> str:
    if not IS_WINDOWS or not hwnd:
        return ""
    buf = ctypes.create_unicode_buffer(96)
    user32.GetClassNameW(hwnd, buf, 96)
    return buf.value


def is_web_surface(hwnd: int) -> bool:
    """Is this a browser or an Electron-style app, where text boxes are web content?"""
    return window_class(hwnd).startswith(WEB_WINDOW_CLASSES)


def root_window(hwnd: int) -> int:
    if not IS_WINDOWS or not hwnd:
        return 0
    return int(user32.GetAncestor(hwnd, 2) or 0)                   # GA_ROOT


def top_window_at(x: int, y: int) -> int:
    """The top-level window that would receive a click at (x, y) (click-through windows are skipped)."""
    if not IS_WINDOWS:
        return 0
    return root_window(int(user32.WindowFromPoint(wintypes.POINT(int(x), int(y))) or 0))


def window_pid(hwnd: int) -> int:
    if not IS_WINDOWS or not hwnd:
        return 0
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


def foreground_process() -> str:
    """Exe name (lower case, no .exe) of the window in front."""
    if not IS_WINDOWS:
        return ""
    try:
        return os.path.basename(window_process_name(foreground_window())).lower().removesuffix(".exe")
    except Exception:  # noqa: BLE001
        return ""


def set_no_activate(hwnd: int, enable: bool) -> None:
    """Toggle WS_EX_NOACTIVATE so clicking the overlay never steals focus."""
    if not IS_WINDOWS:
        return
    style = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
    style = (style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW) if enable else (style & ~WS_EX_NOACTIVATE)
    user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style)


# =============================================================================
# Key names -> virtual-key codes
# =============================================================================
VK: dict[str, int] = {
    "backspace": 0x08, "tab": 0x09, "clear": 0x0C, "enter": 0x0D, "return": 0x0D,
    "shift": 0x10, "ctrl": 0x11, "control": 0x11, "alt": 0x12, "menu": 0x12,
    "pause": 0x13, "capslock": 0x14, "esc": 0x1B, "escape": 0x1B, "space": 0x20,
    "pageup": 0x21, "pgup": 0x21, "pagedown": 0x22, "pgdn": 0x22, "end": 0x23, "home": 0x24,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "printscreen": 0x2C, "prtsc": 0x2C, "insert": 0x2D, "ins": 0x2D, "delete": 0x2E, "del": 0x2E,
    "win": 0x5B, "lwin": 0x5B, "rwin": 0x5C, "super": 0x5B, "cmd": 0x5B, "meta": 0x5B,
    "apps": 0x5D, "contextmenu": 0x5D,
    "numpad0": 0x60, "numpad1": 0x61, "numpad2": 0x62, "numpad3": 0x63, "numpad4": 0x64,
    "numpad5": 0x65, "numpad6": 0x66, "numpad7": 0x67, "numpad8": 0x68, "numpad9": 0x69,
    "multiply": 0x6A, "add": 0x6B, "separator": 0x6C, "subtract": 0x6D, "decimal": 0x6E, "divide": 0x6F,
    "numlock": 0x90, "scrolllock": 0x91,
    "lshift": 0xA0, "rshift": 0xA1, "lctrl": 0xA2, "rctrl": 0xA3, "lalt": 0xA4, "ralt": 0xA5,
    "browserback": 0xA6, "browserforward": 0xA7, "browserrefresh": 0xA8,
    "volumemute": 0xAD, "volumedown": 0xAE, "volumeup": 0xAF,
    "medianext": 0xB0, "mediaprev": 0xB1, "mediastop": 0xB2, "mediaplaypause": 0xB3,
    "plus": 0xBB, "comma": 0xBC, "minus": 0xBD, "period": 0xBE,
}
for _i in range(1, 25):
    VK[f"f{_i}"] = 0x6F + _i
for _c in "abcdefghijklmnopqrstuvwxyz":
    VK[_c] = ord(_c.upper())
for _d in "0123456789":
    VK[_d] = ord(_d)

_EXTENDED_VKS = {
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2C, 0x2D, 0x2E, 0x5B, 0x5C, 0x5D,
    0x6F, 0x90, 0xA3, 0xA5, 0xA6, 0xA7, 0xA8, 0xAD, 0xAE, 0xAF, 0xB0, 0xB1, 0xB2, 0xB3,
}
_MODIFIER_VKS = {0x10, 0x11, 0x12, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5}
_ALIASES = {"control": "ctrl", "return": "enter", "escape": "esc", "del": "delete", "windows": "win",
            "option": "alt", "pgup": "pageup", "pgdn": "pagedown", "page_up": "pageup",
            "page_down": "pagedown", "arrowup": "up", "arrowdown": "down", "arrowleft": "left",
            "arrowright": "right", "spacebar": "space", "bksp": "backspace"}


def normalize_key_name(name: str) -> str:
    key = name.strip().lower().replace(" ", "")
    return _ALIASES.get(key, key)


def vk_for(name: str) -> int:
    """Resolve a key name (or single printable character) to a virtual-key code."""
    key = normalize_key_name(name)
    if key in VK:
        return VK[key]
    if key.startswith("vk") and key[2:].isdigit() and 0 < int(key[2:]) < 256:
        return int(key[2:])                       # raw code from an unusual key (some push-to-talk devices)
    if len(name) == 1 and IS_WINDOWS:
        res = user32.VkKeyScanW(name)
        if res != -1:
            return res & 0xFF
    raise ValueError(f"Unknown key name: {name!r}")


def is_modifier(name: str) -> bool:
    try:
        return vk_for(name) in _MODIFIER_VKS
    except ValueError:
        return False


# =============================================================================
# SendInput primitives
# =============================================================================
def _key_input(vk: int, up: bool, unicode_char: int | None = None) -> INPUT:
    inp = INPUT()
    inp.type = INPUT_KEYBOARD
    if unicode_char is not None:
        inp.ki.wVk = 0
        inp.ki.wScan = unicode_char
        inp.ki.dwFlags = KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if up else 0)
    else:
        scan = user32.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC_EX) if IS_WINDOWS else 0
        flags = KEYEVENTF_KEYUP if up else 0
        if vk in _EXTENDED_VKS or (scan & 0xFF00) == 0xE000:
            flags |= KEYEVENTF_EXTENDEDKEY
        inp.ki.wVk = vk
        inp.ki.wScan = scan & 0xFF
        inp.ki.dwFlags = flags
    inp.ki.time = 0
    inp.ki.dwExtraInfo = SKYFALL_EXTRA_INFO
    return inp


def _mouse_input(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> INPUT:
    inp = INPUT()
    inp.type = INPUT_MOUSE
    inp.mi.dx = dx
    inp.mi.dy = dy
    inp.mi.mouseData = data & 0xFFFFFFFF  # wheel deltas are signed; DWORD wants two's complement
    inp.mi.dwFlags = flags
    inp.mi.time = 0
    inp.mi.dwExtraInfo = SKYFALL_EXTRA_INFO
    return inp


def _send(inputs: Sequence[INPUT]) -> None:
    _require_windows()
    if not inputs:
        return
    arr = (INPUT * len(inputs))(*inputs)
    sent = user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))
    if sent != len(inputs):
        err = ctypes.get_last_error()
        raise InputBlockedError(
            err, f"SendInput injected {sent}/{len(inputs)} events (error {err}). The target window is "
                 "probably elevated (UIPI) or the secure desktop (UAC / Ctrl+Alt+Del) is active. "
                 "Run Claude-Skyfall as administrator to control elevated apps.")


_BUTTONS = {
    "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
    "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
    "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
}


class InputController:
    """Thread-safe SendInput wrapper. All coordinates are physical virtual-desktop pixels."""

    def __init__(self, type_chunk_chars: int = 24, drag_steps: int = 18) -> None:
        self._lock = threading.RLock()
        self._held_keys: list[int] = []
        self._held_buttons: set[str] = set()
        self.type_chunk_chars = type_chunk_chars
        self.drag_steps = drag_steps
        self.expected_pos: tuple[int, int] | None = None
        self.moved_at = 0.0

    # ---------------------------------------------------------------- utils
    @staticmethod
    def check_abort() -> None:
        if ABORT_EVENT.is_set():
            raise AbortedError("Stopped by kill switch")
        if TAKEOVER_EVENT.is_set():
            raise TookOverError("You moved the mouse")

    @staticmethod
    def _sleep(ms: float) -> None:
        """Abort-aware sleep."""
        if ms > 0 and ABORT_EVENT.wait(ms / 1000.0):
            raise AbortedError("Stopped by kill switch")
        if TAKEOVER_EVENT.is_set():
            raise TookOverError("You moved the mouse")

    @staticmethod
    def wait_for_physical_modifiers_released(timeout_s: float = 1.5) -> bool:
        """Never inject while the user still physically holds Ctrl/Shift/Alt/Win.

        Right after a Ctrl+Shift+Space voice command the user's fingers may still
        be on the modifiers; typing "hello" then would fire Ctrl+Shift+H...
        """
        if not IS_WINDOWS:
            return True
        deadline = time.monotonic() + timeout_s
        while _mods_down():
            if ABORT_EVENT.is_set():
                raise AbortedError("Stopped by kill switch")
            if time.monotonic() > deadline:
                return False
            time.sleep(0.015)
        return True

    # ---------------------------------------------------------------- mouse
    def move(self, x: float, y: float) -> tuple[int, int]:
        self.check_abort()
        vs = virtual_screen()
        px, py = clamp_to_screen(x, y, vs)
        ax, ay = to_absolute(px, py, vs)
        with self._lock:
            self.expected_pos = (px, py)         # where Skyfall put the pointer (CursorWatch compares)
            self.moved_at = time.monotonic()
            _send([_mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
                                | MOUSEEVENTF_MOVE_NOCOALESCE, ax, ay)])
            # Normalised coordinates can round by a pixel on very wide desktops; snap exactly.
            pos = cursor_pos()
            if pos is not None and pos != (px, py):
                user32.SetCursorPos(px, py)
            self.moved_at = time.monotonic()
        return px, py

    def button(self, button: str, down: bool) -> None:
        flags = _BUTTONS[button][0 if down else 1]
        with self._lock:
            _send([_mouse_input(flags)])
            if down:
                self._held_buttons.add(button)
            else:
                self._held_buttons.discard(button)

    def click(self, x: float, y: float, button: str = "left", count: int = 1,
              modifiers: Iterable[str] = ()) -> tuple[int, int]:
        mods = [vk_for(m) for m in modifiers]
        with self._lock:
            px, py = self.move(x, y)
            self._sleep(8)
            for vk in mods:
                self._key(vk, up=False)
            try:
                down, up = _BUTTONS[button]
                interval = min(60, int(user32.GetDoubleClickTime()) // 4)
                for i in range(count):
                    self.check_abort()
                    _send([_mouse_input(down), _mouse_input(up)])
                    if i + 1 < count:
                        time.sleep(interval / 1000.0)
            finally:
                for vk in reversed(mods):
                    self._key(vk, up=True)
        return px, py

    def drag(self, x1: float, y1: float, x2: float, y2: float, button: str = "left",
             duration_ms: int = 300) -> None:
        with self._lock:
            self.move(x1, y1)
            self._sleep(20)
            self.button(button, down=True)
            try:
                steps = max(2, self.drag_steps)
                for i in range(1, steps + 1):
                    t = i / steps
                    ease = t * t * (3 - 2 * t)  # smoothstep: apps see a natural drag
                    self.move(x1 + (x2 - x1) * ease, y1 + (y2 - y1) * ease)
                    self._sleep(duration_ms / steps)
                self._sleep(30)
            finally:
                self.button(button, down=False)

    def scroll(self, x: float | None, y: float | None, direction: str, amount: int = 3) -> None:
        with self._lock:
            if x is not None and y is not None:
                self.move(x, y)
                self._sleep(10)
            sign = {"up": 1, "down": -1, "left": -1, "right": 1}[direction]
            flag = MOUSEEVENTF_HWHEEL if direction in ("left", "right") else MOUSEEVENTF_WHEEL
            for _ in range(max(1, int(amount))):
                self.check_abort()
                _send([_mouse_input(flag, data=sign * WHEEL_DELTA)])
                time.sleep(0.012)

    # ------------------------------------------------------------- keyboard
    def _key(self, vk: int, up: bool) -> None:
        _send([_key_input(vk, up)])
        if up:
            if vk in self._held_keys:
                self._held_keys.remove(vk)
        else:
            self._held_keys.append(vk)

    def key_down(self, name: str) -> None:
        with self._lock:
            self.check_abort()
            self._key(vk_for(name), up=False)

    def key_up(self, name: str) -> None:
        with self._lock:
            self._key(vk_for(name), up=True)

    def hotkey(self, keys: Sequence[str], hold_ms: int = 0) -> None:
        """Press ``keys`` in order, release in reverse - e.g. ["ctrl", "shift", "esc"]."""
        vks = [vk_for(k) for k in keys]
        if not vks:
            return
        with self._lock:
            self.check_abort()
            pressed: list[int] = []
            try:
                for vk in vks:
                    self._key(vk, up=False)
                    pressed.append(vk)
                    time.sleep(0.006)
                if hold_ms:
                    self._sleep(hold_ms)
            finally:
                for vk in reversed(pressed):
                    self._key(vk, up=True)
                    time.sleep(0.004)

    def type_text(self, text: str, interval_ms: int = 0) -> None:
        """Layout-independent typing via KEYEVENTF_UNICODE (handles emoji / surrogate pairs)."""
        chunk: list[INPUT] = []

        def flush() -> None:
            if chunk:
                _send(chunk)
                chunk.clear()
                time.sleep(0.004 if not interval_ms else interval_ms / 1000.0)

        with self._lock:
            pending_chars = 0
            for ch in text.replace("\r\n", "\n").replace("\r", "\n"):
                self.check_abort()
                if ch == "\n":
                    flush()
                    _send([_key_input(0x0D, False), _key_input(0x0D, True)])
                    pending_chars = 0
                    continue
                if ch == "\t":
                    flush()
                    _send([_key_input(0x09, False), _key_input(0x09, True)])
                    pending_chars = 0
                    continue
                units = ch.encode("utf-16-le")
                for i in range(0, len(units), 2):
                    code = int.from_bytes(units[i:i + 2], "little")
                    chunk.append(_key_input(0, False, unicode_char=code))
                    chunk.append(_key_input(0, True, unicode_char=code))
                pending_chars += 1
                if pending_chars >= self.type_chunk_chars or interval_ms:
                    flush()
                    pending_chars = 0
            flush()

    def held_modifiers(self) -> set[str]:
        """Modifiers Skyfall is already holding when the next key is pressed."""
        with self._lock:
            return {name for name in ("shift", "lshift", "rshift", "alt", "lalt", "ralt", "ctrl", "lctrl", "rctrl")
                    if VK[name] in self._held_keys}

    def release_all(self) -> None:
        """Release anything we still hold - called after an abort mid-drag / mid-hotkey."""
        with self._lock:
            for vk in reversed(list(self._held_keys)):
                try:
                    _send([_key_input(vk, True)])
                except OSError:
                    pass
            self._held_keys.clear()
            for button in list(self._held_buttons):
                try:
                    _send([_mouse_input(_BUTTONS[button][1])])
                except OSError:
                    pass
            self._held_buttons.clear()


# =============================================================================
# Global hotkeys (one low-level keyboard hook for everything)
# =============================================================================
def parse_hotkey(spec: str) -> tuple[frozenset[str], int]:
    parts = [normalize_key_name(p) for p in spec.split("+") if p.strip()]
    mods = frozenset(p for p in parts[:-1])
    for m in mods:
        if m not in ("ctrl", "shift", "alt", "win"):
            raise ValueError(f"Unsupported modifier {m!r} in hotkey {spec!r}")
    return mods, vk_for(parts[-1])


# ---- the talk trigger: a key combo, one dedicated key, a mouse button, or the mic's own switch
MOUSE_TALK_BUTTONS = {"mouse4": 1, "mouse5": 2, "mousemiddle": 3}    # XBUTTON1, XBUTTON2, middle
MIC_SWITCH = "micswitch"
_TYPING_VKS = {0x08, 0x09, 0x0D, 0x1B, 0x20} | set(range(0x30, 0x3A)) | set(range(0x41, 0x5B))
_MOD_ORDER = ("ctrl", "shift", "alt", "win")


def parse_talk_binding(spec: str) -> tuple[str, frozenset[str], int]:
    """("keys", mods, vk) | ("mouse", {}, button) | ("micswitch", {}, 0). Raises ValueError if unusable."""
    key = normalize_key_name(spec)
    if key == MIC_SWITCH:
        return "micswitch", frozenset(), 0
    if key in MOUSE_TALK_BUTTONS:
        return "mouse", frozenset(), MOUSE_TALK_BUTTONS[key]
    mods, vk = parse_hotkey(spec)
    if not mods and vk in _TYPING_VKS:
        raise ValueError(f"{spec!r} alone would stop you typing it - add Ctrl/Shift/Alt or pick another key")
    return "keys", mods, vk


def key_spec(mods: Iterable[str], vk: int) -> str:
    """Canonical spec for a captured key, e.g. ("ctrl",), 0x20 -> "ctrl+space"; unknown codes -> "vk135"."""
    names = {v: k for k, v in reversed(list(VK.items()))}        # first-listed name wins
    preferred = {0x0D: "enter", 0x1B: "esc", 0x11: "ctrl", 0x12: "alt", 0x5B: "win", 0x2E: "delete",
                 0x2D: "insert", 0x2C: "printscreen", 0x21: "pageup", 0x22: "pagedown"}
    name = preferred.get(vk) or names.get(vk) or f"vk{vk}"
    ordered = [m for m in _MOD_ORDER if m in set(mods)]
    return "+".join([*ordered, name])


_NICE = {"scrolllock": "Scroll Lock", "capslock": "Caps Lock", "numlock": "Num Lock", "printscreen": "Print Screen",
         "pageup": "Page Up", "pagedown": "Page Down", "lctrl": "Left Ctrl", "rctrl": "Right Ctrl",
         "lalt": "Left Alt", "ralt": "Right Alt", "lshift": "Left Shift", "rshift": "Right Shift",
         "apps": "Menu key", "mediaplaypause": "Play/Pause"}


def talk_binding_label(spec: str) -> str:
    key = normalize_key_name(spec)
    if key == MIC_SWITCH:
        return "your microphone's push-to-talk switch"
    labels = {"mouse4": "mouse button 4 (back)", "mouse5": "mouse button 5 (forward)",
              "mousemiddle": "the middle mouse button"}
    if key in labels:
        return labels[key]
    def nice(part: str) -> str:
        p = normalize_key_name(part)
        if p in _NICE:
            return _NICE[p]
        if p.startswith("vk") and p[2:].isdigit():
            return f"key code {p[2:]}"
        return p.upper() if len(p) <= 3 else p.capitalize()

    return "+".join(nice(p) for p in spec.split("+") if p.strip())


def _mods_down() -> frozenset[str]:
    def down(*vks: int) -> bool:
        return any(user32.GetAsyncKeyState(v) & 0x8000 for v in vks)

    held = set()
    if down(0x11, 0xA2, 0xA3):
        held.add("ctrl")
    if down(0x10, 0xA0, 0xA1):
        held.add("shift")
    if down(0x12, 0xA4, 0xA5):
        held.add("alt")
    if down(0x5B, 0x5C):
        held.add("win")
    return frozenset(held)


# message -> (is_down, button); 0 = an X button, read from mouseData
_MOUSE_TALK_MSGS = {0x0207: (True, 3), 0x0208: (False, 3), 0x020B: (True, 0), 0x020C: (False, 0)}


class GlobalHotkeys:
    """Hold-to-talk, command-bar and Esc-Esc kill switch on one WH_KEYBOARD_LL hook.

    The hook filter runs on pynput's hook thread and must return within a few
    milliseconds, so it only flips flags and enqueues callbacks; a dispatcher
    thread runs them. Hotkey keystrokes are suppressed so the space / enter
    never reaches the focused application.
    """

    def __init__(
        self,
        voice_hotkey: str,
        text_hotkey: str,
        kill_window_ms: int,
        on_voice_press: Callable[[], None],
        on_voice_release: Callable[[], None],
        on_text: Callable[[], None],
        on_kill: Callable[[], None],
        on_confirm: Callable[[bool], None],
    ) -> None:
        self._voice_kind, mods, code = parse_talk_binding(voice_hotkey)
        self._voice = (mods, code if self._voice_kind == "keys" else -1)
        self._voice_mouse = code if self._voice_kind == "mouse" else 0
        self._text = parse_hotkey(text_hotkey)
        self._mouse_listener = None
        self._swallow_mouse_up: set[int] = set()
        self._capture: Callable[[str | None], None] | None = None
        self._capture_mod = 0
        self._kill_window = kill_window_ms / 1000.0
        self._cb_voice_press = on_voice_press
        self._cb_voice_release = on_voice_release
        self._cb_text = on_text
        self._cb_kill = on_kill
        self._cb_confirm = on_confirm
        self._voice_active = False
        self._swallow_up: set[int] = set()
        self._esc_down = False
        self._last_esc = 0.0
        self.confirm_pending = threading.Event()
        self._queue: queue.Queue[Callable[[], None] | None] = queue.Queue()
        self._listener = None
        self._dispatcher: threading.Thread | None = None

    # The filter must never raise anything except pynput's SuppressException.
    def _filter(self, msg: int, data) -> bool:  # noqa: ANN001 - KBDLLHOOKSTRUCT
        if data.dwExtraInfo == SKYFALL_EXTRA_INFO:
            return False  # our own synthetic input: invisible to hotkeys
        vk = int(data.vkCode)
        is_down = msg in (WM_KEYDOWN, WM_SYSKEYDOWN)
        is_up = msg in (WM_KEYUP, WM_SYSKEYUP)

        if self._capture is not None and self._capture_key(vk, is_down, is_up):
            self._suppress()
            return False

        if is_up and vk in self._swallow_up:
            self._swallow_up.discard(vk)
            if vk == self._voice[1] and self._voice_active:
                self._voice_active = False
                self._queue.put(self._cb_voice_release)
            self._suppress()
            return False

        if is_down:
            mods = _mods_down()
            # ---- hold-to-talk
            if vk == self._voice[1] and (self._voice_active or self._voice[0] <= mods):
                if not self._voice_active:
                    self._voice_active = True
                    self._queue.put(self._cb_voice_press)
                self._swallow_up.add(vk)
                self._suppress()
                return False
            # ---- command bar
            if vk == self._text[1] and self._text[0] <= mods and not self.confirm_pending.is_set():
                self._swallow_up.add(vk)
                self._queue.put(self._cb_text)
                self._suppress()
                return False
            # ---- confirmation prompt: Enter = allow, Esc = deny
            if self.confirm_pending.is_set() and vk in (0x0D, 0x1B) and not mods:
                allow = vk == 0x0D
                self.confirm_pending.clear()
                self._queue.put(lambda: self._cb_confirm(allow))
                self._swallow_up.add(vk)
                if vk == 0x1B:
                    # That Esc answered the prompt (Deny / cancel the send): it doesn't count towards
                    # Esc-Esc, so a second Esc a moment later (e.g. to close a dialog) can't stop Skyfall.
                    self._last_esc = 0.0
                self._suppress()
                return False
            # ---- Esc-Esc kill switch (never suppressed: apps still get Esc)
            if vk == 0x1B and not self._esc_down:
                self._esc_down = True
                self._register_esc()
        elif is_up and vk == 0x1B:
            self._esc_down = False
        return False  # we never need pynput's on_press/on_release callbacks

    # ------------------------------------------------- talk button: capture & rebind
    def _capture_key(self, vk: int, is_down: bool, is_up: bool) -> bool:
        """Settings > Detect: report the next key. True = swallow this event."""
        if is_down and vk == 0x1B and not self._capture_mod:
            self._finish_capture(None)                        # Esc cancels
            self._swallow_up.add(vk)
            return True
        if is_down and vk in _MODIFIER_VKS:
            self._capture_mod = self._capture_mod or vk       # maybe a lone modifier (some pedals send one)
            return False
        if is_down:
            self._finish_capture(key_spec(_mods_down(), vk))
            self._swallow_up.add(vk)
            return True
        if is_up and vk == self._capture_mod:
            self._finish_capture(key_spec((), vk))           # a modifier pressed and released on its own
        return False

    def _finish_capture(self, spec: str | None, sync: bool = True) -> None:
        cb, self._capture, self._capture_mod = self._capture, None, 0
        if cb is not None:
            self._queue.put(lambda: cb(spec))
        if sync:
            self._queue.put(self._sync_mouse_hook)

    def capture_next(self, callback: Callable[[str | None], None]) -> None:
        """Report the next key, key combo or mouse button pressed (Esc or cancel_capture() -> None)."""
        self._capture_mod = 0
        self._capture = callback
        self._sync_mouse_hook(force=True)

    def cancel_capture(self) -> None:
        if self._capture is not None:
            self._finish_capture(None)

    def set_voice_hotkey(self, spec: str) -> None:
        """Rebind the talk trigger at once (no restart)."""
        kind, mods, code = parse_talk_binding(spec)
        if self._voice_active:
            self._voice_active = False
            self._queue.put(self._cb_voice_release)
        self._voice_kind = kind
        self._voice = (mods, code if kind == "keys" else -1)
        self._voice_mouse = code if kind == "mouse" else 0
        self._sync_mouse_hook()

    @property
    def voice_kind(self) -> str:
        return self._voice_kind

    # A low-level mouse hook only exists while a mouse button is the talk trigger (or during
    # Detect): every mouse move passes through it, so it is never installed otherwise.
    def _sync_mouse_hook(self, force: bool = False) -> None:
        want = force or self._voice_kind == "mouse" or self._capture is not None
        if want and self._mouse_listener is None and self._listener is not None:
            from pynput import mouse  # noqa: PLC0415

            self._mouse_listener = mouse.Listener(win32_event_filter=self._mouse_filter)
            self._mouse_listener.daemon = True
            self._mouse_listener.start()
        elif not want and self._mouse_listener is not None:
            self._mouse_listener.stop()
            self._mouse_listener = None

    def _mouse_filter(self, msg: int, data) -> bool:  # noqa: ANN001 - MSLLHOOKSTRUCT
        if msg == 0x0200 or msg not in _MOUSE_TALK_MSGS:      # moves and other buttons: straight through
            return False
        if data.dwExtraInfo == SKYFALL_EXTRA_INFO:
            return False
        down, button = _MOUSE_TALK_MSGS[msg]
        if button == 0:                                       # XBUTTON1 / XBUTTON2 from the high word
            button = (int(data.mouseData) >> 16) & 0xFFFF
        if down and self._capture is not None:
            # Keep the hook until this button's release is swallowed too (sync happens there).
            self._finish_capture({1: "mouse4", 2: "mouse5", 3: "mousemiddle"}.get(button), sync=False)
            self._swallow_mouse_up.add(button)
            self._suppress_mouse()
            return False
        if self._voice_kind == "mouse" and button == self._voice_mouse:
            if down and not self._voice_active:
                self._voice_active = True
                self._queue.put(self._cb_voice_press)
            elif not down and self._voice_active:
                self._voice_active = False
                self._queue.put(self._cb_voice_release)
            self._suppress_mouse()                            # e.g. don't also go "Back" in the browser
            return False
        if not down and button in self._swallow_mouse_up:
            self._swallow_mouse_up.discard(button)
            self._queue.put(self._sync_mouse_hook)
            self._suppress_mouse()
        return False

    def _suppress_mouse(self) -> None:
        if self._mouse_listener is not None:
            self._mouse_listener.suppress_event()

    def _register_esc(self) -> None:
        now = time.monotonic()
        if now - self._last_esc <= self._kill_window:
            self._last_esc = 0.0
            ABORT_EVENT.set()  # set synchronously - the fastest possible stop
            self._queue.put(self._cb_kill)
        else:
            self._last_esc = now

    def _suppress(self) -> None:
        if self._listener is not None:
            self._listener.suppress_event()  # raises pynput's SuppressException

    def _dispatch_loop(self) -> None:
        while True:
            fn = self._queue.get()
            if fn is None:
                return
            try:
                fn()
            except Exception:
                log.exception("hotkey callback failed")

    def start(self) -> None:
        _require_windows()
        from pynput import keyboard  # noqa: PLC0415 - Windows-only runtime dependency

        self._dispatcher = threading.Thread(target=self._dispatch_loop, name="hotkey-dispatch", daemon=True)
        self._dispatcher.start()
        self._listener = keyboard.Listener(win32_event_filter=self._filter)
        self._listener.daemon = True
        self._listener.start()
        self._listener.wait()
        self._sync_mouse_hook()
        log.info("global hotkeys active")

    def stop(self) -> None:
        if self._mouse_listener is not None:
            self._mouse_listener.stop()
            self._mouse_listener = None
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._queue.put(None)
