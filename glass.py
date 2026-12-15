"""Frosted-glass (acrylic) backgrounds from Windows' compositor.

Two mechanisms, because the overlay and the Settings window are different kinds of window:

* The floating capsule is a frameless, per-pixel-transparent (layered) window. DWM's
  documented backdrops don't apply to those, so it uses the accent policy that the
  Windows shell's own flyouts use (``SetWindowCompositionAttribute``): acrylic blur on
  Windows 10 1803+ / 11, plain blur as a fallback. The blur fills the window region,
  so the overlay keeps its region equal to the capsule's shape.
* The Settings window is a normal framed window, so it gets the documented Windows 11
  22H2+ system backdrop (``DWMWA_SYSTEMBACKDROP_TYPE`` = acrylic) behind a transparent
  client area.

Every function returns whether it worked; callers keep their solid look when it didn't,
and nothing here runs unless Windows' "Transparency effects" setting is on.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes

log = logging.getLogger("skyfall.glass")

ACCENT_DISABLED = 0
ACCENT_ENABLE_BLURBEHIND = 3
ACCENT_ENABLE_ACRYLICBLURBEHIND = 4
WCA_ACCENT_POLICY = 19
DWMWA_SYSTEMBACKDROP_TYPE = 38
DWMSBT_TRANSIENTWINDOW = 3          # acrylic
DWMSBT_MAINWINDOW = 2               # mica


class _AccentPolicy(ctypes.Structure):
    _fields_ = [("AccentState", ctypes.c_int), ("AccentFlags", ctypes.c_int),
                ("GradientColor", ctypes.c_uint), ("AnimationId", ctypes.c_int)]


class _CompositionData(ctypes.Structure):
    _fields_ = [("Attribute", ctypes.c_int), ("Data", ctypes.c_void_p), ("SizeOfData", ctypes.c_size_t)]


class _Margins(ctypes.Structure):
    _fields_ = [("left", ctypes.c_int), ("right", ctypes.c_int), ("top", ctypes.c_int), ("bottom", ctypes.c_int)]


def windows_build() -> int:
    if sys.platform != "win32":
        return 0
    return int(sys.getwindowsversion().build)


def transparency_enabled() -> bool:
    """Windows Settings > Personalization > Colors > Transparency effects."""
    if sys.platform != "win32":
        return False
    try:
        import winreg  # noqa: PLC0415

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            return bool(winreg.QueryValueEx(key, "EnableTransparency")[0])
    except OSError:
        return True                 # the default when the value is missing


def overlay_glass_supported() -> bool:
    return windows_build() >= 17134 and transparency_enabled()      # Windows 10 1803+


def window_backdrop_supported() -> bool:
    return windows_build() >= 22621 and transparency_enabled()      # Windows 11 22H2+


def _abgr(r: int, g: int, b: int, a: int) -> int:
    return (a << 24) | (b << 16) | (g << 8) | r


def set_blur(hwnd: int, on: bool, tint: tuple[int, int, int, int] = (16, 16, 20, 2)) -> bool:
    """Blur what is behind ``hwnd`` (inside its window region). ``tint`` is RGBA over the blur."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        fn = ctypes.windll.user32.SetWindowCompositionAttribute
        fn.argtypes = (wintypes.HWND, ctypes.POINTER(_CompositionData))
        fn.restype = wintypes.BOOL
    except (AttributeError, OSError):
        return False
    states = [ACCENT_ENABLE_ACRYLICBLURBEHIND, ACCENT_ENABLE_BLURBEHIND] if on else [ACCENT_DISABLED]
    for state in states:
        policy = _AccentPolicy(state, 0, _abgr(*tint), 0)
        data = _CompositionData(WCA_ACCENT_POLICY, ctypes.cast(ctypes.pointer(policy), ctypes.c_void_p),
                                ctypes.sizeof(policy))
        if fn(hwnd, ctypes.byref(data)):
            return True
    log.debug("window blur unavailable")
    return False


def set_window_backdrop(hwnd: int, kind: int = DWMSBT_TRANSIENTWINDOW) -> bool:
    """Windows 11 22H2+ acrylic (or mica) behind a framed window's whole client area."""
    if not window_backdrop_supported() or not hwnd:
        return False
    try:
        dwm = ctypes.windll.dwmapi
        margins = _Margins(-1, -1, -1, -1)
        if dwm.DwmExtendFrameIntoClientArea(wintypes.HWND(hwnd), ctypes.byref(margins)) != 0:
            return False
        value = ctypes.c_int(kind)
        return dwm.DwmSetWindowAttribute(wintypes.HWND(hwnd), DWMWA_SYSTEMBACKDROP_TYPE,
                                         ctypes.byref(value), ctypes.sizeof(value)) == 0
    except OSError:
        return False
