"""Quiet the PC's speakers while you hold the talk key, so they don't bleed into the mic.

Uses the Windows Core Audio endpoint volume of the default playback device
(IMMDeviceEnumerator -> IMMDevice -> IAudioEndpointVolume) through comtypes.
Modes:

    mute   mute the speakers while talking (most reliable)
    lower  lower them to DUCK_LEVEL, unless already quieter
    off    leave them alone

The previous state is written to a small marker file before anything changes,
so if Skyfall exits while you are talking, the next start puts it back.
All COM work runs on one dedicated thread.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

log = logging.getLogger("skyfall.duck")

DUCK_LEVEL = 0.12
MODES = ("mute", "lower", "off")


def _marker_path() -> Path:
    from user_settings import settings_dir  # noqa: PLC0415 - keep import light

    return settings_dir() / "audio_restore.json"


# ----------------------------------------------------------------------------- COM interfaces
if sys.platform == "win32":
    from ctypes import HRESULT, POINTER, c_float, c_int, c_uint, c_void_p
    from ctypes.wintypes import BOOL, DWORD, LPCWSTR

    import comtypes
    from comtypes import COMMETHOD, GUID, IUnknown

    CLSCTX_ALL = 23
    E_RENDER, E_MULTIMEDIA = 0, 1

    class IAudioEndpointVolume(IUnknown):
        _iid_ = GUID("{5CDF2C82-841E-4546-9722-0CF74078229A}")
        _methods_ = [  # noqa: RUF012 - comtypes declaration; vtable order matters
            COMMETHOD([], HRESULT, "RegisterControlChangeNotify", (["in"], c_void_p, "pNotify")),
            COMMETHOD([], HRESULT, "UnregisterControlChangeNotify", (["in"], c_void_p, "pNotify")),
            COMMETHOD([], HRESULT, "GetChannelCount", (["out"], POINTER(c_uint), "pnChannelCount")),
            COMMETHOD([], HRESULT, "SetMasterVolumeLevel",
                      (["in"], c_float, "fLevelDB"), (["in"], POINTER(GUID), "pguidEventContext")),
            COMMETHOD([], HRESULT, "SetMasterVolumeLevelScalar",
                      (["in"], c_float, "fLevel"), (["in"], POINTER(GUID), "pguidEventContext")),
            COMMETHOD([], HRESULT, "GetMasterVolumeLevel", (["out"], POINTER(c_float), "pfLevelDB")),
            COMMETHOD([], HRESULT, "GetMasterVolumeLevelScalar", (["out"], POINTER(c_float), "pfLevel")),
            COMMETHOD([], HRESULT, "SetChannelVolumeLevel", (["in"], c_uint, "nChannel"),
                      (["in"], c_float, "fLevelDB"), (["in"], POINTER(GUID), "pguidEventContext")),
            COMMETHOD([], HRESULT, "SetChannelVolumeLevelScalar", (["in"], c_uint, "nChannel"),
                      (["in"], c_float, "fLevel"), (["in"], POINTER(GUID), "pguidEventContext")),
            COMMETHOD([], HRESULT, "GetChannelVolumeLevel", (["in"], c_uint, "nChannel"),
                      (["out"], POINTER(c_float), "pfLevelDB")),
            COMMETHOD([], HRESULT, "GetChannelVolumeLevelScalar", (["in"], c_uint, "nChannel"),
                      (["out"], POINTER(c_float), "pfLevel")),
            COMMETHOD([], HRESULT, "SetMute", (["in"], BOOL, "bMute"), (["in"], POINTER(GUID), "pguidEventContext")),
            COMMETHOD([], HRESULT, "GetMute", (["out"], POINTER(BOOL), "pbMute")),
            COMMETHOD([], HRESULT, "GetVolumeStepInfo", (["out"], POINTER(c_uint), "pnStep"),
                      (["out"], POINTER(c_uint), "pnStepCount")),
            COMMETHOD([], HRESULT, "VolumeStepUp", (["in"], POINTER(GUID), "pguidEventContext")),
            COMMETHOD([], HRESULT, "VolumeStepDown", (["in"], POINTER(GUID), "pguidEventContext")),
            COMMETHOD([], HRESULT, "QueryHardwareSupport", (["out"], POINTER(DWORD), "pdwHardwareSupportMask")),
            COMMETHOD([], HRESULT, "GetVolumeRange", (["out"], POINTER(c_float), "pflVolumeMindB"),
                      (["out"], POINTER(c_float), "pflVolumeMaxdB"),
                      (["out"], POINTER(c_float), "pflVolumeIncrementdB")),
        ]

    class IMMDevice(IUnknown):
        _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
        _methods_ = [  # noqa: RUF012
            COMMETHOD([], HRESULT, "Activate", (["in"], POINTER(GUID), "iid"), (["in"], DWORD, "dwClsCtx"),
                      (["in"], c_void_p, "pActivationParams"), (["out"], POINTER(POINTER(IUnknown)), "ppInterface")),
            COMMETHOD([], HRESULT, "OpenPropertyStore", (["in"], DWORD, "stgmAccess"),
                      (["out"], POINTER(c_void_p), "ppProperties")),
            COMMETHOD([], HRESULT, "GetId", (["out"], POINTER(LPCWSTR), "ppstrId")),
            COMMETHOD([], HRESULT, "GetState", (["out"], POINTER(DWORD), "pdwState")),
        ]

    class IMMDeviceEnumerator(IUnknown):
        _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
        _methods_ = [  # noqa: RUF012
            COMMETHOD([], HRESULT, "EnumAudioEndpoints", (["in"], c_int, "dataFlow"), (["in"], DWORD, "dwStateMask"),
                      (["out"], POINTER(c_void_p), "ppDevices")),
            COMMETHOD([], HRESULT, "GetDefaultAudioEndpoint", (["in"], c_int, "dataFlow"), (["in"], c_int, "role"),
                      (["out"], POINTER(POINTER(IMMDevice)), "ppEndpoint")),
            COMMETHOD([], HRESULT, "GetDevice", (["in"], LPCWSTR, "pwstrId"),
                      (["out"], POINTER(POINTER(IMMDevice)), "ppDevice")),
            COMMETHOD([], HRESULT, "RegisterEndpointNotificationCallback", (["in"], c_void_p, "pClient")),
            COMMETHOD([], HRESULT, "UnregisterEndpointNotificationCallback", (["in"], c_void_p, "pClient")),
        ]

    CLSID_MMDeviceEnumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")

    def _endpoint_volume() -> Any:
        enum = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, IMMDeviceEnumerator, CLSCTX_ALL)
        device = enum.GetDefaultAudioEndpoint(E_RENDER, E_MULTIMEDIA)
        unk = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        return unk.QueryInterface(IAudioEndpointVolume)


class AudioDucker:
    """duck() on talk-key press, restore() on release. Both return immediately."""

    def __init__(self, mode: str = "mute", max_hold_s: float = 32.0) -> None:
        self.mode = mode if mode in MODES else "mute"
        self.max_hold_s = max_hold_s
        self._failsafe: threading.Timer | None = None
        self.enabled = sys.platform == "win32" and self.mode != "off"
        self._saved: dict[str, Any] | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audio-duck",
                                        initializer=self._init_com) if self.enabled else None
        if self.enabled:
            self._pool.submit(self._restore_from_marker)

    @staticmethod
    def _init_com() -> None:
        import comtypes  # noqa: PLC0415

        comtypes.CoInitialize()

    def _submit(self, fn: Any) -> Future | None:
        if self._pool is None:
            return None
        return self._pool.submit(self._guard, fn)

    @staticmethod
    def _guard(fn: Any) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - audio control must never break voice input
            log.warning("system audio control failed: %s", exc)

    def duck(self) -> None:
        if self._pool is None:
            return
        self._submit(self._duck)
        # Failsafe: never leave the speakers down if a key release is missed.
        self._cancel_failsafe()
        self._failsafe = threading.Timer(self.max_hold_s, self.restore)
        self._failsafe.daemon = True
        self._failsafe.start()

    def restore(self) -> Future | None:
        self._cancel_failsafe()
        return self._submit(self._restore)

    def _cancel_failsafe(self) -> None:
        timer, self._failsafe = self._failsafe, None
        if timer is not None:
            timer.cancel()

    def close(self) -> None:
        if self._pool is not None:
            fut = self.restore()
            if fut is not None:
                try:
                    fut.result(timeout=2)
                except Exception:  # noqa: BLE001
                    pass
            self._pool.shutdown(wait=False)
            self._pool = None

    # -------------------------------------------------------------- COM thread
    def _duck(self) -> None:
        if self._saved is not None:
            return
        vol = _endpoint_volume()
        saved = {"mode": self.mode, "mute": bool(vol.GetMute()), "level": float(vol.GetMasterVolumeLevelScalar())}
        if self.mode == "mute" and saved["mute"]:
            return                                 # already muted: nothing to undo later
        if self.mode == "lower" and saved["level"] <= DUCK_LEVEL:
            return
        _write_marker(saved)
        self._saved = saved
        if self.mode == "mute":
            vol.SetMute(True, None)
        else:
            vol.SetMasterVolumeLevelScalar(DUCK_LEVEL, None)

    def _restore(self) -> None:
        saved, self._saved = self._saved, None
        if saved is None:
            return
        _apply(_endpoint_volume(), saved)
        _clear_marker()

    def _restore_from_marker(self) -> None:
        """Undo a duck left behind by a crash or a forced quit."""
        try:
            saved = json.loads(_marker_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(saved, dict):
            _apply(_endpoint_volume(), saved)
            log.info("restored system audio left ducked by a previous session")
        _clear_marker()


def _apply(vol: Any, saved: dict[str, Any]) -> None:
    if saved.get("mode") == "mute":
        if not saved.get("mute", False):
            vol.SetMute(False, None)
    else:
        current = float(vol.GetMasterVolumeLevelScalar())
        # Only put the level back if the user hasn't changed it while we held it down.
        if abs(current - DUCK_LEVEL) < 0.02:
            vol.SetMasterVolumeLevelScalar(float(saved.get("level", current)), None)


def _write_marker(saved: dict[str, Any]) -> None:
    path = _marker_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved), encoding="utf-8")


def _clear_marker() -> None:
    try:
        _marker_path().unlink()
    except FileNotFoundError:
        pass
