"""Persistent user settings, start-with-Windows, and the Claude sign-in helpers.

Settings live in %APPDATA%\\Claude-Skyfall\\settings.json (outside the install
folder, so updates and reinstalls keep them). Only SkyfallConfig field names are
read back, by config.load_config().
"""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

log = logging.getLogger("skyfall.settings")

IS_WINDOWS = sys.platform == "win32"
APP_NAME = "Claude-Skyfall"
ROOT = Path(__file__).resolve().parent
CREATE_NO_WINDOW = 0x08000000
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
ANT_RELEASES_API = "https://api.github.com/repos/anthropics/anthropic-cli/releases/latest"
ANT_FALLBACK_URL = ("https://github.com/anthropics/anthropic-cli/releases/download/v2.20.0/"
                    "ant_2.20.0_windows_{arch}.zip")


# ----------------------------------------------------------------------------- settings.json
def settings_dir() -> Path:
    if IS_WINDOWS and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / APP_NAME
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "claude-skyfall"


def settings_path() -> Path:
    return settings_dir() / "settings.json"


def load_settings() -> dict[str, Any]:
    path = settings_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log.warning("could not read %s (%s) - using defaults", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(values: dict[str, Any]) -> None:
    """Merge `values` into settings.json (atomic write)."""
    data = load_settings()
    data.update(values)
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


# ----------------------------------------------------------------------------- launching
def gui_command() -> list[str]:
    """The console-less command that starts Skyfall: pythonw.exe skyfall.pyw."""
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    if IS_WINDOWS and pythonw.exists():
        exe = pythonw
    return [str(exe), str(ROOT / "skyfall.pyw")]


def start_with_windows() -> bool:
    if not IS_WINDOWS:
        return False
    import winreg  # noqa: PLC0415 - Windows only

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            winreg.QueryValueEx(key, APP_NAME)
            return True
    except OSError:
        return False


def set_start_with_windows(enabled: bool) -> None:
    if not IS_WINDOWS:
        return
    import winreg  # noqa: PLC0415

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        if enabled:
            winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, subprocess.list2cmdline(gui_command()))
        else:
            try:
                winreg.DeleteValue(key, APP_NAME)
            except FileNotFoundError:
                pass


# ----------------------------------------------------------------------------- Claude sign-in
def _user_env(name: str) -> str | None:
    if not IS_WINDOWS:
        return None
    import winreg  # noqa: PLC0415

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
            return str(value) or None
    except OSError:
        return None


def find_ant() -> str | None:
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "ant" / "ant.exe"
    if os.environ.get("LOCALAPPDATA") and local.exists():
        return str(local)
    from shutil import which  # noqa: PLC0415

    return which("ant")


def _run_hidden(args: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": timeout}
    if IS_WINDOWS:
        kwargs["creationflags"] = CREATE_NO_WINDOW
    return subprocess.run(args, check=False, **kwargs)  # noqa: S603 - fixed argv, no shell


def credential_status() -> str | None:
    """How Skyfall will authenticate: 'api_key', 'profile', ... or None when not connected.

    Also copies an API key saved in the user environment into this process, so a key
    saved after Skyfall's parent process started is still picked up.
    """
    if not os.environ.get("ANTHROPIC_API_KEY"):
        key = _user_env("ANTHROPIC_API_KEY")
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return "api_key"
    ant = find_ant()
    if not ant:
        return None
    try:
        # `ant auth status` exits 0 even when signed out; the credential it names is the signal.
        out = _run_hidden([ant, "auth", "status", "--transform", "credential", "--raw-output"], 15)
    except (OSError, subprocess.SubprocessError):
        return None
    value = out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else ""
    return value if value and value != "null" else None


def describe_credential(status: str | None) -> str:
    return {
        None: "Not connected",
        "api_key": "Connected with an API key",
        "profile": "Connected (browser sign-in)",
    }.get(status, f"Connected ({status})")


def install_ant() -> str:
    """Download the Anthropic CLI to %LOCALAPPDATA%\\Programs\\ant and return ant.exe's path."""
    arch = "arm64" if os.environ.get("PROCESSOR_ARCHITECTURE", "").upper() == "ARM64" else "amd64"
    url = ANT_FALLBACK_URL.format(arch=arch)
    try:
        with urllib.request.urlopen(ANT_RELEASES_API, timeout=20) as resp:
            release = json.load(resp)
        for asset in release.get("assets", []):
            if str(asset.get("name", "")).endswith(f"_windows_{arch}.zip"):
                url = asset["browser_download_url"]
                break
    except (OSError, ValueError) as exc:
        log.info("release lookup failed (%s) - using %s", exc, url)
    with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 - https GitHub release URL
        payload = resp.read()
    dest_dir = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Programs" / "ant"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "ant.exe"
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        member = next((n for n in zf.namelist() if n.rsplit("/", 1)[-1].lower() == "ant.exe"), None)
        if member is None:
            raise RuntimeError("ant.exe was not in the download")
        dest.write_bytes(zf.read(member))
    _add_to_user_path(str(dest_dir))
    return str(dest)


def _add_to_user_path(folder: str) -> None:
    if not IS_WINDOWS:
        return
    import winreg  # noqa: PLC0415

    current = _user_env("Path") or ""
    if folder.lower() in (p.strip().lower() for p in current.split(";")):
        return
    new = f"{current.rstrip(';')};{folder}" if current else folder
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, "Path", 0, winreg.REG_EXPAND_SZ, new)
    _broadcast_env_change()


def start_browser_login(ant: str) -> subprocess.Popen[str]:
    """Run `ant auth login` without a console window; it opens the browser itself."""
    kwargs: dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT,
                              "stdin": subprocess.DEVNULL, "text": True}
    if IS_WINDOWS:
        kwargs["creationflags"] = CREATE_NO_WINDOW
    return subprocess.Popen([ant, "auth", "login"], **kwargs)  # noqa: S603 - fixed argv


def save_api_key(key: str) -> None:
    """Store the key in the Windows user environment (never in a file) and in this process."""
    key = key.strip()
    os.environ["ANTHROPIC_API_KEY"] = key
    if not IS_WINDOWS:
        return
    import winreg  # noqa: PLC0415

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, "ANTHROPIC_API_KEY", 0, winreg.REG_SZ, key)
    _broadcast_env_change()


def _broadcast_env_change() -> None:
    """Tell Explorer the user environment changed, so newly started apps see it."""
    import ctypes  # noqa: PLC0415

    hwnd_broadcast, wm_settingchange, smto_abortifhung = 0xFFFF, 0x001A, 0x0002
    result = ctypes.c_size_t()
    ctypes.windll.user32.SendMessageTimeoutW(hwnd_broadcast, wm_settingchange, 0, "Environment",
                                             smto_abortifhung, 2000, ctypes.byref(result))
