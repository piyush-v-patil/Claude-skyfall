"""Update Claude-Skyfall in place from the tray.

The installed version is the GitHub commit it was installed from (``version.txt``,
written by get.ps1, or ``git rev-parse HEAD`` in a checkout). Updating runs the
same one-line web installer in a visible PowerShell window once this process
has exited, and the installer reopens Skyfall when it is done.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("skyfall.update")

REPO = "piyush-v-patil/claude-skyfall"
BRANCH = "main"
GET_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/get.ps1"
LATEST_URL = f"https://api.github.com/repos/{REPO}/commits/{BRANCH}"
ROOT = Path(__file__).resolve().parent
VERSION_FILE = ROOT / "version.txt"
_SHA = re.compile(r"^[0-9a-f]{40}$")
CREATE_NEW_CONSOLE = 0x00000010
CREATE_NO_WINDOW = 0x08000000


@dataclass(frozen=True)
class UpdateCheck:
    current: str | None
    latest: str | None
    error: str | None = None

    @property
    def available(self) -> bool:
        return self.latest is not None and self.latest != self.current

    @property
    def summary(self) -> str:
        if self.error:
            return f"Couldn't check for updates ({self.error})."
        if not self.available:
            return "Claude-Skyfall is up to date."
        if self.current is None:
            return "Couldn't tell which version is installed. The latest version can be installed now."
        return "A new version of Claude-Skyfall is available."


def is_git_checkout() -> bool:
    return (ROOT / ".git").exists()


def installed_version() -> str | None:
    if is_git_checkout():
        try:
            out = subprocess.run(  # noqa: S603 - fixed argv
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,  # noqa: S607
                timeout=10, check=False, creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0)
            sha = out.stdout.strip().lower()
            return sha if _SHA.match(sha) else None
        except (OSError, subprocess.SubprocessError):
            return None
    try:
        sha = VERSION_FILE.read_text(encoding="utf-8").strip().lower()
    except OSError:
        return None
    return sha if _SHA.match(sha) else None


def latest_version(timeout: float = 10.0) -> str:
    req = urllib.request.Request(LATEST_URL, headers={
        "Accept": "application/vnd.github.sha", "User-Agent": "Claude-Skyfall-Updater"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        sha = resp.read(200).decode("ascii", "replace").strip().lower()
    if not _SHA.match(sha):
        raise ValueError("unexpected reply from GitHub")
    return sha


def check() -> UpdateCheck:
    current = installed_version()
    try:
        latest = latest_version()
    except Exception as exc:  # noqa: BLE001 - offline, rate limited, proxy
        reason = getattr(exc, "reason", None) or exc
        log.info("update check failed: %s", reason)
        return UpdateCheck(current, None, str(reason))
    log.info("update check: installed %s, latest %s", (current or "unknown")[:7], latest[:7])
    return UpdateCheck(current, latest)


def _ps_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def update_script(pid: int, root: Path = ROOT) -> str:
    """PowerShell that waits for Skyfall (``pid``) to exit, then runs the web installer for ``root``."""
    return "; ".join([
        "$Host.UI.RawUI.WindowTitle = 'Updating Claude-Skyfall'",
        "[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol"
        " -bor [Net.SecurityProtocolType]::Tls12",
        "Write-Host '   Waiting for Claude-Skyfall to close...' -ForegroundColor Gray",
        f"$p = Get-Process -Id {int(pid)} -ErrorAction SilentlyContinue",
        "if ($p) { [void]$p.WaitForExit(60000) }",
        f"$env:SKYFALL_HOME = {_ps_quote(str(root))}",
        "$global:LASTEXITCODE = 0",
        f"try {{ & ([scriptblock]::Create((Invoke-RestMethod -UseBasicParsing {_ps_quote(GET_URL)}))) -Yes }}"
        " catch { Write-Host \"   $($_.Exception.Message)\" -ForegroundColor Red; $global:LASTEXITCODE = 1 }",
        "if ($LASTEXITCODE -ne 0) { Read-Host '   Update did not finish. Press Enter to close' }",
    ])


def start_update(pid: int | None = None) -> None:
    """Open the updater window. The caller must quit right after, so files can be replaced."""
    if sys.platform != "win32":
        raise RuntimeError("updating from the tray is only available on Windows")
    script = update_script(pid or os.getpid())
    powershell = os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"),
                              "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    subprocess.Popen(  # noqa: S603 - fixed program, script built from constants
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        creationflags=CREATE_NEW_CONSOLE, close_fds=True, cwd=str(ROOT.parent))
