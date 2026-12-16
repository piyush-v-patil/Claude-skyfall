"""Instant local commands: what is recognised, what is resolved, what happens, and what goes to Claude."""

from __future__ import annotations

import os
import sys
import threading
import time
import types
from typing import Any

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main
import quick_commands as qc
from quick_commands import AppEntry, QuickCommands, WindowInfo

APPS = [AppEntry("Spotify", "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"),
        AppEntry("Google Chrome", "Chrome"), AppEntry("Chrome Remote Desktop", "crd"),
        AppEntry("Calculator", "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"),
        AppEntry("Uninstall Spotify", "x"), AppEntry("Visual Studio Code", "code")]


class FakePC:
    def __init__(self, windows: list[WindowInfo] | None = None) -> None:
        self.wins = windows or []
        self.did: list[tuple[str, Any]] = []
        self.level = 0.5
        self.muted = False

    def windows(self) -> list[WindowInfo]:
        return self.wins

    def launch(self, target: str) -> None:
        self.did.append(("launch", target))

    def launch_app(self, app_id: str) -> None:
        self.did.append(("launch_app", app_id))

    def open_url(self, url: str) -> None:
        self.did.append(("open_url", url))

    def focus(self, hwnd: int) -> bool:
        self.did.append(("focus", hwnd))
        return True

    def close(self, hwnd: int) -> None:
        self.did.append(("close", hwnd))

    def show(self, hwnd: int, how: int) -> None:
        self.did.append(("show", (hwnd, how)))

    def hotkey(self, keys: tuple[str, ...]) -> None:
        self.did.append(("hotkey", keys))

    def volume(self, fn: Any) -> Any:
        pc = self

        class Vol:
            def GetMasterVolumeLevelScalar(self) -> float:  # noqa: N802
                return pc.level

            def SetMasterVolumeLevelScalar(self, v: float, _c: Any) -> None:  # noqa: N802
                pc.level = v

            def SetMute(self, m: bool, _c: Any) -> None:  # noqa: N802
                pc.muted = m

        return fn(Vol())

    def lock(self) -> None:
        self.did.append(("lock", None))


def run(text: str, windows: list[WindowInfo] | None = None, target: int = 0) -> tuple[str | None, FakePC]:
    pc = FakePC(windows)
    quick = QuickCommands(pc, apps=list(APPS))
    plan = quick.match(text)
    return (quick.run(plan, target) if plan else None), pc


def test_opens_apps_from_the_start_menu() -> None:
    label, pc = run("Hey Skyfall, open Spotify please.")
    assert label == "Opened Spotify" and pc.did == [("launch_app", "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify")]
    label, pc = run("open chrome")                                    # not "Chrome Remote Desktop"
    assert pc.did == [("launch_app", "Chrome")]
    label, pc = run("launch vs code")
    assert pc.did == [("launch_app", "code")]


def test_open_switches_to_an_app_already_running() -> None:
    wins = [WindowInfo(11, "Discover Weekly - Spotify", "spotify")]
    label, pc = run("open spotify", wins)
    assert label == "Switched to Spotify" and pc.did == [("focus", 11)]


def test_switch_by_window_title() -> None:
    wins = [WindowInfo(5, "Inbox - Outlook", "olk"), WindowInfo(7, "Lo-fi beats - YouTube - Google Chrome", "chrome")]
    _label, pc = run("switch to youtube", wins)
    assert pc.did == [("focus", 7)]


def test_websites_builtins_and_searches() -> None:
    assert run("open youtube")[1].did == [("open_url", "https://www.youtube.com")]
    assert run("go to github.com")[1].did == [("open_url", "https://github.com")]
    assert run("open settings")[1].did == [("launch", "ms-settings:")]
    assert run("open my downloads folder")[1].did == [("launch", "~/Downloads")]
    label, pc = run("search for best pizza near me")
    assert pc.did == [("open_url", "https://www.google.com/search?q=best+pizza+near+me")]
    assert label == "Searching the web for “best pizza near me”"


def test_windows_media_volume_and_lock() -> None:
    wins = [WindowInfo(3, "Untitled - Notepad", "notepad")]
    assert run("close this window", wins, target=3)[1].did == [("close", 3)]
    assert run("close the tab")[1].did == [("hotkey", ("ctrl", "w"))]
    assert run("quit notepad", wins)[1].did == [("close", 3)]
    assert run("minimize", target=3)[1].did == [("show", (3, 6))]
    assert run("show the desktop")[1].did == [("hotkey", ("win", "d"))]
    assert run("pause the music")[1].did == [("hotkey", ("mediaplaypause",))]
    assert run("next song")[0] == "Next track"
    label, pc = run("volume up")
    assert label == "Volume 60%" and pc.level == pytest.approx(0.6)
    label, pc = run("set volume to 30%")
    assert label == "Volume 30%" and pc.level == pytest.approx(0.3)
    label, pc = run("mute")
    assert label == "Muted" and pc.muted
    assert run("lock my computer")[1].did == [("lock", None)]


def test_unsaved_work_goes_to_claude() -> None:
    wins = [WindowInfo(3, "*report.txt - Notepad", "notepad")]
    label, pc = run("close this window", wins, target=3)
    assert label is None and pc.did == []                             # Claude asks before closing it
    label, pc = run("close notepad", wins)
    assert label is None and pc.did == []


@pytest.mark.parametrize("text", [
    "open spotify and play some focus music", "go back", "play some jazz on spotify",
    "close all my tabs except this one", "what's the weather tomorrow", "reply to the last email from my boss",
    "turn on dark mode", "open the third link", "delete this file", "write an email to sam about the meeting",
    "open the quarterly report", "switch to the tab with my bank", "close discord"])                   # not running
def test_everything_else_goes_to_claude(text: str) -> None:
    quick = QuickCommands(FakePC(), apps=list(APPS))
    assert quick.match(text) is None


def test_uninstallers_and_helpers_are_never_opened() -> None:
    assert qc.best_app("spotify", [AppEntry("Uninstall Spotify", "x")]) is None


def test_start_menu_cache(tmp_path: Any) -> None:
    cache = tmp_path / "apps.json"
    cache.write_text('[{"name": "Spotify", "app_id": "sp"}]', "utf-8")
    quick = QuickCommands(FakePC(), cache_file=cache)
    quick.start()
    assert quick.apps == [AppEntry("Spotify", "sp")]


def _app_with(quick: QuickCommands) -> tuple[Any, dict[str, list[Any]]]:
    seen: dict[str, list[Any]] = {"state": [], "said": [], "tasks": [], "noted": [], "events": []}
    app = types.SimpleNamespace(
        quick=quick, voice=None, cfg=types.SimpleNamespace(QUICK_COMMANDS=True),
        _busy=threading.Lock(), log=types.SimpleNamespace(exception=lambda *a, **k: None),
        perception=types.SimpleNamespace(target_window=lambda: 3),
        speaker=types.SimpleNamespace(stop=lambda: None, say=lambda text, sound=None: seen["said"].append(sound)),
        session=types.SimpleNamespace(event=lambda kind, **d: seen["events"].append(d)),  # same as SessionLogger
        agent=types.SimpleNamespace(note_finished=lambda c, s: seen["noted"].append(c)),
        ui=types.SimpleNamespace(state=lambda name, info: seen["state"].append((name, info.get("message")))),
        start_task=lambda text, spec, meta: seen["tasks"].append((text, meta)))
    app._try_open_then = lambda text, source: main.SkyfallApp._try_open_then(app, text, source)
    app._open_followup_after = lambda status, wait_s=30.0: main.SkyfallApp._open_followup_after(app, status, wait_s)
    return app, seen


def _wait_for(cond: Any) -> None:
    end = time.monotonic() + 2
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)


def test_app_runs_instant_commands_and_falls_back_to_claude() -> None:
    app, seen = _app_with(QuickCommands(FakePC(), apps=list(APPS)))
    assert main.SkyfallApp._try_quick(app, "open spotify", "voice") is True
    _wait_for(lambda: seen["state"])
    assert seen["state"] == [("done", "Opened Spotify")] and seen["said"] == ["done"]
    assert seen["noted"] == ["open spotify"] and seen["tasks"] == []
    assert seen["events"][0]["ok"] is True and seen["events"][0]["ms"] < 500

    app, seen = _app_with(QuickCommands(FakePC([WindowInfo(3, "*draft - Notepad", "notepad")]), apps=list(APPS)))
    assert main.SkyfallApp._try_quick(app, "close this window", "voice") is True
    _wait_for(lambda: seen["tasks"])
    assert seen["tasks"][0][0] == "close this window"                 # unsaved: Claude takes over
    assert seen["tasks"][0][1]["quick_fallback"] == "close_foreground"

    app, seen = _app_with(QuickCommands(FakePC(), apps=list(APPS)))
    assert main.SkyfallApp._try_quick(app, "summarise this page", "voice") is False


def test_learn_only_edited_launch_and_forget(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import user_settings  # noqa: PLC0415

    monkeypatch.setattr(user_settings, "settings_dir", lambda: tmp_path)
    apps = [AppEntry("Claude", "desktop")]
    quick = QuickCommands(FakePC(), apps=apps)
    assert not quick.learn("open glob", "open mystery")
    assert not quick.learn("open glob and send mail", "open Claude")
    assert not quick.learn("close glob", "open Claude")
    assert quick.learn("Open glob.", "Open Claude")
    restored = QuickCommands(FakePC(), apps=apps)
    monkeypatch.setattr(restored, "refresh_apps", lambda: None)
    restored.start()
    assert restored.local_plan("launch glob", True).arg == "desktop"
    assert restored.local_plan("open glob", False) is None
    restored.configure("", "", save=True)
    assert restored.local_plan("open glob", True) is None


def test_groups_validate_before_launch_and_review_changed_repeat() -> None:
    quick = QuickCommands(FakePC(), apps=list(APPS))
    app, seen = _app_with(quick)
    reviews = []
    app.ui.call_soon = lambda fn: fn()
    app.ui.window = types.SimpleNamespace(review_command=lambda *args: reviews.append(args))
    quick.configure("start work = chrome, unknown", "")
    assert main.SkyfallApp._try_quick(app, "Start work", "voice")
    assert seen["state"][-1][0] == "error" and not quick.actions.did
    quick.configure("start work = chrome, spotify", "")
    with pytest.raises(ValueError):
        quick.configure("do that again = chrome", "")
    assert main.SkyfallApp._try_quick(app, "Start work", "voice")
    _wait_for(lambda: quick.recent)
    assert quick.actions.did == [("launch_app", "Chrome"), ("launch_app", APPS[0].app_id)]
    assert main.SkyfallApp._try_quick(app, "Do that again.", "voice")
    _wait_for(lambda: len(seen["noted"]) == 2)
    assert len(quick.actions.did) == 4
    quick.configure("start work = chrome", "")
    assert main.SkyfallApp._try_quick(app, "repeat that", "text")
    assert reviews == [("Start work",)]
    for i in range(8):
        quick.remember(f"send email {i}")
    assert len(quick.recent) == 5
    assert main.SkyfallApp._try_quick(app, "repeat that", "voice")
    assert reviews[-1] == ("send email 7",)
    quick.clear_recent()
    assert main.SkyfallApp._try_quick(app, "repeat that", "voice")
    assert seen["state"][-1][0] == "error" and len(quick.actions.did) == 4 and not seen["tasks"]


def test_fuzzy_launch_requires_review() -> None:
    quick = QuickCommands(FakePC(), apps=list(APPS))
    app, seen = _app_with(quick)
    reviews = []
    app.ui.call_soon = lambda fn: fn()
    app.ui.window = types.SimpleNamespace(review_command=lambda *args: reviews.append(args))
    assert main.SkyfallApp._try_quick(app, "open spotfy", "voice")
    assert reviews == [("Open Spotify", "open spotfy")]
    assert not quick.actions.did and not seen["tasks"]
    assert quick.suggestion("open spotfy and play") is None
    assert quick.suggestion("close spotfy") is None
    quick.apps.append(AppEntry("Spotfyy", "other"))
    assert quick.suggestion("open spotfy") is None
