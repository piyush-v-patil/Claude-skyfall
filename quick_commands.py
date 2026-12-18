"""Instant local commands: everyday requests done on the PC in well under a second, with no AI.

"open Spotify", "switch to Chrome", "close this window", "pause the music", "volume 30",
"search the web for ...": recognised conservatively from the words alone and carried out
directly. Personal shortcuts and corrections stay local. Unrecognised tasks normally go
to Claude, with a chance to review close app-name matches first.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import app_names

log = logging.getLogger("skyfall.quick")

REPEAT = {"do that again", "repeat last command", "repeat that"}
CREATE_NO_WINDOW = 0x08000000


@dataclass(frozen=True)
class Plan:
    kind: str                 # what to do (see QuickCommands.run)
    arg: Any = None
    target: str = ""          # the app / site / query as said
    personal: bool = False    # never send a failed shortcut or correction to Claude


@dataclass(frozen=True)
class AppEntry:
    name: str
    app_id: str


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    process: str              # exe name without ".exe", lower case


# ----------------------------------------------------------------- the words
_FILLER_START = re.compile(
    r"^(?:(?:hey|hi|ok|okay|yo)\s+)?(?:skyfall\s+)?"
    r"(?:(?:please|can you|could you|would you|will you|just|go ahead and|i want to|i'd like to|"
    r"i would like to|let's|lets)\s+)*")
_FILLER_END = re.compile(r"(?:\s+(?:please|for me|now|right now|thanks|thank you))+$")


def normalise(text: str) -> str:
    t = text.strip().lower().replace("’", "'")
    t = re.sub(r"[\"“”`]", "", t)
    t = re.sub(r"[!?,;:]+", " ", t)
    t = re.sub(r"\.+(?=\s|$)", " ", t)           # sentence dots, not the dot in "youtube.com"
    t = " ".join(t.split())
    t = _FILLER_START.sub("", t)
    t = _FILLER_END.sub("", t)
    return t.strip()


_THIS = r"(?:this|it|that|the window|this window|that window|window|the current window|current window)"
_RULES: list[tuple[re.Pattern[str], Callable[[re.Match[str]], Plan]]] = []


def _rule(pattern: str) -> Callable[[Callable[[re.Match[str]], Plan]], Callable[[re.Match[str]], Plan]]:
    def deco(fn: Callable[[re.Match[str]], Plan]) -> Callable[[re.Match[str]], Plan]:
        _RULES.append((re.compile(pattern), fn))
        return fn
    return deco


_rule(r"^close (?:this |the |current |that )?tab$")(lambda m: Plan("hotkey", ("ctrl", "w"), "tab"))
_rule(rf"^(?:close|quit|exit) {_THIS}$|^close$")(lambda m: Plan("close_foreground"))
_rule(r"^(?:minimi[sz]e (?:all|everything|all windows|all the windows)|show (?:me )?(?:the )?desktop|"
      r"go to (?:the )?desktop)$")(lambda m: Plan("hotkey", ("win", "d"), "desktop"))
_rule(rf"^minimi[sz]e(?: {_THIS})?$")(lambda m: Plan("minimize"))
_rule(rf"^maximi[sz]e(?: {_THIS})?$")(lambda m: Plan("maximize"))
_rule(r"^(?:play|pause|resume|unpause|play pause)(?: (?:the )?(?:music|song|video|track|it|playback|spotify))?$")(
    lambda m: Plan("media", "mediaplaypause"))
_rule(r"^(?:next|skip)(?: (?:the )?(?:song|track|one|video|this(?: song| track)?|it))?$"
      r"|^play the next (?:song|track)$")(
    lambda m: Plan("media", "medianext"))
_rule(r"^(?:previous(?: song| track| one)?|last (?:song|track)|go back a (?:song|track)|"
      r"play the (?:previous|last) (?:song|track))$")(lambda m: Plan("media", "mediaprev"))
_rule(r"^stop (?:the )?(?:music|song|playback|video)$")(lambda m: Plan("media", "mediastop"))
_rule(r"^(?:volume up|turn (?:it|the volume|the sound|the music) up|turn up (?:the )?(?:volume|sound|music)|"
      r"louder|increase (?:the )?volume|raise (?:the )?volume)$")(lambda m: Plan("volume_step", +0.10))
_rule(r"^(?:volume down|turn (?:it|the volume|the sound|the music) down|turn down (?:the )?(?:volume|sound|music)|"
      r"quieter|softer|decrease (?:the )?volume|lower (?:the )?volume)$")(lambda m: Plan("volume_step", -0.10))
_rule(r"^(?:set |change |turn )?(?:the )?volume (?:to |at )?(\d{1,3})(?: ?%| percent)?$")(
    lambda m: Plan("volume_set", min(100, int(m.group(1))) / 100))
_rule(r"^(?:max(?:imum)?|full) volume$")(lambda m: Plan("volume_set", 1.0))
_rule(r"^mute(?: (?:the )?(?:sound|volume|audio|pc|computer|speakers))?$")(lambda m: Plan("mute", True))
_rule(r"^unmute(?: (?:the )?(?:sound|volume|audio|pc|computer|speakers))?$")(lambda m: Plan("mute", False))
_rule(r"^lock (?:the |my )?(?:computer|pc|screen|laptop|workstation)$")(lambda m: Plan("lock"))
_rule(r"^(?:search youtube for|search on youtube for|youtube search for|search for (.+) on youtube) ?(.*)$")(
    lambda m: Plan("open_url", "https://www.youtube.com/results?search_query="
                   + urllib.parse.quote_plus((m.group(1) or m.group(2)).strip()), "YouTube"))
_rule(r"^(?:search|google|look up)(?: (?:the web|online|on google|google|the internet|on the internet))?"
      r"(?: for)? (.+)$")(
    lambda m: Plan("open_url", "https://www.google.com/search?q=" + urllib.parse.quote_plus(m.group(1)),
                   m.group(1)))
_rule(r"^(?:close|quit|exit|shut) (?:down )?(?:the |my )?(.+?)(?: app| application| window)?$")(
    lambda m: Plan("close_app", target=m.group(1)))
_rule(r"^(?:switch to|go to|show me|show|focus(?: on)?|jump to|bring up) (?:the |my )?(.+?)(?: window| app)?$")(
    lambda m: Plan("switch", target=m.group(1)))
_rule(r"^(?:open|launch|start|run|fire up) (?:up )?(?:the |my |a )?(.+?)(?: app| application| website| site)?$")(
    lambda m: Plan("open", target=m.group(1)))


# ---------------------------------------------------- the overlay's own controls
# Spoken or typed controls for Skyfall's on-screen text: always handled here, never sent to Claude.
# Only "clear / hide / erase / get rid of": "close notes" or "delete the notes" may mean an app or files.
_MARK_WORDS = r"(?:marks?|notes?|annotations?|drawings?|circles?|highlights?|arrows?|pointers?)"
_CLEAR_MARKS = re.compile(
    rf"^(?:clear|hide|erase|get rid of)(?: all)?(?: of)? (?:the |your |those |these |my )?"
    rf"(?:{_MARK_WORDS}|screen)(?: (?:on|off|from) (?:the )?screen)?$")
_TEXT = r"(?:text|writing|words|font|letters|subtitles|captions)"
_BIGGER = re.compile(
    rf"^(?:make (?:the |your |all the )?{_TEXT} (?:a bit |a little |much )?(?:bigger|larger)|"
    rf"(?:bigger|larger) {_TEXT}|increase (?:the )?{_TEXT}(?: size)?|zoom in (?:the )?{_TEXT})$")
_SMALLER = re.compile(
    rf"^(?:make (?:the |your |all the )?{_TEXT} (?:a bit |a little |much )?smaller|"
    rf"smaller {_TEXT}|decrease (?:the )?{_TEXT}(?: size)?|zoom out (?:the )?{_TEXT})$")
_RESET_TEXT = re.compile(rf"^(?:reset|restore) (?:the |your )?{_TEXT}(?: size)?(?: to normal)?$|"
                         rf"^(?:normal|default) {_TEXT}(?: size)?$")
TEXT_SCALES = (0.75, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0)
# "next" while Skyfall is guiding you: keep the marks it drew until it has looked again.
_GUIDE_NEXT = re.compile(r"^(?:ok(?:ay)? |done |alright )?(?:next(?: step| one)?|what'?s next|what now|"
                         r"and then|then what|what do i do(?: next| now)?|now what|go on|keep going|continue)$")


def ui_command(text: str) -> tuple[str, int] | None:
    """("clear_marks", 0) or ("text_size", +1 / -1 / 0), for the overlay's own controls; else None."""
    t = normalise(text)
    if _CLEAR_MARKS.match(t):
        return "clear_marks", 0
    if _BIGGER.match(t):
        return "text_size", 1
    if _SMALLER.match(t):
        return "text_size", -1
    if _RESET_TEXT.match(t):
        return "text_size", 0
    return None


def next_text_scale(current: float, step: int) -> float:
    """The next text size up (+1), down (-1), or back to normal (0), within 0.75..2.0."""
    if step == 0:
        return 1.0
    if step > 0:
        return next((s for s in TEXT_SCALES if s > current + 1e-6), TEXT_SCALES[-1])
    return next((s for s in reversed(TEXT_SCALES) if s < current - 1e-6), TEXT_SCALES[0])


def is_guide_followup(text: str) -> bool:
    """"next", "what's next": you're following Skyfall's marks, so they stay until it looks again."""
    return bool(_GUIDE_NEXT.match(normalise(text)))


def parse(text: str) -> Plan | None:
    """The command, if it is one of the instant kinds; None means: ask Claude."""
    t = normalise(text)
    if not t or len(t) > 80:
        return None
    for pattern, make in _RULES:
        m = pattern.match(t)
        if m:
            return make(m)
    return None


# ------------------------------------------------------------- what to open
BUILTINS = {
    "settings": ("ms-settings:", "Settings"), "windows settings": ("ms-settings:", "Settings"),
    "task manager": ("taskmgr.exe", "Task Manager"),
    "file explorer": ("explorer.exe", "File Explorer"), "explorer": ("explorer.exe", "File Explorer"),
    "files": ("explorer.exe", "File Explorer"), "my files": ("explorer.exe", "File Explorer"),
    "this pc": ("explorer.exe", "File Explorer"), "control panel": ("control.exe", "Control Panel"),
    "command prompt": ("cmd.exe", "Command Prompt"), "cmd": ("cmd.exe", "Command Prompt"),
    "terminal": ("wt.exe", "Terminal"), "windows terminal": ("wt.exe", "Terminal"),
    "downloads": ("~/Downloads", "Downloads"), "downloads folder": ("~/Downloads", "Downloads"),
    "documents": ("~/Documents", "Documents"), "documents folder": ("~/Documents", "Documents"),
    "pictures": ("~/Pictures", "Pictures"), "music folder": ("~/Music", "Music"),
    "desktop folder": ("~/Desktop", "Desktop"),
}
WEBSITES = {
    "youtube": "https://www.youtube.com", "gmail": "https://mail.google.com", "google": "https://www.google.com",
    "github": "https://github.com", "netflix": "https://www.netflix.com", "reddit": "https://www.reddit.com",
    "twitter": "https://x.com", "facebook": "https://www.facebook.com", "instagram": "https://www.instagram.com",
    "linkedin": "https://www.linkedin.com", "amazon": "https://www.amazon.com", "wikipedia": "https://www.wikipedia.org",
    "google maps": "https://maps.google.com", "maps": "https://maps.google.com", "google drive": "https://drive.google.com",
    "google docs": "https://docs.google.com", "google calendar": "https://calendar.google.com",
    "claude": "https://claude.ai", "whatsapp web": "https://web.whatsapp.com", "twitch": "https://www.twitch.tv",
}
# What people say -> the Start-menu name or the process name.
APP_ALIASES = {
    "chrome": "google chrome", "edge": "microsoft edge", "vs code": "visual studio code",
    "vscode": "visual studio code",
    "code": "visual studio code", "teams": "microsoft teams", "store": "microsoft store", "word": "word",
    "excel": "excel", "powerpoint": "powerpoint", "outlook": "outlook", "calc": "calculator", "notes": "notepad",
}
PROCESS_ALIASES = {
    "google chrome": "chrome", "chrome": "chrome", "microsoft edge": "msedge", "edge": "msedge", "word": "winword",
    "excel": "excel", "powerpoint": "powerpnt", "outlook": "outlook", "file explorer": "explorer",
    "explorer": "explorer", "visual studio code": "code", "vs code": "code", "code": "code",
    "microsoft teams": "ms-teams", "teams": "ms-teams", "terminal": "windowsterminal", "task manager": "taskmgr",
    "obs": "obs64", "firefox": "firefox", "spotify": "spotify", "discord": "discord", "steam": "steam",
    "notepad": "notepad", "slack": "slack", "zoom": "zoom", "brave": "brave", "opera": "opera",
}
_SKIP_APPS = ("uninstall", "help", "readme", "read me", "documentation", "release notes", "manual", "license",
              "website", "safe mode", "troubleshoot", "debug", "(x86)")
# "open Spotify and play focus music": open the app here at once, then Claude does the rest.
_OPEN_THEN = re.compile(r"^(?:open|launch|start|fire up|go to|switch to) (?:up )?(?:the |my )?(.+?)"
                        r"(?: app| application| website| site)? (?:and then|and|then) (.+)$")
_COMPOUND = re.compile(r"\b(?:and|then|but|after|before|with|without|except|so|while|until)\b")
_DOMAIN = re.compile(r"^[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/\S*)?$")
_UNSAVED = re.compile(r"^\*|●|•\s|\(unsaved\)|not saved", re.I)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]+", text.lower())


def best_app(query: str, apps: Iterable[AppEntry]) -> AppEntry | None:
    """Start-menu entry for what was said: exact name first, then a whole-word match; never a guess."""
    want = _words(APP_ALIASES.get(query, query))
    if not want:
        return None
    best: tuple[float, AppEntry] | None = None
    for app in apps:
        name = _words(app.name)
        joined = " ".join(name)
        if not name or any(bad in app.name.lower() for bad in _SKIP_APPS):
            continue
        if name == want:
            score = 100.0
        elif "".join(name) == "".join(want):
            score = 98.0
        elif name[: len(want)] == want:
            score = 82.0
        elif set(want) <= set(name):
            score = 76.0
        else:
            continue
        score -= 0.6 * (len(joined) - len(" ".join(want))) / 4          # prefer the plainest name
        if best is None or score > best[0]:
            best = (score, app)
    return best[1] if best and best[0] >= 72 else None


def best_window(query: str, windows: Iterable[WindowInfo], by_title: bool) -> WindowInfo | None:
    """A running window for the app (by process), or, for "switch to", by a word in its title."""
    q = query.lower()
    proc = PROCESS_ALIASES.get(q) or PROCESS_ALIASES.get(APP_ALIASES.get(q, q)) or "".join(_words(q))
    windows = list(windows)
    for w in windows:                                        # front-most first
        if w.process == proc:
            return w
    if by_title:
        want = _words(q)
        for w in windows:
            title = _words(w.title)
            if want and all(word in title for word in want):
                return w
    return None


# ----------------------------------------------------------------- the PC
class WindowsActions:
    """The real effects. Kept separate so the logic above is testable anywhere."""

    def __init__(self) -> None:
        import os_control as osc  # noqa: PLC0415

        self.osc = osc
        self.input = osc.InputController()

    def windows(self) -> list[WindowInfo]:
        return [WindowInfo(w.hwnd, w.title, w.process) for w in self.osc.list_windows()]

    def launch(self, target: str) -> None:
        self._allow_front()
        if target.startswith("~"):
            target = os.path.expanduser(target)
        os.startfile(target)  # noqa: S606 - a fixed built-in target or a folder

    def _allow_front(self) -> None:
        """Let the app we start take the foreground (Windows otherwise may just flash it in the taskbar)."""
        import ctypes  # noqa: PLC0415

        ctypes.windll.user32.AllowSetForegroundWindow(-1)                        # ASFW_ANY

    def launch_app(self, app_id: str) -> None:
        self._allow_front()
        # ShellExecute straight into the app: no explorer.exe process to start first (that cost a few
        # hundred ms on every launch).
        try:
            os.startfile(f"shell:AppsFolder\\{app_id}")  # noqa: S606 - an AppID from Get-StartApps
        except OSError:
            subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{app_id}"],  # noqa: S603, S607
                             creationflags=CREATE_NO_WINDOW)

    def open_url(self, url: str) -> None:
        self._allow_front()
        os.startfile(url)  # noqa: S606 - http(s) only, built here

    def focus(self, hwnd: int) -> bool:
        return self.osc.focus_window(hwnd)

    def close(self, hwnd: int) -> None:
        import ctypes  # noqa: PLC0415

        ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)        # WM_CLOSE: the app may still ask to save

    def show(self, hwnd: int, how: int) -> None:
        import ctypes  # noqa: PLC0415

        ctypes.windll.user32.ShowWindow(hwnd, how)

    def hotkey(self, keys: tuple[str, ...]) -> None:
        self.input.hotkey(list(keys))

    def volume(self, fn: Callable[[Any], Any]) -> Any:
        import comtypes  # noqa: PLC0415

        import audio_duck  # noqa: PLC0415

        comtypes.CoInitialize()
        try:
            return fn(audio_duck._endpoint_volume())  # noqa: SLF001 - the same Core Audio endpoint
        finally:
            comtypes.CoUninitialize()

    def lock(self) -> None:
        import ctypes  # noqa: PLC0415

        ctypes.windll.user32.LockWorkStation()


# --------------------------------------------------------------- the runner
@dataclass
class QuickCommands:
    actions: Any = None                    # WindowsActions on Windows; a fake in tests
    apps: list[AppEntry] = field(default_factory=list)
    cache_file: Path | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _refreshed_at: float = -1e9

    repeatable = frozenset({"media", "volume_step", "volume_set", "mute", "launch", "launch_app", "focus", "group"})
    shortcuts: dict[str, tuple[str, ...]] = field(default_factory=dict)
    corrections: dict[str, str] = field(default_factory=dict)
    recent: list[tuple[str, Plan | None]] = field(default_factory=list)
    names: app_names.NameIndex = field(default_factory=app_names.NameIndex)
    vocab: list[str] = field(default_factory=list)       # the user's own words (SPEECH_VOCAB) count as names
    _names_stamp: tuple = ()

    def configure(self, shortcuts: str, corrections: str, *, save: bool = False) -> None:
        """Validate both lists before replacing either. Store names only, never executable paths."""
        import user_settings as us  # noqa: PLC0415

        groups: dict[str, tuple[str, ...]] = {}
        aliases: dict[str, str] = {}
        for raw, group in ((shortcuts, True), (corrections, False)):
            for line in raw.splitlines():
                if not line.strip():
                    continue
                left, sep, right = line.partition("=")
                key = normalise(left)
                names = tuple(dict.fromkeys(n.strip().lower() for n in right.split(",")))
                if not sep or "=" in right or not key or len(key) > 60 or not all(names) or len(names) > 10:
                    raise ValueError("Use one phrase = app, app per line, up to ten apps.")
                if group:
                    existing = parse(key)
                    if key in groups or key in REPEAT or (existing and existing.kind != "open"):
                        raise ValueError(f"Choose another shortcut phrase for “{key}”.")
                    groups[key] = names
                else:
                    if len(names) != 1 or key in aliases or _COMPOUND.search(key):
                        raise ValueError("Each correction needs one unique misheard name and one app.")
                    aliases[key] = names[0]
        if save:
            us.save_settings({"LOCAL_SHORTCUTS": shortcuts, "VOICE_CORRECTIONS": corrections})
        self.shortcuts, self.corrections = groups, aliases

    def _named_app(self, name: str) -> Plan | None:
        if name in BUILTINS:
            return Plan("launch", *BUILTINS[name])
        with self._lock:
            apps = self.apps
        app = best_app(name, apps)
        if app and _words(app.name) == _words(APP_ALIASES.get(name, name)):
            return Plan("launch_app", app.app_id, app.name)
        if name in WEBSITES:
            return Plan("open_url", WEBSITES[name], name)
        return None

    def learn(self, original: str, edited: str) -> bool:
        if normalise(original) in self.shortcuts or normalise(edited) in self.shortcuts:
            return False
        before, after = parse(original), parse(edited)
        if not before or not after or before.kind != "open" or after.kind != "open":
            return False
        key, value = before.target, after.target
        if (key == value or len(key) > 40 or _COMPOUND.search(key) or not self._named_app(value)
                or not re.fullmatch(r"[\w +'-]+", key) or "," in value or "=" in value):
            return False
        aliases = dict(self.corrections)
        aliases[key] = value
        self.configure(self.shortcut_text(), "\n".join(f"{k} = {v}" for k, v in aliases.items()), save=True)
        return True

    def shortcut_text(self) -> str:
        return "\n".join(f"{key} = {', '.join(names)}" for key, names in self.shortcuts.items())

    def correction_text(self) -> str:
        return "\n".join(f"{key} = {name}" for key, name in self.corrections.items())

    def suggestion(self, text: str) -> str | None:
        """Suggest one close app name only for an unresolved voice launch. Never execute a guess."""
        plan = parse(text)
        if not plan or plan.kind != "open" or _COMPOUND.search(plan.target):
            return None
        query = plan.target
        if not 4 <= len(query) <= 32 or not re.fullmatch(r"[\w +'-]+", query):
            return None
        with self._lock:
            apps = self.apps
        names = {a.name.lower(): a.name for a in apps if not any(b in a.name.lower() for b in _SKIP_APPS)}
        candidates = difflib.get_close_matches(query, names, n=2, cutoff=0.78)
        if len(candidates) != 1:
            return None
        name = candidates[0]
        if _COMPOUND.search(name) or not re.fullmatch(r"[\w +'-]+", name) or not self._named_app(name):
            return None
        return "Open " + names[name]

    def set_vocab(self, raw: str) -> None:
        self.vocab = app_names.vocab_words(raw)
        self._names_stamp = ()

    def _window_titles(self) -> tuple[str, ...]:
        try:
            return tuple(sorted({w.title for w in (self.actions.windows() if self.actions else []) if w.title}))
        except Exception:                                # noqa: BLE001 - a window list failure must never block a command
            return ()

    def fix_names(self, text: str) -> app_names.NameFix:
        """Fix a misheard app name in a spoken command ("open crow" -> "open Google Chrome").

        Only the name slot after open/launch/switch to/close... is touched, only toward names this PC
        really has (Start-menu apps, open windows, built-in names, your words), and only when one name is
        clearly the best. A learned correction always wins, so those phrases are left alone."""
        with self._lock:
            apps = tuple(a.name for a in self.apps)
        titles = self._window_titles()
        stamp = (apps, titles, tuple(self.vocab), tuple(self.corrections))
        if stamp != self._names_stamp:
            aliases = [*APP_ALIASES, *PROCESS_ALIASES, *BUILTINS, *WEBSITES]
            self.names.rebuild(apps=apps, aliases=aliases, windows=titles, vocab=self.vocab)
            self.names.skip = {app_names.compact(k) for k in self.corrections}
            self._names_stamp = stamp
        return self.names.fix(text)

    def clear_recent(self) -> None:
        with self._lock:
            self.recent = []

    def remember(self, text: str, plan: Plan | None = None) -> None:
        if plan and plan.kind not in self.repeatable:
            plan = None
        with self._lock:
            self.recent = [(text, plan), *(item for item in self.recent if item[0] != text)][:5]

    def local_plan(self, text: str, voice: bool) -> Plan | None:
        names = self.shortcuts.get(normalise(text))
        if names:
            plans = [self._named_app(name) for name in names]
            missing = [name for name, plan in zip(names, plans, strict=True) if plan is None]
            if missing:
                return Plan("missing", target=", ".join(missing))
            return Plan("group", tuple(plans), personal=True)
        if voice and self.corrections:
            spoken = parse(text)
            if spoken and spoken.kind == "open" and spoken.target in self.corrections:
                target = self.corrections[spoken.target]
                plan = self._named_app(target)
                return replace(plan, personal=True) if plan else Plan("missing", target=target)
        return self.match(text)

    def start(self) -> None:
        """Load the cached Start-menu list now and refresh it in the background."""
        import user_settings as us  # noqa: PLC0415

        data = us.load_settings()
        try:
            self.configure(str(data.get("LOCAL_SHORTCUTS", "")), str(data.get("VOICE_CORRECTIONS", "")))
        except ValueError as exc:
            log.warning("Invalid local command settings: %s", exc)
        if self.cache_file and self.cache_file.is_file():
            try:
                self.apps = [AppEntry(a["name"], a["app_id"]) for a in json.loads(self.cache_file.read_text("utf-8"))]
            except (OSError, ValueError, KeyError, TypeError):
                self.apps = []
        if sys.platform == "win32":
            threading.Thread(target=self.refresh_apps, name="start-apps", daemon=True).start()

    def refresh_apps(self) -> None:
        self._refreshed_at = time.monotonic()
        try:
            out = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",  # noqa: S607
                 "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress"],
                capture_output=True, text=True, timeout=30, creationflags=CREATE_NO_WINDOW, check=False)
            data = json.loads(out.stdout or "[]")
            data = data if isinstance(data, list) else [data]
            apps = [AppEntry(str(d["Name"]), str(d["AppID"])) for d in data if d.get("Name") and d.get("AppID")]
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            log.debug("could not list Start apps: %s", exc)
            return
        if apps:
            with self._lock:
                self.apps = apps
            if self.cache_file:
                try:
                    self.cache_file.parent.mkdir(parents=True, exist_ok=True)
                    self.cache_file.write_text(json.dumps([{"name": a.name, "app_id": a.app_id} for a in apps]),
                                               "utf-8")
                except OSError:
                    pass

    def match(self, text: str) -> Plan | None:
        """The plan if this is an instant command that can be carried out here, else None (ask Claude)."""
        plan = parse(text)
        if plan is None:
            return None
        if plan.kind in ("open", "switch", "close_app"):
            return self._resolve(plan)
        return plan

    def _resolve(self, plan: Plan) -> Plan | None:
        q = plan.target.strip()
        if _COMPOUND.search(q):
            return None                 # "open Spotify and play ..." is a real task: Claude
        if plan.kind == "close_app":
            return plan if self.actions and best_window(q, self.actions.windows(), by_title=False) else None
        windows = self.actions.windows() if self.actions else []
        if q in BUILTINS:
            target, label = BUILTINS[q]
            win = best_window(q, windows, by_title=False) if plan.kind == "switch" else None
            return Plan("focus", win.hwnd, label) if win else Plan("launch", target, label)
        win = best_window(q, windows, by_title=plan.kind == "switch")
        if win:
            return Plan("focus", win.hwnd, _pretty(q))
        with self._lock:
            app = best_app(q, self.apps)
        if app:
            return Plan("launch_app", app.app_id, app.name)
        if q in WEBSITES:
            return Plan("open_url", WEBSITES[q], _pretty(q))
        if _DOMAIN.match(q):
            return Plan("open_url", f"https://{q}", q)
        return None

    def run(self, plan: Plan, target_hwnd: int = 0) -> str | None:
        """Carry it out; returns what to show the user, or None to hand the command to Claude."""
        a = self.actions
        k = plan.kind
        if k == "group":
            for item in plan.arg:
                self.run(item)
            return "Opened " + ", ".join(item.target for item in plan.arg)
        if k == "launch":
            a.launch(plan.arg)
            return f"Opened {plan.target}"
        if k == "launch_app":
            a.launch_app(plan.arg)
            return f"Opened {plan.target}"
        if k == "focus":
            return f"Switched to {plan.target}" if a.focus(plan.arg) else None
        if k == "open_url":
            a.open_url(plan.arg)
            if "google.com/search" in plan.arg:
                return f"Searching the web for “{plan.target}”"
            if "youtube.com/results" in plan.arg:
                return "Searching YouTube"
            return f"Opened {plan.target}"
        if k == "hotkey":
            a.hotkey(plan.arg)
            return {"tab": "Closed the tab", "desktop": "Showing the desktop"}.get(plan.target, "Done")
        if k == "close_foreground":
            win = next((w for w in a.windows() if w.hwnd == target_hwnd), None)
            if win is None or _UNSAVED.search(win.title):
                return None                     # unknown window or unsaved work: Claude asks first
            a.close(win.hwnd)
            return "Closed the window"
        if k == "close_app":
            win = best_window(plan.target, a.windows(), by_title=False)
            if win is None or _UNSAVED.search(win.title):
                return None
            a.close(win.hwnd)
            return f"Closed {_pretty(plan.target)}"
        if k in ("minimize", "maximize"):
            if not target_hwnd:
                return None
            a.show(target_hwnd, 6 if k == "minimize" else 3)             # SW_MINIMIZE / SW_MAXIMIZE
            return "Minimised" if k == "minimize" else "Maximised"
        if k == "media":
            a.hotkey((plan.arg,))
            return {"mediaplaypause": "Play / pause", "medianext": "Next track", "mediaprev": "Previous track",
                    "mediastop": "Stopped"}[plan.arg]
        if k == "volume_step":
            level = a.volume(lambda v: _step(v, plan.arg))
            return f"Volume {round(level * 100)}%"
        if k == "volume_set":
            a.volume(lambda v: (v.SetMute(False, None), v.SetMasterVolumeLevelScalar(float(plan.arg), None)))
            return f"Volume {round(plan.arg * 100)}%"
        if k == "mute":
            a.volume(lambda v: v.SetMute(bool(plan.arg), None))
            return "Muted" if plan.arg else "Unmuted"
        if k == "lock":
            a.lock()
            return "Locked"
        return None


    def match_open_then(self, text: str) -> tuple[Plan, str] | None:
        """"open X and/then <more>": (how to open X here, the rest for Claude), or None."""
        m = _OPEN_THEN.match(normalise(text))
        if m is None or len(m.group(1)) > 40:
            return None
        plan = self._resolve(Plan("open", None, m.group(1)))
        return (plan, m.group(2)) if plan is not None else None

    # ---------------------------------------------------- for Claude's actions
    def open_app(self, name: str) -> str:
        """Claude's open_app: switch to the app if it is open, else start it. ValueError if unknown."""
        q = normalise(name).removeprefix("the ").removesuffix(" app")
        plan = self._resolve(Plan("open", None, q)) if q else None
        if plan is None and q and sys.platform == "win32" and time.monotonic() - self._refreshed_at > 60:
            self.refresh_apps()                         # installed since the list was made?
            plan = self._resolve(Plan("open", None, q))
        if plan is None:
            raise ValueError(f"no app called {name!r} in the Start menu: use the name exactly as Windows shows "
                             "it, or open it with win, type the name, enter")
        label = self.run(plan)
        if label is None:
            raise ValueError(f"Windows refused to switch to {name!r}")
        return label

    def open_url(self, url: str) -> str:
        """Claude's open_url: a new tab in the default browser. Web addresses only."""
        url = url.strip()
        if "://" not in url:
            url = f"https://{url}"
        parts = urllib.parse.urlsplit(url)
        try:
            parts.port                                                  # noqa: B018 - raises if malformed
        except ValueError:
            parts = parts._replace(scheme="")
        if parts.scheme not in ("http", "https") or not re.fullmatch(r"[a-z0-9.-]+", parts.hostname or "") \
                or any(c.isspace() for c in url):
            raise ValueError(f"not a web address: {url[:80]!r} (to search, use https://www.google.com/search?q=...)")
        self.actions.open_url(url)
        return f"Opened {parts.netloc}"


def _step(vol: Any, delta: float) -> float:
    level = min(1.0, max(0.0, float(vol.GetMasterVolumeLevelScalar()) + delta))
    vol.SetMute(False, None)
    vol.SetMasterVolumeLevelScalar(level, None)
    return level


def _pretty(name: str) -> str:
    known = {"youtube": "YouTube", "gmail": "Gmail", "github": "GitHub", "linkedin": "LinkedIn", "vs code": "VS Code",
             "tiktok": "TikTok", "whatsapp": "WhatsApp", "obs": "OBS"}
    return known.get(name, " ".join(w.capitalize() for w in name.split()))
