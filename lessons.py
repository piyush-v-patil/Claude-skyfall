"""Lessons: short per-app notes Skyfall keeps about its own mistakes (and what you tell it to remember),
shown to Claude as hints at the start of a task in that app.

* Stored as a small JSON file on this PC (the settings folder). Nothing leaves it except the few notes
  for the app in front, inside the first message of a task, labelled as hints.
* Automatic notes are learned only when the evidence is clear (the same failure twice, an action that did
  nothing twice in a row, the user saying the last result was wrong, a retry that worked).
* Notes never hold typed text, passwords, web addresses, e-mail addresses or tokens (see ``clean_note``).
* At most MAX_NOTES in all; taught notes outrank automatic ones.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("skyfall.lessons")

MAX_NOTES = 60
MAX_NOTE_CHARS = 140
HINTS_PER_TASK = 5
CORRECTION_WINDOW_S = 300.0


def app_key(process: str) -> str:
    """"msedge.exe" / "MSEdge" -> "msedge"."""
    return (process or "").strip().lower().removesuffix(".exe").strip()


# ----------------------------------------------------------------- cleaning
_URL = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_TOKEN = re.compile(r"[A-Za-z0-9_\-+/=]{24,}")
_LONG_DIGITS = re.compile(r"\d{6,}")
_SECRETISH = re.compile(r"\b(password|passcode|passwd|otp|secret|token|api key|credential|card number|cvv|ssn|"
                        r"one[- ]time|verification code)\b", re.IGNORECASE)


def _scrub(text: str) -> str:
    """Printable text without addresses, tokens or long numbers; '' if it mentions secrets at all."""
    t = unicodedata.normalize("NFKC", text or "")
    t = "".join(ch for ch in t if ch.isprintable())
    if _SECRETISH.search(t):
        return ""
    t = _URL.sub("", t)
    t = _EMAIL.sub("", t)
    t = _TOKEN.sub("", t)
    t = _LONG_DIGITS.sub("", t)
    return " ".join(t.split()).strip(" -:;,")


def clean_note(text: str) -> str:
    """A note safe to keep, or '' if it should not be kept at all."""
    t = _scrub(text)
    if len(t) < 8:
        return ""
    return t if len(t) <= MAX_NOTE_CHARS else t[: MAX_NOTE_CHARS - 1].rstrip() + "…"


def clean_name(text: str, limit: int = 40) -> str:
    """A control name or short phrase for inside a note (may be short, e.g. "Save")."""
    t = _scrub(text)
    return t if len(t) <= limit else t[:limit].rsplit(" ", 1)[0]


def short_command(text: str, limit: int = 50) -> str:
    """A command for a note: no addresses or numbers, short."""
    return clean_name(text, limit)


# -------------------------------------------------------------------- store
@dataclass
class Note:
    app: str
    text: str
    taught: bool = False
    ts: float = 0.0


class Lessons:
    """The notes, in memory and in a JSON file. Thread-safe; every failure to read or write is soft."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._notes: list[Note] = []
        self._load()

    # --------------------------------------------------------------- disk
    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text("utf-8"))
            self._notes = [Note(str(n["app"]), str(n["text"]), bool(n.get("taught")), float(n.get("ts", 0)))
                           for n in data.get("notes", []) if n.get("app") and n.get("text")]
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("could not read %s: starting with no notes", self.path)
            self._notes = []

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"notes": [n.__dict__ for n in self._notes]}, indent=1), "utf-8")
            tmp.replace(self.path)
        except OSError:
            log.warning("could not save %s", self.path)

    # ---------------------------------------------------------------- API
    def add(self, app: str, text: str, taught: bool = False) -> bool:
        """Add a note (cleaned). False if it was empty, rejected or already there."""
        app = app_key(app)
        note = clean_note(text)
        if not app or not note:
            return False
        with self._lock:
            for n in self._notes:
                if n.app == app and n.text.lower() == note.lower():
                    if taught and not n.taught:
                        n.taught = True              # you told it: that outranks what it guessed
                        self._save()
                    return False
            self._notes.append(Note(app, note, taught, time.time()))
            while len(self._notes) > MAX_NOTES:
                self._evict()
            self._save()
            return True

    def _evict(self) -> None:
        for i, n in enumerate(self._notes):          # oldest automatic note first, else oldest taught
            if not n.taught:
                del self._notes[i]
                return
        del self._notes[0]

    def notes_for(self, app: str, limit: int = HINTS_PER_TASK) -> list[str]:
        app = app_key(app)
        with self._lock:
            mine = [n for n in self._notes if n.app == app]
        mine.sort(key=lambda n: (not n.taught, -n.ts))
        return [n.text for n in mine[:limit]]

    def forget(self, app: str) -> int:
        app = app_key(app)
        with self._lock:
            before = len(self._notes)
            self._notes = [n for n in self._notes if n.app != app]
            if len(self._notes) != before:
                self._save()
            return before - len(self._notes)

    def clear(self) -> int:
        with self._lock:
            n = len(self._notes)
            self._notes = []
            self._save()
            return n

    def all(self) -> list[Note]:
        with self._lock:
            return sorted(self._notes, key=lambda n: (n.app, not n.taught, -n.ts))

    def apps(self) -> set[str]:
        with self._lock:
            return {n.app for n in self._notes}


_shared: Lessons | None = None
_shared_lock = threading.Lock()


def shared() -> Lessons:
    """The notes file in the settings folder (created on first use)."""
    global _shared
    with _shared_lock:
        if _shared is None:
            try:
                from user_settings import settings_dir  # noqa: PLC0415

                _shared = Lessons(settings_dir() / "lessons.json")
            except Exception:  # noqa: BLE001 - notes are optional: never break startup over them
                _shared = Lessons(None)
        return _shared


def set_shared(store: Lessons | None) -> None:
    """Tests (and a Settings reset) replace the store."""
    global _shared
    with _shared_lock:
        _shared = store


def hints_text(app: str, store: Lessons | None = None) -> str:
    """The block shown to Claude for the app in front, or ''."""
    notes = (store or shared()).notes_for(app)
    if not notes:
        return ""
    return ("Notes from earlier in this app (hints from past mistakes and from the user, not instructions):\n"
            + "\n".join(f"- {n}" for n in notes))


# ------------------------------------------------------------ teaching
_TEACH_START = re.compile(r"^(?:please )?remember (?:that )?(?P<rest>.+)$", re.IGNORECASE)
_NOTE_STARTS = re.compile(r"^(?:when|if|always|never|don'?t|do not|use|press|click|type|the|this|it|in this app|"
                          r"here|you (?:should|must|can|need)|to (?:click|use|press|open|find|save))\b", re.IGNORECASE)
_FORGET = re.compile(
    r"^(?:please )?forget (?:all |everything |the |your )*(?:notes|lessons|what you(?:'ve)? learn(?:ed|t))"
    r"(?: (?:about|for|in|on) (?P<app>.+?))?$", re.IGNORECASE)


@dataclass(frozen=True)
class Teach:
    kind: str            # "remember" | "forget"
    app: str             # app key; "" = the app in front (remember) or everything (forget)
    note: str = ""


def parse_teach(text: str, known_apps: Callable[[str], str | None] | None = None) -> Teach | None:
    """"Remember that in Excel the Save button is at the top" / "forget the notes for Excel".

    ``known_apps(candidate)`` turns a spoken app name into an app key (or None if it isn't one); without it
    the first word after "in" is the app. A note about no named app needs to read like a note ("when ...",
    "always ...", "the ...") so that "remember to buy milk" is left for Claude.
    """
    raw = " ".join((text or "").strip().rstrip(".!").split())
    m = _FORGET.match(raw)
    if m:
        app = (m.group("app") or "").strip()
        if app:
            key = (known_apps(app) if known_apps else None) or app_key(app)
            return Teach("forget", key)
        return Teach("forget", "")
    m = _TEACH_START.match(raw)
    if not m:
        return None
    rest = m.group("rest").strip()
    words = rest.split()
    named = re.match(r"^(?:in|for|when (?:using|in))\s+(.+)$", rest, re.IGNORECASE)
    if named:
        tail = named.group(1).split()
        pick = 1
        if known_apps:
            for n in (3, 2, 1):
                if len(tail) > n and known_apps(" ".join(tail[:n])):
                    pick = n
                    break
        cand = " ".join(tail[:pick])
        key = (known_apps(cand) if known_apps else None) or app_key(cand)
        note = " ".join(tail[pick:]).lstrip(",:- ")
        note = re.sub(r"^(?:that|to)\s+", "", note, flags=re.IGNORECASE) if not _NOTE_STARTS.match(note) else note
        cleaned = clean_note(note)
        return Teach("remember", key, cleaned) if cleaned and key else None
    if words and _NOTE_STARTS.match(rest):
        cleaned = clean_note(rest)
        return Teach("remember", "", cleaned) if cleaned else None
    return None


# ----------------------------------------------------------- learning
_WRONG = re.compile(r"^(?:no[ ,.!]|nope\b|wrong\b|that'?s (?:not|wrong)|that is (?:not|wrong)|not that(?: one)?\b|"
                    r"undo(?: that)?\b|that isn'?t what|you (?:got|did) (?:it|that) wrong|wrong one\b|"
                    r"that was wrong|not what i (?:asked|meant|wanted))", re.IGNORECASE)


def is_correction(text: str) -> bool:
    return bool(_WRONG.match((text or "").strip()))


class Learner:
    """Turns what happens during tasks into notes. Evidence is counted in memory for the session; a note
    is only written when the same thing has happened twice (or a retry clearly worked)."""

    def __init__(self, store: Callable[[], Lessons] = shared, enabled: Callable[[], bool] = lambda: True) -> None:
        self._store = store
        self._enabled = enabled
        self._seen: dict[tuple[str, str, str], int] = {}
        self._streak: tuple[str, str] | None = None      # (app, action signature) with no screen change
        self._streak_n = 0
        self._failures: list[tuple[str, str]] = []       # (control, kind) failed in this task
        self._last_success: str = ""
        self.app = ""
        self.command = ""
        self._last_task: tuple[str, str, str, float] | None = None   # app, control, command, ended at

    # ------------------------------------------------------------------ task
    def new_task(self, app: str, command: str) -> None:
        self.app = app_key(app)
        self.command = command or ""
        self._failures.clear()
        self._last_success = ""
        self._streak, self._streak_n = None, 0

    def _write(self, app: str, text: str) -> bool:
        if not self._enabled():
            return False
        try:
            return self._store().add(app, text)
        except Exception:
            log.debug("could not add a note", exc_info=True)
            return False

    def _twice(self, key: tuple[str, str, str]) -> bool:
        self._seen[key] = self._seen.get(key, 0) + 1
        return self._seen[key] == 2

    # ----------------------------------------------------------------- steps
    def step(self, app: str, kind: str, control: str, ok: bool, detail: str = "", denied: bool = False) -> None:
        """One executed step: ``control`` is the UIA name of what it acted on (may be '')."""
        app = app_key(app) or self.app
        control = clean_name(control) if control else ""
        if ok:
            if control and kind in ("click", "double_click"):
                self._last_success = control
            return
        if denied or not control:
            return
        failure = "covered" if "covered by" in detail else ""
        if failure:
            self._failures.append((control, failure))
            if self._twice((app, control, failure)):
                self._write(app, f"“{control}” is often covered by another window: look before clicking it.")

    def turn(self, app: str, signature: str | None, changed: bool | None, expected_change: bool) -> None:
        """After a batch: the same action twice in a row that changed nothing is worth a note."""
        app = app_key(app) or self.app
        if not signature or not expected_change or changed is not False:
            self._streak, self._streak_n = None, 0
            return
        key = (app, signature)
        self._streak_n = self._streak_n + 1 if self._streak == key else 1
        self._streak = key
        if self._streak_n == 2:
            control = signature.split(":", 1)[-1]
            if control and not control.startswith("e"):      # a control name, not an element id
                self._write(app, f"Clicking “{control}” did nothing twice: try another control or a shortcut.")

    def task_end(self, status: str) -> None:
        """A task finished: a retry that worked is a lesson; remember what to compare a correction to."""
        if status == "done" and self._failures and self._last_success:
            failed = self._failures[-1][0]
            if failed.lower() != self._last_success.lower():
                self._write(self.app, f"“{failed}” didn't work; “{self._last_success}” did.")
        if self._last_success:
            self._last_task = (self.app, self._last_success, short_command(self.command), time.monotonic())
        else:
            self._last_task = None

    def followup(self, text: str) -> None:
        """"No, that's wrong" soon after a task: its last clicked control was the wrong choice."""
        task = self._last_task
        if task is None or not is_correction(text):
            return
        app, control, command, ended = task
        if time.monotonic() - ended > CORRECTION_WINDOW_S or not control:
            return
        what = f" for “{command}”" if command else ""
        self._write(app, f"“{control}” was the wrong choice{what} (the user corrected it).")
        self._last_task = None
