"""Fix misheard app names: "open crow" -> "open Google Chrome".

Speech recognition swaps similar-sounding words, and names of apps are the words it has least reason to get
right. This module matches what was heard against what is actually on this PC (Start-menu apps, open windows,
your custom words) by spelling AND by sound, and changes the name in the command only when the match is
clearly the one meant. Everything else in the sentence is left alone, and the caller keeps the original words
so Claude can still see what was really heard.

Safety rules (a wrong rewrite is worse than none):
  * Only the NAME slot is looked at: "open|launch|start|run|switch to|go to|focus|close|quit X" and, with a
    stricter bar, "... in|using X". Never the rest of the sentence.
  * Nothing is changed when what was heard already is a known app, alias or word you taught it.
  * The best match must clear a threshold AND beat every other candidate by a margin.
  * Plain English words ("tab", "door", "page") are never rewritten.
  * Names you taught it by correcting a command (quick_commands corrections) are left to that path.

rapidfuzz is used when installed (a lazy import); without it difflib does the same job, a bit slower.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

try:                                   # optional speed-up (MIT)
    from rapidfuzz import fuzz as _fuzz
except ImportError:  # pragma: no cover - exercised through the fallback test
    _fuzz = None

_DIGITS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
           "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
# First words of app names that say nothing about which app it is.
_GENERIC_FIRST = {"microsoft", "google", "adobe", "windows", "apple", "office", "the", "my", "visual", "epic",
                  "git", "android", "free", "open", "new", "classic"}
_URL_WORDS = {"dot", "com", "org", "www", "http", "https", "slash", "dash", "underscore"}
# Everyday words: a name slot made only of these is plain English, never an app that was misheard.
COMMON_WORDS = frozenset("""
    a an the this that these those it its my your our his her their me you him them us i we he she they and
    or but so then also not no yes ok okay please now again later today tomorrow tonight new old next last
    first previous current another other same different more less some any all each every tab tabs window
    windows page pages file files folder folders link links document documents doc docs door doors game
    games timer alarm music song songs video videos movie movies picture pictures photo photos email emails
    mail message messages chat note notes list lists web site website internet search result results menu
    button buttons setting settings option options screen desktop taskbar tray clock time date download
    downloads upload uploads recent recents favorites favourites bookmark bookmarks history app apps
    application applications program programs tool tools thing things stuff something anything one two three
    four five six seven eight nine ten hundred thousand home work school office house room kitchen car phone
    computer pc laptop mouse keyboard good bad big small little long short high low fast slow top bottom
    left right front back middle up down in out on off over under here there where what when why how who
    which text box bar panel field type voice sound volume brightness light dark mode theme help about info
    meeting meetings call calls conference session sessions project projects report reports task tasks plan
    plans schedule agenda event events reminder reminders contact contacts people person team teams group
    groups channel channels thread threads comment comments post posts story stories news article articles
    blog feed feeds code script scripts test tests command commands terminal shell console log logs error
    errors warning warnings issue issues bug bugs fix fixes update updates upgrade install installer
    uninstall setup config configuration account accounts profile profiles password passwords login logout
    sign signin signup user users admin directory drive drives disk storage cloud network wifi bluetooth
    printer scanner camera microphone speaker speakers headphones display monitor monitors battery power
    sleep shutdown restart lock store shop shopping cart order orders payment payments bill bills bank
    banking budget money map maps location directions route weather forecast calendar book books read
    reading write writing draft drafts edit editing save saving print printing share sharing copy paste cut
    undo redo select selection delete remove clear reset refresh reload fresh start starting begin beginning
    end ending finish finished done through away around background foreground fullscreen minimize maximize
    zoom scroll swipe click double tap press hold drag drop presentation slides slide sheet sheets
    spreadsheet table tables chart charts graph graphs image images browser browsers extension extensions
    plugin plugins add addon
""".split())  # noqa: SIM905 - a readable block
_SKIP_WORDS = {"x86", "x64", "edition", "the"}

_VERB = re.compile(
    r"(?P<lead>\b(?:open(?:\s+up)?|launch|start(?:\s+up)?|run|fire\s+up|switch\s+to|go\s+to|bring\s+up|"
    r"focus(?:\s+on)?|close|quit|exit)\s+(?:(?:the|my|a|an)\s+)?)"
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9'\-.]*(?:\s+[A-Za-z0-9][A-Za-z0-9'\-.]*){0,4}?)"
    r"(?=\s+(?:and|then|to|in|on|for|with|so|please|now|again|app|application|window)\b|\s*[,.!?]|\s*$)",
    re.IGNORECASE)
_PREP = re.compile(
    r"(?P<lead>\b(?:in|using)\s+(?:the\s+)?)"
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9'\-.]*(?:\s+[A-Za-z0-9][A-Za-z0-9'\-.]*){0,4}?)"
    r"(?=\s+(?:and|then|to|for|with|so|please|now|again|app|application)\b|\s*[,.!?]|\s*$)",
    re.IGNORECASE)

VERB_MIN = 66.0        # score needed in a "open X" slot
DESTRUCTIVE_MIN = 80.0   # and in a "close|quit|exit X" slot
PREP_MIN = 80.0        # and in an "... in X" slot (the phrase is much less certain to be an app)
PLAIN_MIN = 55.0       # and the spelling alone must be at least this close
MARGIN = 7.0           # the best must beat every other app by this much


# ------------------------------------------------------------------------------------------------ text
def _ratio(a: str, b: str) -> float:
    if _fuzz is not None:
        return float(_fuzz.ratio(a, b))
    return difflib.SequenceMatcher(None, a, b).ratio() * 100.0


def words(text: str, digits: bool = False) -> list[str]:
    """Lower-case words. ``digits``: "seven" -> "7" (for what was heard; app names keep their own digits)."""
    toks = re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))
    return [_DIGITS.get(t, t) for t in toks] if digits else toks


def merge_letters(toks: list[str]) -> list[str]:
    """Spelled-out letters become one word: "v s code" -> "vs code", "p d f" -> "pdf"."""
    out: list[str] = []
    run = ""
    for t in toks:
        if len(t) == 1 and t.isalpha():
            run += t
            continue
        if run:
            out.append(run)
            run = ""
        out.append(t)
    if run:
        out.append(run)
    return out


def compact(text: str, digits: bool = False) -> str:
    return "".join(merge_letters(words(text, digits)))


def heard_forms(text: str) -> list[str]:
    """How a heard phrase may be written: as is ("one drive" -> onedrive) and with number words as digits
    ("seven zip" -> 7zip). Both are tried; whichever names a real app wins."""
    forms = [compact(text)]
    mapped = compact(text, digits=True)
    if mapped != forms[0]:
        forms.append(mapped)
    return forms


def phonetic(s: str) -> str:
    """A rough 'how it sounds' skeleton: spelling variants that sound alike collapse together."""
    s = re.sub(r"[^a-z0-9]", "", s.lower())
    if not s:
        return ""
    for a, b in (("ph", "f"), ("gh", ""), ("ck", "k"), ("sch", "sk"), ("sh", "x"), ("ch", "k"), ("th", "t"),
                 ("wh", "w"), ("tch", "x"), ("dg", "j")):
        s = s.replace(a, b)
    s = re.sub(r"^kn", "n", s)
    s = re.sub(r"^wr", "r", s)
    s = re.sub(r"c(?=[eiy])", "s", s)
    s = s.replace("c", "k").replace("q", "k").replace("x", "ks").replace("z", "s")
    first, rest = s[0], s[1:]
    rest = re.sub(r"[aeiouyw]", "", rest)               # vowels (and the sound-less w/y) carry little
    s = first + rest
    return re.sub(r"(.)\1+", r"\1", s)


# ---------------------------------------------------------------------------------------------- index
@dataclass
class _Variant:
    compact: str
    phon: str
    penalty: float                      # a part of the name matches a little less than the whole
    surface: str = ""                   # how it is written: "chrome", "vscode"


@dataclass
class _Entry:
    canonical: str                      # what to write in the command
    variants: list[_Variant] = field(default_factory=list)


@dataclass
class Match:
    canonical: str
    score: float


@dataclass
class NameFix:
    text: str                           # the command with misheard names fixed (== original if none)
    original: str
    changes: list[tuple[str, str]] = field(default_factory=list)      # (heard, now)

    @property
    def changed(self) -> bool:
        return bool(self.changes)

    @property
    def heard_as(self) -> str | None:
        return self.original if self.changes else None


class NameIndex:
    """What is on this PC, by spelling and by sound. Rebuilt when the app list refreshes."""

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}
        self._surfaces: set[str] = set()       # spoken forms that are already right ("chrome", "vs code")
        self._by_compact: dict[str, str | None] = {}    # same letters, different spacing -> the app (None: two apps)
        self._alias_compact: set[str] = set()
        self._tokens: list[frozenset[str]] = []         # each app's words: "docker" is part of "Docker Desktop"
        self.skip: set[str] = set()            # compact phrases other code handles (learned corrections)

    # ------------------------------------------------------------------ building
    def rebuild(self, apps: Iterable[str] = (), aliases: Iterable[str] = (), windows: Iterable[str] = (),
                vocab: Iterable[str] = ()) -> None:
        self._entries = {}
        self._surfaces = set()
        self._by_compact = {}
        self._alias_compact = set()
        self._tokens = []
        for name in apps:
            self._add(name, full=True)
        for name in aliases:                   # spoken short names that already work ("chrome", "vs code")
            self._surfaces.add(" ".join(words(name)))
            self._alias_compact.add(compact(name))
        for title in windows:                  # "Inbox - Outlook": the app part is the last piece
            for piece in re.split(r"\s[-\u2013\u2014|]\s", title):
                if 1 <= len(words(piece)) <= 3:
                    self._add(piece, full=False)
        for word in vocab:
            if word.strip():
                self._add(word.strip(), full=True)

    def _add(self, name: str, full: bool) -> None:
        toks = merge_letters(words(name))
        toks = [t for t in toks if t not in _SKIP_WORDS] or toks
        # A version or year after the name ("Adobe Photoshop 2026") is not part of what people say.
        trimmed = [t for t in toks if not (t.isdigit() and len(t) >= 3)]
        toks = trimmed or toks
        if not toks or sum(len(t) for t in toks) < 3:
            return
        canon = name.strip()
        key = "".join(toks)
        entry = self._entries.setdefault(key, _Entry(canon))
        seen = {v.compact for v in entry.variants}
        self._surfaces.add(" ".join(toks))
        self._tokens.append(frozenset(toks))

        def variant(text: str, penalty: float) -> None:
            c = compact(text)
            if len(c) >= 3 and c not in seen:
                seen.add(c)
                entry.variants.append(_Variant(c, phonetic(c), penalty, " ".join(words(text))))
                self._surfaces.add(" ".join(words(text)))
                if c in self._by_compact and self._by_compact[c] != canon:
                    self._by_compact[c] = None                      # two apps share these letters
                else:
                    self._by_compact[c] = canon

        variant(key, 0.0)
        if len(toks) >= 2:
            if len(toks[-1]) >= 4:
                variant(toks[-1], 3.0)                                  # "Google Chrome" -> "chrome"
            if len(toks[0]) >= 3 and toks[0] not in _GENERIC_FIRST:
                variant(toks[0], 3.0)                                   # "OBS Studio" -> "obs"
            if len(toks) >= 3 and toks[0] not in _GENERIC_FIRST and len(toks[-1]) >= 4:
                variant(toks[0] + toks[-1], 3.0)                        # "VLC media player" -> "vlcplayer"
            if len(toks) >= 3:
                variant("".join(t[0] for t in toks[:-1]) + toks[-1], 2.0)   # "Visual Studio Code" -> "vscode"
                variant("".join(t[0] for t in toks), 5.0)               # "vsc"
        if not full:
            for v in entry.variants:
                v.penalty += 1.0

    # --------------------------------------------------------------------- query
    def is_known(self, phrase: str) -> bool:
        return " ".join(words(phrase)) in self._surfaces or compact(phrase) in self._alias_compact

    def resolve(self, phrase: str, minimum: float = VERB_MIN) -> Match | None:
        """The one app this was clearly meant to be, or None."""
        toks = words(phrase)
        if not toks or len(merge_letters(toks)) > 3 or _URL_WORDS & set(toks):
            return None
        forms = heard_forms(phrase)
        if any(f in self.skip for f in forms) or len(forms[0]) < 3:
            return None
        if " ".join(toks) in self._surfaces or " ".join(words(phrase, digits=True)) in self._surfaces:
            return None                                  # already a name that works as said
        for form in forms:                               # same letters, split or joined differently
            if form in self._by_compact:
                canon = self._by_compact[form]
                return Match(canon, 100.0) if canon else None
        if any(f in self._alias_compact for f in forms):
            return None
        if all(t in COMMON_WORDS for t in toks):
            return None                                  # plain English: never an app that was misheard
        parts = [frozenset(merge_letters(toks)), frozenset(merge_letters(words(phrase, digits=True)))]
        if any(p <= t for p in parts for t in self._tokens):
            return None                                  # a whole-word part of a name: "docker", "7 zip"
        heard = forms[-1]
        hp = phonetic(heard)
        scored: list[tuple[float, str, str]] = []
        for entry in self._entries.values():
            best, winner = 0.0, ""
            for v in entry.variants:
                if abs(len(v.compact) - len(heard)) > max(3, int(0.4 * max(len(v.compact), len(heard)))):
                    continue
                plain = _ratio(heard, v.compact)
                if plain < PLAIN_MIN:
                    continue
                phon = _ratio(hp, v.phon) if len(hp) >= 2 and len(v.phon) >= 2 else plain
                score = max(plain, 0.4 * plain + 0.6 * phon) - v.penalty
                if score > best:
                    best, winner = score, v.compact
            if best:
                scored.append((best, entry.canonical, winner))
        if not scored:
            return None
        scored.sort(reverse=True)
        top = scored[0]
        if top[0] < minimum:
            return None
        close = [s for s in scored if top[0] - s[0] < MARGIN]
        if len(close) > 1:
            if len({s[2] for s in close}) > 1:
                return None                       # two different apps fit about equally: don't guess
            top = min(close, key=lambda s: len(s[1]))    # "Teams" and "Microsoft Teams": the plain one
        return Match(top[1], top[0])

    def fix(self, text: str) -> NameFix:
        """Fix the app name in a command like "open crow and search for cats"; anything else is untouched."""
        changes: list[tuple[str, str]] = []
        out = text
        for pattern, minimum in ((_VERB, VERB_MIN), (_PREP, PREP_MIN)):
            for m in list(pattern.finditer(out))[::-1]:      # right to left: earlier offsets stay valid
                heard = m.group("name")
                bar = minimum
                if pattern is _VERB and re.match(r"\s*(?:close|quit|exit)\b", m.group("lead"), re.IGNORECASE):
                    bar = DESTRUCTIVE_MIN                # closing the wrong app is worse than opening it
                match = self.resolve(heard, bar)
                if match is None:
                    continue
                out = out[:m.start("name")] + match.canonical + out[m.end("name"):]
                changes.append((heard, match.canonical))
        return NameFix(out, text, changes[::-1])


def vocab_words(raw: str) -> list[str]:
    """The comma/newline separated custom words setting."""
    return [w.strip() for w in re.split(r"[,\n;]", raw or "") if w.strip()]
