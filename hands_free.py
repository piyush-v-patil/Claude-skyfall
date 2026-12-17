"""Hands-free listening: notice when you start and stop talking, and whether it was meant for Skyfall.

Everything here runs locally and cheaply. ``SpeechDetector`` looks at each 20 ms microphone block
(after echo cancellation) with a little arithmetic, so it is safe to call from the audio callback.
``Addressee`` decides, from the finished transcript, whether an utterance was a command:

* inside the follow-up window (shortly after you last talked to Skyfall, or after it last answered)
  everything you say is a command, so a conversation can carry on naturally;
* in a conversation session (opened from the tray or a hotkey, like a call) everything you say
  counts until you close or mute it, or it goes idle;
* otherwise only an utterance that starts with the wake word ("Skyfall ...", "hey Skyfall ...")
  counts. Anything else is dropped on the PC and never sent anywhere.

The wake word must be said as a call, not mentioned: "Skyfall, what's the weather" and "Skyfall open
Spotify" count; "Skyfall is the best Bond film", "a sky full of stars" or "hey sky, fall back" don't.
Words Skyfall itself just said that come back through the microphone are never taken as a command.

Timings follow common voice-agent defaults: a turn ends after ~0.55 s of quiet, held up to 1.2 s
when the words so far stop mid-phrase ("open Spotify and"); talking over Skyfall only cuts its
voice after ~0.5 s of continuous speech, so a cough or a click never does.
"""

from __future__ import annotations

import difflib
import re
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

# ------------------------------------------------------------------ detector
FRAME_S = 0.02                 # the microphone delivers 20 ms blocks
START_S = 0.18                 # this much speech-like sound within START_WINDOW_S starts a turn
START_WINDOW_S = 0.4           # (a window, not a run: speech dips between syllables)
BARGE_IN_S = 0.5               # while Skyfall talks: this much speech within BARGE_IN_WINDOW_S stops it
BARGE_IN_WINDOW_S = 0.7
STRICT_FACTOR = 1.3            # ...and it has to be a little louder than usual (residual echo of its voice)
SILENCE_END_S = 0.55           # quiet this long ends a turn...
SILENCE_END_SHORT_S = 0.9      # ...but after only a word or two people often pause ("open ... Spotify")
SILENCE_END_MID_PHRASE_S = 1.2  # ...and longer still when the words so far stop mid-phrase
SHORT_UTTERANCE_S = 0.8
MIN_SPEECH_S = 0.3             # less voiced sound than this in a whole turn: a cough, a click
PAUSE_S = 0.20                 # quiet this long inside a turn is a "pause" (speculative transcription starts)
START_RATIO = 3.2              # frame RMS over the noise floor to count as speech (about +10 dB)
CONTINUE_RATIO = 2.0           # once talking, a lower bar (about +6 dB) keeps soft word endings
ABS_FLOOR = 10 ** (-58 / 20)   # never treat anything quieter than -58 dBFS as speech
CLICK_CREST = 7.0              # peak/RMS above this in a block: an impulse (key, click, tap), not voice
NOISE_UP = 0.01                # the floor climbs over a couple of seconds (a fan turning on)...
NOISE_DOWN = 0.12              # ...and drops quickly when the room gets quieter
WARMUP_S = 0.4                 # at first, learn the room quickly before listening for speech
MAX_TURN_S = 40.0              # a turn that never goes quiet (noise that crept in mid-turn) ends anyway
QUIET_BELOW_TURN = 0.125       # in a turn, quieter than this share of its loudness (-18 dB) is a pause
DIGITAL_SILENCE = 1e-5         # exact silence (a noise gate, a muted mic) says nothing about the room


@dataclass
class Frame:
    rms: float
    speech: bool


class SpeechDetector:
    """Start / end of a spoken turn from 20 ms blocks. ``feed`` returns "start", "end", "cancel" or None.

    "cancel" means a turn that started was too short to be speech after all (drop it quietly).
    The noise floor adapts to the room and impulsive blocks (keyboard, mouse clicks) never count as speech.
    A start is only a candidate: the listener confirms it with a real voice detector and calls
    ``reject()`` if it was not a voice (a fan turning on), which teaches the floor that sound.
    """

    def __init__(self, sr: int = 16000) -> None:
        self.sr = sr
        self.floor = 10 ** (-65 / 20)
        self.in_turn = False
        self.strict = False                   # Skyfall is speaking: ask for more before calling it speech
        self.mid_phrase = False               # the live caption so far ends like "... and" (set by the listener)
        self.hold = False                     # the end-of-turn model says the sentence isn't finished (listener)
        self.adaptive = True                  # False: the room's noise level is learned once, at the start
        self.pause_events = False             # True: also return "pause" / "resume" (see feed)
        self._paused = False
        self._recent: deque[tuple[bool, float]] = deque(maxlen=int(BARGE_IN_WINDOW_S / FRAME_S))
        self._start_frames: list[tuple[bool, float]] = []      # what started the current turn
        self._turn_level = 0.0                # how loud this turn's speech is (slow peak follower)
        self._silence = 0.0                   # consecutive quiet seconds (in a turn)
        self._voiced = 0.0                    # voiced seconds in this turn
        self._length = 0.0                    # length of this turn so far
        self._warm = 0.0                      # seconds seen

    def reset(self) -> None:
        self.in_turn = False
        self.mid_phrase = False
        self.hold = False
        self._paused = False
        self._silence = self._voiced = self._length = 0.0
        self._turn_level = 0.0
        self._recent.clear()

    def reject(self) -> None:
        """The start turned out not to be a voice (the speech check said no): learn it as background."""
        loud = [rms for speech, rms in (*self._start_frames, *self._recent) if speech]
        if loud:
            self.floor = max(self.floor, float(np.median(loud)))
        self.reset()

    def _speech_s(self, window_s: float) -> float:
        n = int(round(window_s / FRAME_S))
        return sum(1 for speech, _ in list(self._recent)[-n:] if speech) * FRAME_S

    def classify(self, block: np.ndarray) -> Frame:
        if block.size == 0:
            return Frame(0.0, False)
        x = block.astype(np.float32, copy=False)
        rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
        crest = float(np.max(np.abs(x))) / rms
        if self.in_turn:
            # Relative to the room and to how loud this turn is: room noise after a loud sentence
            # (or after a noise gate dropped the floor to nothing) is a pause, not more speech.
            bar = max(ABS_FLOOR, self.floor * CONTINUE_RATIO, self._turn_level * QUIET_BELOW_TURN)
        else:
            bar = max(ABS_FLOOR, self.floor * START_RATIO * (STRICT_FACTOR if self.strict else 1.0))
        speech = rms > bar and crest < CLICK_CREST
        return Frame(rms, speech)

    def _learn(self, rms: float, k_up: float = NOISE_UP) -> None:
        if rms < DIGITAL_SILENCE:
            return
        if not self.adaptive and self._warm >= WARMUP_S:
            return                            # fixed: what the room sounded like at the start is what counts
        k = NOISE_DOWN if rms < self.floor else k_up
        self.floor = max(1e-6, self.floor + k * (rms - self.floor))

    def feed(self, block: np.ndarray) -> str | None:
        f = self.classify(block)
        dt = block.size / self.sr
        self._warm += dt
        if self._warm < WARMUP_S:
            self._learn(f.rms, k_up=0.3)
            return None
        if not self.in_turn:
            self._recent.append((f.speech, f.rms))
            if not f.speech:
                if self._speech_s(START_WINDOW_S) == 0.0:
                    self._learn(f.rms)            # only learn the room when nobody seems to be talking
                return None
            heard = (self._speech_s(BARGE_IN_WINDOW_S) if self.strict else self._speech_s(START_WINDOW_S))
            if heard < (BARGE_IN_S if self.strict else START_S):
                return None
            self.in_turn = True
            self._length = self._voiced = heard
            self._silence = 0.0
            self._start_frames = list(self._recent)
            self._turn_level = float(np.median([rms for sp, rms in self._recent if sp] or [f.rms]))
            self._recent.clear()
            return "start"
        self._length += dt
        if f.speech:
            # Follow the turn's loudness: up quickly, down slowly (a softer second half still counts).
            k = 0.3 if f.rms > self._turn_level else 0.01
            self._turn_level += k * (f.rms - self._turn_level)
            self._voiced += dt
            self._silence = 0.0
            if self._length >= MAX_TURN_S:
                self.reset()
                return "end"
            if self._paused:
                self._paused = False
                return "resume"               # you carried on after a pause: whatever it started is stale
            return None
        self._silence += dt
        if self.mid_phrase or self.hold:
            end_after = SILENCE_END_MID_PHRASE_S
        elif self._voiced < SHORT_UTTERANCE_S:
            end_after = SILENCE_END_SHORT_S
        else:
            end_after = SILENCE_END_S
        if self._silence >= end_after or self._length >= MAX_TURN_S:
            voiced = self._voiced
            self.reset()
            return "end" if voiced >= MIN_SPEECH_S else "cancel"
        if (self.pause_events and not self._paused and self._silence >= PAUSE_S
                and self._voiced >= MIN_SPEECH_S):
            self._paused = True
            return "pause"                    # the first moment of quiet: time to start working on the text
        return None


# ------------------------------------------------------------------ addressee
_TRAILING_JOINERS = {"and", "or", "but", "to", "the", "a", "an", "of", "for", "with", "in", "on", "at", "then",
                     "so", "if", "my", "your", "this", "that", "into", "from", "about", "please", "um", "uh"}


def ends_mid_phrase(text: str) -> bool:
    """Do the words so far stop mid-phrase ("open Spotify and", "search for", "type,")?"""
    t = text.strip().lower()
    if not t:
        return False
    if t.endswith((",", "-", "...", "…")):
        return True
    last = re.sub(r"[^\w']", "", t.split()[-1])
    return last in _TRAILING_JOINERS


_LEAD_IN = re.compile(r"^(?:(?:hey|he|hay|hi|ok|okay|yo|so|um|uh|oh|and)\b[\s,.!?-]*)+", re.I)   # "he": a heard "hey"
_PUNCT = re.compile(r"[^\w\s'-]")


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


WAKE_MATCH = 0.9               # how close a heard word must be to the wake word ("skyfal" yes, "skyball" no)
_PAUSE_AFTER = re.compile(r"[,.!?:;\u2026-]$")
# Straight after the wake word (no pause), these make it the subject of a sentence about it, not a call:
# "Skyfall is the best Bond film", "sky fall of the empire", "Skyfall and Spectre", "Skyfall's theme".
_STATEMENT_WORDS = {"is", "was", "are", "were", "be", "been", "has", "had", "have", "of", "and", "or", "nor",
                    "by", "from", "season", "soundtrack", "movie", "film", "song", "theme", "trailer", "itself",
                    "too", "also", "s"}
ECHO_AFTER_S = 5.0             # Skyfall's own words can come back through the mic this long after it stops
ECHO_MATCH = 0.6               # this share of an utterance's words in what Skyfall just said: its echo
_SPEAK_CPS = 15.0              # roughly how fast Skyfall speaks, to know when it will have finished


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class Addressee:
    """Was this utterance for Skyfall? See the module docstring."""

    SESSION_IDLE_S = 120.0                    # a conversation session closes after this long with nothing said

    def __init__(self, wake_word: str = "Skyfall", followup_s: float = 10.0,
                 clock: object = time.monotonic, session_idle_s: float = SESSION_IDLE_S) -> None:
        self.echo_check: object = lambda: True    # the listener points this at the ECHO_TEXT_DROP setting
        self.wake = _squash(wake_word) or "skyfall"
        self.followup_s = followup_s
        self.session_idle_s = session_idle_s
        self._clock = clock
        self._open_until = 0.0
        self._session = False
        self._session_seen = 0.0
        self.muted = False                    # session muted: nothing is heard until unmuted
        self.reason = ""                      # why the last accepted utterance counted: wake | session | window
        self._said: list[tuple[float, list[str]]] = []      # (until, words) Skyfall said recently

    # ------------------------------------------------------- conversation session
    def open_session(self) -> None:
        """Like a call: everything said is for Skyfall until close_session(), mute, or idleness."""
        self._session = True
        self.muted = False
        self._session_seen = self._clock()

    def close_session(self) -> None:
        self._session = False
        self.muted = False

    @property
    def session_open(self) -> bool:
        if self._session and self._clock() - self._session_seen > self.session_idle_s:
            self._session = False             # went idle
        return self._session

    def heard(self) -> None:
        """Something was said (or answered): an open session stays open."""
        if self._session:
            self._session_seen = self._clock()

    def open_window(self, seconds: float | None = None) -> None:
        """You just talked to Skyfall, or it just answered: carry on without the wake word for a while."""
        self._open_until = max(self._open_until, self._clock() + (self.followup_s if seconds is None else seconds))

    def close_window(self) -> None:
        self._open_until = 0.0

    @property
    def window_open(self) -> bool:
        """Is what you say now taken as a command without the wake word?"""
        return self.session_open or self._clock() < self._open_until

    def _is_wake(self, head: str) -> bool:
        return bool(head) and (head == self.wake or (
            len(head) >= 4 and difflib.SequenceMatcher(None, head, self.wake).ratio() >= WAKE_MATCH))

    def strip_wake(self, text: str) -> tuple[bool, str]:
        """(said the wake word as a call, the rest). Tolerates "hey"/"ok" first, the wake word split in
        two ("sky fall") and one-letter slips ("skyfal"); not a mention of it in a sentence."""
        rest = _LEAD_IN.sub("", text.strip())
        words = rest.split()
        for n in (1, 2):
            if len(words) < n:
                break
            if n == 2 and _PAUSE_AFTER.search(words[0]):
                break                           # "hey sky, fall back": a pause splits it, so not the name
            if not self._is_wake(_squash(" ".join(words[:n]))):
                continue
            tail_words = words[n:]
            paused = bool(_PAUSE_AFTER.search(words[n - 1]))
            if tail_words and not paused:
                nxt = re.sub(r"[^\w']", "", tail_words[0].lower())
                if nxt in _STATEMENT_WORDS or nxt.startswith("'"):
                    return False, text.strip()  # a sentence about the word, not a call to Skyfall
            return True, " ".join(tail_words).lstrip(" ,.!?:;-\u2026")
        return False, text.strip()

    def maybe_wake(self, text: str) -> bool:
        """A lenient first look (a cut-off moment of speech is often misheard, "Hey Skyford"): could this
        start with the wake word? Only decides whether to keep listening; the strict check on the whole
        utterance decides whether it is a command."""
        words = _LEAD_IN.sub("", text.strip()).split()
        for n in (1, 2):
            head = _squash(" ".join(words[:n])) if len(words) >= n else ""
            if head and (head[:3] == self.wake[:3] or
                         difflib.SequenceMatcher(None, head, self.wake).ratio() >= 0.6):
                return True
        return False

    # --------------------------------------------------------- its own voice
    def spoke(self, text: str, until: float | None = None) -> None:
        """Skyfall is saying ``text`` (until about ``until``): if those words come back through the
        microphone in the next few seconds, they are its own echo, not a command."""
        words = _words(text)
        if not words:
            return
        now = self._clock()
        end = until if until is not None else now + len(text) / _SPEAK_CPS
        self._said = [(t, w) for t, w in self._said if t + ECHO_AFTER_S > now] + [(end, words)]

    def is_echo(self, text: str) -> bool:
        """Is this mostly words Skyfall itself has just said?"""
        heard = _words(text)
        if len(heard) < 2:
            return False
        now = self._clock()
        for until, said in self._said:
            if now > until + ECHO_AFTER_S:
                continue
            blocks = difflib.SequenceMatcher(None, heard, said, autojunk=False).get_matching_blocks()
            if sum(b.size for b in blocks) / len(heard) >= ECHO_MATCH:
                return True
        return False

    # ------------------------------------------------------------- the verdict
    def listening_freely(self, window_ok: bool = True) -> bool:
        """Is what you say now a command without the wake word? ``window_ok`` False: the follow-up
        window doesn't count (no echo cancellation, so the PC's own audio could be taken as you)."""
        return self.session_open or (window_ok and self.window_open)

    def accept(self, text: str, window_ok: bool = True) -> str | None:
        """The command to run, "" for the wake word alone, or None: not for Skyfall (drop it).
        Sets ``reason``: "wake", "session" or "window"."""
        if self.echo_check() and self.is_echo(text):     # type: ignore[operator]
            return None                         # Skyfall hearing itself
        woke, rest = self.strip_wake(text)
        if woke:
            self.reason = "wake"
            self.open_window()
            self.heard()
            return rest if any(ch.isalnum() for ch in rest) else ""
        if self.session_open or (window_ok and self.window_open):
            self.reason = "session" if self.session_open else "window"
            self.heard()
            return text.strip()
        return None
