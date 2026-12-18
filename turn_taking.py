"""Turn-taking helpers: saving the time between "you stopped talking" and "the command goes".

Three small, separately switchable ideas live here, all used by voice_input.VoiceCommandListener:

* ``Speculator``: at the first short pause in what you're saying, start turning the audio so far into
  text. If you carry on, the result is thrown away; if the turn ends there, that text is used at once
  instead of starting the decode then. (SPECULATIVE_DECODE)
* ``end_decision``: what to do at that pause: end the turn now, keep waiting as usual, or wait longer.
  It combines the text, the optional "is the sentence finished?" model (smart_turn.py), and a list of
  commands people don't carry on after ("volume up", "next", "stop"). (END_OF_TURN, QUICK_END)
* ``is_stop_phrase``: "stop", "cancel", "never mind": a bare cancel, not a new command. (SPEECH_CANCEL_WORDS)
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from hands_free import ends_mid_phrase

log = logging.getLogger("skyfall.turn")

SAMPLE_RATE = 16000
SPEC_MIN_S = 0.6               # don't speculate on less audio than this
SPEC_WAIT_S = 3.0              # wait this long for a running speculative decode before decoding again
SPEC_TAIL_QUIET = 0.25         # audio after the speculative snapshot must be this much quieter than speech
SMART_END_P = 0.90             # the model is this sure the sentence is finished: end the turn now...
SMART_HOLD_P = 0.35            # ...and this unsure (or less): the sentence isn't finished, wait longer
SMART_MIN_WORDS = 6            # ...but never end early on fewer words (short commands often carry on)
TERMINAL_SILENCE_S = 0.2       # a complete "volume up" needs only this much quiet


# ---------------------------------------------------------------- speculative decode
@dataclass
class _Job:
    version: int
    n: int                                     # samples of audio it was given
    done: threading.Event = field(default_factory=threading.Event)
    text: str | None = None


def _frame_rms(audio: np.ndarray, frame: int = 320) -> np.ndarray:
    n = audio.size // frame
    if n == 0:
        return np.zeros(0, np.float32)
    return np.sqrt(np.mean(np.square(audio[: n * frame].reshape(n, frame)), axis=1))


def quiet_after(audio: np.ndarray, start: int) -> bool:
    """Is everything from sample ``start`` on quiet, compared with how loud the speech before it was?"""
    tail = audio[start:]
    if tail.size < 320:
        return True
    speech = float(np.percentile(_frame_rms(audio[:start]), 90)) if start >= 320 else 0.0
    return float(_frame_rms(tail).max()) <= max(SPEC_TAIL_QUIET * speech, 0.004)


class Speculator:
    """One speculative decode at a time, tied to a "version" that any later speech makes stale."""

    def __init__(self, transcribe: Callable[[np.ndarray], str]) -> None:
        self._transcribe = transcribe
        self._lock = threading.Lock()
        self._version = 0
        self._job: _Job | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speculate")
        self.started = self.used = self.discarded = 0       # for tests and the timing log

    def new_turn(self) -> None:
        """A new recording begins: nothing from before applies."""
        with self._lock:
            self._version += 1
            self._job = None

    def cancel(self) -> None:
        """Speech resumed (or the turn was dropped): a running or finished result no longer applies."""
        with self._lock:
            self._version += 1
            if self._job is not None:
                self.discarded += 1

    def start(self, audio: np.ndarray) -> bool:
        """Begin decoding ``audio`` (the turn so far). False if one is already running or it is too short."""
        if audio.size < SPEC_MIN_S * SAMPLE_RATE:
            return False
        with self._lock:
            if self._job is not None and self._job.version == self._version and not self._job.done.is_set():
                return False                    # a current decode is already running
            if self._job is not None and not self._job.done.is_set():
                return False                    # a stale one still running: one at a time (bounded CPU)
            job = _Job(self._version, audio.size)
            self._job = job
            self.started += 1
        snapshot = audio.copy()
        self._pool.submit(self._run, job, snapshot)
        return True

    def _run(self, job: _Job, audio: np.ndarray) -> None:
        try:
            job.text = self._transcribe(audio)
        except Exception as exc:  # noqa: BLE001 - never break a turn over a speculative decode
            log.debug("speculative decode failed: %s", exc)
            job.text = None
        finally:
            job.done.set()

    def peek(self, timeout_s: float = 0.0) -> str | None:
        """The text of the current speculative decode, if it has finished (waiting up to ``timeout_s``)."""
        with self._lock:
            job = self._job if self._job is not None and self._job.version == self._version else None
        if job is None:
            return None
        if not job.done.wait(timeout_s):
            return None
        with self._lock:
            return job.text if job.version == self._version else None

    def text_for(self, audio: np.ndarray, wait_s: float = SPEC_WAIT_S) -> str | None:
        """The final text for ``audio`` (the whole turn) from the speculative decode, or None when there
        isn't a valid one: speech resumed since, the audio doesn't start with what was decoded, or what
        came after it wasn't quiet. Waits for a decode that is still running (it started earlier than a
        new one would)."""
        with self._lock:
            job = self._job
            if job is None or job.version != self._version:
                return None
        if not job.done.wait(wait_s):
            return None
        with self._lock:
            if job.version != self._version or job.text is None:
                return None
            if audio.size < job.n or not quiet_after(audio, job.n):
                self.discarded += 1
                return None
            self.used += 1
            return job.text


# ----------------------------------------------------------------- end of turn
def _terminal_kinds() -> frozenset[str]:
    # Commands that people don't carry on after: media keys, volume, mute, window controls, lock.
    # NOT "open X", "switch to X" or a search: those are very often followed by "and ...".
    return frozenset({"media", "volume_step", "volume_set", "mute", "hotkey", "minimize", "maximize",
                      "close_foreground", "lock"})


_STOP = re.compile(r"^(?:stop|cancel|abort|enough|wait|hold on|hang on|never ?mind|forget it|stop it|stop that|"
                   r"cancel that|cancel it|stop that now|stop right there|that's enough|thats enough|"
                   r"that is enough|stop everything|stop now|no stop|ok stop|okay stop)$")
_STOP_FILLER_START = re.compile(r"^(?:(?:hey|ok|okay|um|uh|oh|no|please|yes|sky ?fall)\b[\s,.!?-]*)+")
_STOP_FILLER_END = re.compile(r"(?:[\s,.!?-]+(?:please|now|sky ?fall|thanks|thank you))+$")


def is_stop_phrase(text: str) -> bool:
    """Just a stop word ("stop", "cancel that", "never mind", "Skyfall, wait"): a cancel, not a command."""
    t = re.sub(r"[^\w\s'-]", " ", text.lower().replace("\u2019", "'"))
    t = " ".join(t.split())
    t = _STOP_FILLER_END.sub("", _STOP_FILLER_START.sub("", t)).strip()
    return bool(t) and bool(_STOP.match(t))


def terminal_command(text: str) -> bool:
    """Is ``text`` a whole instant command that people don't extend ("volume up", "next song", "pause",
    "lock the computer")? Pure: nothing is run."""
    try:
        import quick_commands as qc  # noqa: PLC0415 - light, pure module

        t = qc.normalise(text)
        if not t or len(t.split()) > 6 or qc._COMPOUND.search(t):  # noqa: SLF001 - "...and..." goes to Claude
            return False
        if is_stop_phrase(text):
            return True
        plan = qc.parse(text)
    except Exception:  # noqa: BLE001
        return False
    return plan is not None and plan.kind in _terminal_kinds()


def end_decision(text: str | None, p_complete: float | None, *, terminal_gate: bool, smart: bool) -> str:
    """At a short pause: "end" (the turn is over now), "wait" (carry on as usual) or "hold" (wait longer).

    * words that stop mid-phrase ("open Spotify and") always wait;
    * a complete command people don't carry on after ("volume up") ends at once (terminal_gate);
    * with the smart model: confident-and-long ends, unsure holds. Audio alone can't tell a finished
      "open Spotify" from one about to continue ("... and play focus"), so a short text never ends early.
    """
    if text and ends_mid_phrase(text):
        return "wait"
    if terminal_gate and text and terminal_command(text):
        return "end"
    if smart and p_complete is not None:
        if p_complete >= SMART_END_P and text and len(text.split()) >= SMART_MIN_WORDS:
            return "end"
        if p_complete <= SMART_HOLD_P:
            return "hold"
    return "wait"
