"""A small model on this PC for simple commands the instant (regex) commands don't cover.

"turn it down a bit", "bump the volume", "can you pause that": too loose for a regex, too small to be worth a
round trip to Claude. When switched on (Settings > Advanced) and Ollama has the chosen model, a short command
that clearly asks to operate the PC is mapped to one of a few safe actions. Anything else, and anything the
model is not sure about, goes to Claude exactly as before.

How it stays safe and cheap:

* **Closed set, not free text.** The model picks one option from a lettered list (media, volume, open an app,
  switch window, search, show desktop, minimise) or "something else". It never writes a command to run.
* **A real confidence.** Where Ollama returns token log-probabilities, the confidence is the model's own
  probability for the letter it chose. Where it does not, three runs with the options in different orders must
  all agree. It acts only above a high bar.
* **The target must exist.** The chosen action becomes an ordinary instant command (for example "open spotify")
  and goes through quick_commands' own resolver: the app must be in the Start menu, the window must be open.
  The words the model copied out of the command (an app name, a search, a number) must really be in it.
* **Nothing destructive.** No closing, locking or typing. Only actions quick_commands already treats as safe.
* **Never slows Claude much.** One hard deadline (1.5 s) for the whole attempt. Three timeouts or errors in a
  row switch it off for five minutes. Only the command's own words are sent, never a screenshot, and only to a
  loopback Ollama address.
* **Inert when off.** No thread, no network, no model loaded.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("skyfall.localmodel")

LOCAL_TIMEOUT_S = 1.5            # for the whole attempt; past this, Claude handles the command
CONFIDENCE_MIN = 0.9             # act only at or above this
MAX_WORDS = 10
BREAKER_FAILURES = 3             # timeouts or errors in a row...
BREAKER_PAUSE_S = 300.0          # ...switch the tier off for this long
PROBE_TIMEOUT_S = 2.0
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
ALLOWED_KINDS = frozenset({"launch", "launch_app", "focus", "open_url", "media", "volume_step", "volume_set",
                           "mute", "minimize", "maximize", "hotkey"})
ALLOWED_HOTKEYS = (("win", "d"),)


# ============================================================================= the closed set of actions
@dataclass(frozen=True)
class Intent:
    code: str
    label: str                   # what the model reads
    slot: str = ""               # "", "name", "query" or "percent": one value copied out of the command
    template: str = ""           # the ordinary instant command it becomes ({slot} filled in)


INTENTS: tuple[Intent, ...] = (
    Intent("open", "Open an app, website or folder (the command names it)", "name", "open {slot}"),
    Intent("switch", "Switch to a window or app that is already open (the command names it)", "name",
           "switch to {slot}"),
    Intent("pause", "Play or pause the music or video", template="pause"),
    Intent("next", "Skip to the next song or track", template="next"),
    Intent("previous", "Go back to the previous song or track", template="previous song"),
    Intent("vol_up", "Turn the volume up a bit", template="volume up"),
    Intent("vol_down", "Turn the volume down a bit", template="volume down"),
    Intent("vol_set", "Set the volume to a number (the command gives the number)", "percent", "volume {slot}"),
    Intent("mute", "Mute the sound", template="mute"),
    Intent("unmute", "Unmute the sound", template="unmute"),
    Intent("desktop", "Show the desktop (minimise everything)", template="show desktop"),
    Intent("minimize", "Minimise the current window", template="minimize"),
    Intent("search", "Search the web for something (the command says what)", "query", "search for {slot}"),
)
NONE_INTENT = Intent("none", "Something else: a question, a chat, a task with several steps, or anything "
                             "not in the list above")

_QUESTION_START = re.compile(
    r"^(?:what|what's|whats|who|whom|whose|when|where|why|how|which|is|are|was|were|do|does|did|will|would|"
    r"should|can|could|have|has|tell me|explain|define|calculate|write|draft|summari[sz]e)\b")
_DEVICE_WORDS = re.compile(
    r"\b(?:open|launch|start|run|play|pause|resume|stop|skip|next|previous|back|turn|set|make|put|lower|raise|"
    r"increase|decrease|bump|louder|quieter|softer|mute|unmute|volume|sound|music|song|track|switch|go|show|"
    r"bring|pull|fire|search|google|look|find|minimi[sz]e|desktop)\b")


def gate(text: str) -> str | None:
    """The normalised command if it is short, single-step and clearly about operating the PC, else None.
    Pure and cheap: decides before any network call whether the local model is even worth asking."""
    from quick_commands import _COMPOUND, normalise  # noqa: PLC0415

    if "?" in text:
        return None
    t = normalise(text)
    words = t.split()
    if not 2 <= len(words) <= MAX_WORDS or len(t) > 80:
        return None
    if _COMPOUND.search(t) or _QUESTION_START.match(t) or not _DEVICE_WORDS.search(t):
        return None
    return t


def loopback_url(url: str) -> str | None:
    """The URL without a trailing slash if it is plain http to this PC, else None (commands never leave it)."""
    try:
        parts = urllib.parse.urlsplit(url.strip())
        host = (parts.hostname or "").lower()
    except ValueError:
        return None
    if parts.scheme != "http" or host not in {h.strip("[]") for h in LOOPBACK_HOSTS}:
        return None
    return f"http://{parts.netloc}".rstrip("/")


# ============================================================================= talking to Ollama
class OllamaError(Exception):
    pass


class OllamaClient:
    """The two calls we need, over plain loopback HTTP. No proxy is ever used for them."""

    def __init__(self, base_url: str) -> None:
        url = loopback_url(base_url)
        if url is None:
            raise OllamaError("The local model address must be http://127.0.0.1 or http://localhost "
                              "(commands never leave this PC).")
        self.base = url
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, path: str, body: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310 - the base URL is checked to be http on this PC
            self.base + path, data=data, headers={"Content-Type": "application/json"} if data else {})
        try:
            with self._opener.open(req, timeout=max(0.05, timeout)) as resp:
                raw = resp.read(4 * 1024 * 1024)
        except urllib.error.HTTPError as exc:
            raise OllamaError(f"HTTP {exc.code}") from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise OllamaError(str(getattr(exc, "reason", exc))) from exc
        try:
            out = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise OllamaError("not JSON") from exc
        if not isinstance(out, dict):
            raise OllamaError("unexpected reply")
        return out

    def models(self, timeout: float = PROBE_TIMEOUT_S) -> list[str]:
        out = self._request("/api/tags", None, timeout)
        return [str(m.get("name", "")) for m in out.get("models", []) if isinstance(m, dict)]

    def chat(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        try:
            return self._request("/api/chat", payload, timeout)
        except OllamaError as exc:
            if "think" in payload and "400" in str(exc):
                return self._request("/api/chat", {k: v for k, v in payload.items() if k != "think"}, timeout)
            raise


@dataclass
class Status:
    state: str = "off"           # off | checking | no_ollama | no_model | ready | error
    text: str = "Off"
    models: list[str] = field(default_factory=list)


def model_installed(models: list[str], name: str) -> bool:
    name = name.strip()
    return bool(name) and any(m in (name, f"{name}:latest") for m in models)


def probe(url: str, name: str, timeout: float = PROBE_TIMEOUT_S) -> Status:
    """Is Ollama there, and does it have the model? One short request."""
    try:
        client = OllamaClient(url)
    except OllamaError as exc:
        return Status("error", str(exc))
    try:
        models = client.models(timeout)
    except OllamaError:
        return Status("no_ollama", f"Ollama isn't running at {client.base}. Install it from ollama.com and start it.")
    if not model_installed(models, name):
        return Status("no_model", f"Ollama is running, but {name} isn't installed. "
                                  f"In a terminal, run: ollama pull {name}", models)
    return Status("ready", f"Ready: {name}", models)


# ============================================================================= choosing an action
def letter_for(i: int) -> str:
    return chr(ord("A") + i)


def build_messages(text: str, options: list[Intent]) -> list[dict[str, str]]:
    lines = "\n".join(f"{letter_for(i)}. {o.label}" for i, o in enumerate(options))
    system = ("You choose which option best matches one short command given to a Windows PC assistant. "
              "Reply with the option letter only. If the command is a question, a conversation, needs several "
              "steps or is unclear, choose the 'something else' option.")
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Command: {text}\n\nOptions:\n{lines}\n\nLetter:"}]


def extract_letter_probs(resp: dict[str, Any], letters: set[str]) -> dict[str, float] | None:
    """The model's own probability for each option letter from the first token's log-probabilities, or None
    if the reply carries none (older Ollama) or the model was not choosing a letter."""
    entries: Any = resp.get("logprobs")
    if not entries:
        choice = (resp.get("choices") or [{}])[0] if isinstance(resp.get("choices"), list) else {}
        inner = choice.get("logprobs") if isinstance(choice, dict) else None
        entries = inner.get("content") if isinstance(inner, dict) else None
    if not isinstance(entries, list) or not entries or not isinstance(entries[0], dict):
        return None
    first = entries[0]
    candidates = first.get("top_logprobs") or [{"token": first.get("token"), "logprob": first.get("logprob")}]
    probs: dict[str, float] = {}
    for cand in candidates:
        if not isinstance(cand, dict) or not isinstance(cand.get("logprob"), (int, float)):
            continue
        token = str(cand.get("token", "")).strip().upper()
        if token in letters:
            probs[token] = probs.get(token, 0.0) + math.exp(float(cand["logprob"]))
    mass = sum(probs.values())
    if mass < 0.5:
        return None                      # the model was spending its probability on something else
    return {k: v / mass for k, v in probs.items()}


def first_letter(resp: dict[str, Any], letters: set[str]) -> str | None:
    content = str((resp.get("message") or {}).get("content", "")) if isinstance(resp.get("message"), dict) else ""
    for ch in content.strip().upper():
        if ch in letters:
            return ch
        if not ch.isspace() and ch not in "*.:()[]\"'":
            return None
    return None


def slot_grounded(slot: str, text: str, kind: str) -> bool:
    """The value the model copied out of the command must really be in it."""
    slot = slot.strip().lower()
    if not slot:
        return False
    words = set(re.findall(r"[a-z0-9']+", text.lower()))
    if kind == "percent":
        return slot.isdigit() and 0 <= int(slot) <= 100 and slot in re.findall(r"\d+", text)
    return all(w in words for w in re.findall(r"[a-z0-9']+", slot)) and len(slot) <= 60


class LocalPlanner:
    """Asks the local model about one short command. ``resolver`` is QuickCommands.match: it turns the chosen
    action's ordinary command text into a plan, and checks the app or window exists."""

    def __init__(self, flag: Callable[[str], Any], resolver: Callable[[str], Any],
                 client_factory: Callable[[str], Any] = OllamaClient,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._flag = flag
        self._resolve = resolver
        self._client_factory = client_factory
        self._clock = clock
        self._lock = threading.Lock()
        self._status = Status()
        self._probed_key: tuple[str, str] | None = None
        self._probing = False
        self._logprobs: bool | None = None            # None: not known yet
        self._failures = 0
        self._paused_until = 0.0
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        self.stats = {"asked": 0, "acted": 0, "fell_through": 0, "timeouts": 0, "last_ms": 0.0}

    # ------------------------------------------------------------ status
    def enabled(self) -> bool:
        return self._flag("LOCAL_MODEL") == "ollama"

    def status(self) -> Status:
        with self._lock:
            if not self.enabled():
                return Status()
            st = self._status
            if st.state == "ready" and self._paused_until > self._clock():
                return Status("ready", f"Paused for a few minutes: {st.text}", st.models)
            return st

    def start(self) -> None:
        """Check Ollama in the background if the tier is on. Nothing happens when it is off."""
        if self.enabled():
            self._ensure_probe()

    def refresh(self) -> None:
        """Check again now (the Settings 'Check' button)."""
        with self._lock:
            self._probed_key = None
        self._failures, self._paused_until = 0, 0.0
        self._ensure_probe()

    def _ensure_probe(self) -> None:
        key = (str(self._flag("LOCAL_MODEL_URL")), str(self._flag("LOCAL_MODEL_NAME")))
        with self._lock:
            if self._probing or self._probed_key == key:
                return
            self._probing = True
            self._probed_key = key
            self._status = Status("checking", "Checking for Ollama\u2026")

        def work() -> None:
            st = probe(*key)
            with self._lock:
                self._status, self._probing = st, False
            log.info("local model: %s", st.text)

        threading.Thread(target=work, name="local-model-probe", daemon=True).start()

    # ------------------------------------------------------------ the gate (no network)
    def eligible(self, text: str) -> bool:
        if not self.enabled():
            return False
        self._ensure_probe()                           # lazy: turning it on in Settings needs no restart
        if self.status().state != "ready" or self._paused_until > self._clock():
            return False
        return gate(text) is not None

    # ------------------------------------------------------------ the attempt
    def plan(self, text: str) -> Any | None:
        """A quick_commands Plan for this command, or None (Claude handles it). Blocks for at most
        LOCAL_TIMEOUT_S."""
        normalised = gate(text)
        if normalised is None or not self.enabled():
            return None
        t0 = self._clock()
        deadline = t0 + LOCAL_TIMEOUT_S
        self.stats["asked"] += 1
        plan = None
        try:
            client = self._client_factory(str(self._flag("LOCAL_MODEL_URL")))
            plan = self._attempt(client, normalised, deadline)
            self._failures = 0
        except (OllamaError, TimeoutError, concurrent.futures.TimeoutError) as exc:
            self._failures += 1
            self.stats["timeouts"] += 1
            log.info("local model gave nothing in time (%s)", exc)
            if self._failures >= BREAKER_FAILURES:
                self._paused_until = self._clock() + BREAKER_PAUSE_S
                self._failures = 0
                log.warning("local model paused for %d s after repeated failures", BREAKER_PAUSE_S)
        except Exception:
            log.exception("local model attempt failed")
        self.stats["last_ms"] = round((self._clock() - t0) * 1000, 1)
        self.stats["acted" if plan is not None else "fell_through"] += 1
        return plan

    def _left(self, deadline: float) -> float:
        left = deadline - self._clock()
        if left <= 0.05:
            raise TimeoutError("out of time")
        return left

    def _payload(self, messages: list[dict[str, str]], *, seed: int, logprobs: bool,
                 fmt: dict[str, Any] | None = None, tokens: int = 1) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": str(self._flag("LOCAL_MODEL_NAME")), "messages": messages, "stream": False, "think": False,
            "keep_alive": "10m", "options": {"temperature": 0, "num_predict": tokens, "seed": seed}}
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = 20
        if fmt is not None:
            body["format"] = fmt
        return body

    def _attempt(self, client: Any, text: str, deadline: float) -> Any | None:
        intent, confidence = self._choose(client, text, deadline)
        if intent is None or intent is NONE_INTENT or confidence < CONFIDENCE_MIN:
            return None
        canonical = intent.template
        if intent.slot:
            value = self._slot(client, text, intent, deadline)
            if value is None:
                return None
            canonical = intent.template.format(slot=value)
        from quick_commands import parse  # noqa: PLC0415

        if parse(canonical) is None:
            return None
        plan = self._resolve(canonical)                 # the app / window must exist
        if plan is None or not self._safe(plan):
            return None
        return plan

    @staticmethod
    def _safe(plan: Any) -> bool:
        kind = getattr(plan, "kind", "")
        if kind not in ALLOWED_KINDS or getattr(plan, "personal", False):
            return False
        return kind != "hotkey" or tuple(plan.arg) in ALLOWED_HOTKEYS

    def _choose(self, client: Any, text: str, deadline: float) -> tuple[Intent | None, float]:
        options = [*INTENTS, NONE_INTENT]
        letters = {letter_for(i) for i in range(len(options))}
        if self._logprobs is not False:
            resp = client.chat(self._payload(build_messages(text, options), seed=0, logprobs=True),
                               self._left(deadline))
            probs = extract_letter_probs(resp, letters)
            if probs:
                self._logprobs = True
                best = max(probs, key=lambda k: probs[k])
                return options[ord(best) - ord("A")], probs[best]
            self._logprobs = False                       # this Ollama returns none: vote instead
        return self._vote(client, text, options, letters, deadline)

    def _vote(self, client: Any, text: str, options: list[Intent], letters: set[str],
              deadline: float) -> tuple[Intent | None, float]:
        """Three runs with the options in different orders must all pick the same action."""
        rng = random.Random(zlib.crc32(text.encode("utf-8")))
        runs: list[list[Intent]] = []
        for _ in range(3):
            shuffled = [*options[:-1]]
            rng.shuffle(shuffled)
            runs.append([*shuffled, NONE_INTENT])
        if self._pool is None:
            self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="local-vote")
        futures = [self._pool.submit(client.chat,
                                     self._payload(build_messages(text, order), seed=i + 1, logprobs=False),
                                     self._left(deadline)) for i, order in enumerate(runs)]
        picks: list[Intent | None] = []
        for fut, order in zip(futures, runs, strict=True):
            resp = fut.result(timeout=self._left(deadline))
            letter = first_letter(resp, letters)
            picks.append(order[ord(letter) - ord("A")] if letter else None)
        if picks[0] is not None and all(p is picks[0] for p in picks):
            return picks[0], 1.0
        return None, 0.0

    def _slot(self, client: Any, text: str, intent: Intent, deadline: float) -> str | None:
        key = intent.slot
        schema = {"type": "object", "required": [key], "additionalProperties": False,
                  "properties": {key: {"type": "integer", "minimum": 0, "maximum": 100} if key == "percent"
                                 else {"type": "string", "maxLength": 60}}}
        what = {"name": "the name of the app, site or window, copied exactly as said",
                "query": "what to search for, copied exactly as said",
                "percent": "the volume number as an integer"}[key]
        messages = [{"role": "system", "content": f"Reply with JSON only. {key} is {what}."},
                    {"role": "user", "content": f"Command: {text}\nAction: {intent.label}"}]
        resp = client.chat(self._payload(messages, seed=0, logprobs=False, fmt=schema, tokens=60),
                           self._left(deadline))
        try:
            value = json.loads(str((resp.get("message") or {}).get("content", "")))[key]
        except (ValueError, KeyError, TypeError):
            return None
        value = str(value).strip()
        return value if slot_grounded(value, text, key) else None
