"""The local-model tier: when it may run, what it may do, and that it never gets in Claude's way.
A fake Ollama server stands in for the real one (it is unmeasured against a real model: see the report)."""

from __future__ import annotations

import http.server
import json
import math
import os
import re
import socketserver
import sys
import threading
import time
import types
from typing import Any

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_reliability import FakePC

import local_model as lm
import main
from quick_commands import AppEntry, Plan, QuickCommands

LABEL_TO_CODE = {i.label: i.code for i in lm.INTENTS} | {lm.NONE_INTENT.label: "none"}


def choose(command: str) -> str:
    """What a sensible small model would pick for a command (the fake's brain)."""
    c = command.lower()
    rules = [(r"\b(?:open|launch|fire up)\b", "open"), ("unmute", "unmute"), ("mute", "mute"),
             (r"\b(?:down|lower|quieter|softer)\b", "vol_down"),
             (r"\b(?:up|louder|bump|raise)\b", "vol_up"), (r"\d+ ?(?:percent|%)", "vol_set"),
             (r"\b(?:pause|play)\b", "pause"), (r"\b(?:next|skip)\b", "next"), ("desktop", "desktop"),
             (r"\b(?:search|google)\b", "search"), ("switch", "switch")]
    for pattern, code in rules:
        if re.search(pattern, c):
            return code
    return "none"


class FakeOllama:
    """/api/tags and /api/chat, with modes: logprobs, low, none, no_logprobs, disagree, slow, error."""

    def __init__(self, models: tuple[str, ...] = ("qwen3:4b",), mode: str = "logprobs", delay: float = 0.0) -> None:
        self.models, self.mode, self.delay = models, mode, delay
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.slot: str | None = None          # force the value it "copies out" of the command
        self.votes = 0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                return

            def _reply(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                outer.requests.append((self.path, {}))
                self._reply(200, {"models": [{"name": m} for m in outer.models]})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body))
                if outer.delay:
                    time.sleep(outer.delay)
                if outer.mode == "error":
                    return self._reply(500, {"error": "boom"})
                self._reply(200, outer.answer(body))

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def answer(self, body: dict[str, Any]) -> dict[str, Any]:
        user = body["messages"][-1]["content"]
        command = re.search(r"Command: (.*)", user).group(1)  # type: ignore[union-attr]
        if "format" in body:                                            # slot extraction
            key = next(iter(body["format"]["properties"]))
            if self.slot is not None:
                value: Any = self.slot
            elif key == "percent":
                value = int((re.findall(r"\d+", command) or ["50"])[0])
            elif key == "query":
                value = command.split(" for ", 1)[-1]
            else:
                value = next((w for w in ("spotify", "notion", "chrome") if w in command), "app")
            return {"message": {"role": "assistant", "content": json.dumps({key: value})}}
        options = dict(re.findall(r"^([A-Z])\. (.*)$", user, re.M))
        by_code = {LABEL_TO_CODE[label]: letter for letter, label in options.items()}
        letters = sorted(options)
        if self.mode == "disagree":
            self.votes += 1
            letter = letters[self.votes % 3]
        else:
            letter = by_code[choose(command)]
        resp: dict[str, Any] = {"message": {"role": "assistant", "content": letter}, "done": True}
        if body.get("logprobs") and self.mode in ("logprobs", "low"):
            p = 0.97 if self.mode == "logprobs" else 0.6
            other = next(x for x in letters if x != letter)
            resp["logprobs"] = [{"token": letter, "logprob": math.log(p), "top_logprobs": [
                {"token": letter, "logprob": math.log(p)}, {"token": other, "logprob": math.log(1 - p)}]}]
        return resp


@pytest.fixture
def ollama():  # noqa: ANN201
    fake = FakeOllama()
    yield fake
    fake.close()


def make_planner(url: str, **flags: Any) -> tuple[lm.LocalPlanner, QuickCommands]:
    base = {"LOCAL_MODEL": "ollama", "LOCAL_MODEL_NAME": "qwen3:4b", "LOCAL_MODEL_URL": url}
    base.update(flags)
    quick = QuickCommands(FakePC(), apps=[AppEntry("Spotify", "Spotify!App"), AppEntry("Notepad", "Notepad!App")])
    return lm.LocalPlanner(lambda n: base[n], quick.match), quick


def wait_ready(planner: lm.LocalPlanner, state: str = "ready") -> None:
    end = time.monotonic() + 5
    while planner.status().state != state and time.monotonic() < end:
        time.sleep(0.01)
    assert planner.status().state == state


# ------------------------------------------------------------------ the cheap gate and the address rule
@pytest.mark.parametrize("text", ["turn it down a bit", "bump the volume up", "can you pause that please",
                                  "make it quieter", "fire up the spotify thing", "set the sound to 30 percent"])
def test_gate_lets_short_pc_commands_through(text: str) -> None:
    assert lm.gate(text)


@pytest.mark.parametrize("text", [
    "what's the weather in pune", "how do I turn the volume down", "is spotify open", "tell me a joke",
    "open spotify and play my focus playlist", "pause then skip", "turn it down?", "louder",
    "write an email to rahul about tomorrow and then send it", "please remind me to call mom tomorrow",
    "open " + "very " * 12 + "long name", "chat with me about music"])
def test_gate_keeps_questions_compounds_and_long_ones_for_claude(text: str) -> None:
    assert lm.gate(text) is None


def test_only_a_local_address_is_accepted() -> None:
    for ok in ("http://127.0.0.1:11434", "http://localhost:11434/", "http://[::1]:11434"):
        assert lm.loopback_url(ok)
    for bad in ("https://127.0.0.1:11434", "http://192.168.1.5:11434", "http://example.com", "http://127.0.0.1.evil.com",
                "ftp://localhost", "file:///etc/passwd", "localhost:11434", ""):
        assert lm.loopback_url(bad) is None, bad
    with pytest.raises(lm.OllamaError):
        lm.OllamaClient("http://10.0.0.2:11434")
    assert lm.probe("http://10.0.0.2:11434", "m").state == "error"          # nothing is ever sent there


# ------------------------------------------------------------------ inert when off
def test_off_is_inert_no_thread_no_network(ollama: FakeOllama) -> None:
    planner, _ = make_planner(ollama.url, LOCAL_MODEL="off")
    planner.start()
    assert not planner.eligible("turn it down a bit") and planner.plan("turn it down a bit") is None
    assert planner.status().state == "off"
    time.sleep(0.1)
    assert ollama.requests == []
    assert not [t for t in threading.enumerate() if t.name.startswith(("local-model", "local-vote"))]


# ------------------------------------------------------------------ status
def test_status_says_what_is_wrong_and_how_to_fix_it(ollama: FakeOllama) -> None:
    ready = lm.probe(ollama.url, "qwen3:4b")
    assert ready.state == "ready" and "qwen3:4b" in ready.text
    missing = lm.probe(ollama.url, "llama9:70b")
    assert missing.state == "no_model" and "ollama pull llama9:70b" in missing.text
    assert lm.probe(ollama.url, "qwen3").state == "no_model"                       # "qwen3" is not "qwen3:4b"
    ollama.models = ("qwen3:latest",)
    assert lm.probe(ollama.url, "qwen3").state == "ready"                          # but it is "qwen3:latest"
    dead = lm.probe("http://127.0.0.1:9", "qwen3:4b", timeout=0.5)
    assert dead.state == "no_ollama" and "isn't running" in dead.text


def test_turning_it_on_needs_no_restart_it_checks_in_the_background(ollama: FakeOllama) -> None:
    flags: dict[str, Any] = {"LOCAL_MODEL": "off", "LOCAL_MODEL_NAME": "qwen3:4b", "LOCAL_MODEL_URL": ollama.url}
    quick = QuickCommands(FakePC(), apps=[AppEntry("Spotify", "S!")])
    planner = lm.LocalPlanner(lambda n: flags[n], quick.match)
    assert not planner.eligible("turn it down a bit")
    flags["LOCAL_MODEL"] = "ollama"                                                # flipped live in Settings
    assert not planner.eligible("turn it down a bit")                              # first look: not checked yet
    wait_ready(planner)
    assert planner.eligible("turn it down a bit") and not planner.eligible("what time is it?")
    flags["LOCAL_MODEL_NAME"] = "something:else"                                   # a new model is checked again
    planner.eligible("turn it down a bit")
    wait_ready(planner, "no_model")


# ------------------------------------------------------------------ what it does
def test_a_confident_choice_becomes_the_ordinary_instant_command(ollama: FakeOllama) -> None:
    planner, _ = make_planner(ollama.url)
    planner.start()
    wait_ready(planner)
    cases = {"turn it down a bit": ("volume_step", -0.10), "bump the volume up": ("volume_step", 0.10),
             "can you pause that please": ("media", "mediaplaypause"), "skip this one": ("media", "medianext"),
             "set the sound to 30 percent": ("volume_set", 0.3), "show me the desktop thing": ("hotkey", ("win", "d")),
             "mute everything": ("mute", True)}
    for text, (kind, arg) in cases.items():
        plan = planner.plan(text)
        assert plan is not None and plan.kind == kind and plan.arg == arg, (text, plan)
    assert planner.stats["acted"] == len(cases)


def test_names_and_searches_are_copied_out_and_checked(ollama: FakeOllama) -> None:
    planner, _ = make_planner(ollama.url)
    planner.start()
    wait_ready(planner)
    plan = planner.plan("fire up the spotify thing")                    # Spotify is running in FakePC: switch to it
    assert plan is not None and plan.kind in ("focus", "launch_app") and "Spotify" in plan.target
    search = planner.plan("google cheap flights to goa")
    assert search is not None and search.kind == "open_url" and "cheap+flights+to+goa" in search.arg
    ollama.slot = "chrome"                                              # not in the command: a made-up value
    assert planner.plan("fire up the spotify thing") is None
    ollama.slot = None
    assert planner.plan("open the notion app for me") is None           # said, but not installed: Claude decides
    ollama.slot = "80"
    assert planner.plan("set the sound to 30 percent") is None          # a number that was not said


def test_an_unsure_or_off_topic_choice_goes_to_claude(ollama: FakeOllama) -> None:
    planner, _ = make_planner(ollama.url)
    planner.start()
    wait_ready(planner)
    assert planner.plan("make it feel cozy in here") is None            # "something else"
    ollama.mode = "low"                                                 # the model's own probability is only 0.6
    assert planner.plan("turn it down a bit") is None
    assert planner.stats["acted"] == 0 and planner.stats["fell_through"] == 2


def test_without_logprobs_three_shuffled_votes_must_all_agree(ollama: FakeOllama) -> None:
    ollama.mode = "no_logprobs"
    planner, _ = make_planner(ollama.url)
    planner.start()
    wait_ready(planner)
    plan = planner.plan("turn it down a bit")
    assert plan is not None and plan.arg == -0.10
    chats = [b for p, b in ollama.requests if p == "/api/chat"]
    assert len(chats) == 1 + 3                                          # one try for logprobs, then three votes
    orders = {tuple(re.findall(r"^[A-Z]\. (.*)$", b["messages"][-1]["content"], re.M)) for b in chats[1:]}
    assert len(orders) > 1                                              # the options really were reordered
    ollama.mode = "disagree"
    assert planner.plan("turn it down a bit") is None
    assert planner._logprobs is False


def test_nothing_destructive_or_personal_is_ever_acted_on() -> None:
    safe = lm.LocalPlanner._safe
    for kind in ("close_foreground", "close_app", "lock", "group", "missing"):
        assert not safe(Plan(kind))
    assert not safe(Plan("launch_app", "x", "X", personal=True))
    assert not safe(Plan("hotkey", ("alt", "f4"), "x")) and not safe(Plan("hotkey", ("ctrl", "w"), "tab"))
    assert safe(Plan("hotkey", ("win", "d"), "desktop")) and safe(Plan("media", "medianext"))
    assert not {i.code for i in lm.INTENTS} & {"close", "lock", "type", "delete", "send"}


def test_only_the_commands_words_are_sent_never_a_screenshot(ollama: FakeOllama) -> None:
    planner, _ = make_planner(ollama.url)
    planner.start()
    wait_ready(planner)
    planner.plan("turn it down a bit")
    planner.plan("fire up the spotify thing")
    chats = [b for p, b in ollama.requests if p == "/api/chat"]
    assert chats
    for body in chats:
        assert "images" not in json.dumps(body) and set(body) <= {"model", "messages", "stream", "think", "keep_alive",
                                                                  "options", "logprobs", "top_logprobs", "format"}
        assert all(set(m) == {"role", "content"} for m in body["messages"])


def test_a_compound_or_a_question_never_reaches_the_model(ollama: FakeOllama) -> None:
    planner, _ = make_planner(ollama.url)
    planner.start()
    wait_ready(planner)
    before = len(ollama.requests)
    for text in ("open spotify and play focus music", "what's the weather", "turn it down and then mute it"):
        assert not planner.eligible(text) and planner.plan(text) is None
    assert len(ollama.requests) == before


# ------------------------------------------------------------------ never in Claude's way
def test_a_slow_model_is_cut_off_at_the_deadline(ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lm, "LOCAL_TIMEOUT_S", 0.4)
    planner, _ = make_planner(ollama.url)
    planner.start()
    wait_ready(planner)
    ollama.delay = 2.0
    t0 = time.monotonic()
    assert planner.plan("turn it down a bit") is None
    assert time.monotonic() - t0 < 1.0 and planner.stats["timeouts"] == 1


def test_three_failures_in_a_row_pause_the_tier_for_a_while(ollama: FakeOllama) -> None:
    planner, _ = make_planner(ollama.url)
    planner.start()
    wait_ready(planner)
    ollama.mode = "error"
    for _ in range(lm.BREAKER_FAILURES):
        assert planner.plan("turn it down a bit") is None
    assert not planner.eligible("turn it down a bit") and planner.status().text.startswith("Paused")
    ollama.mode = "logprobs"
    assert not planner.eligible("turn it down a bit")                   # still paused...
    planner._paused_until = 0.0
    assert planner.eligible("turn it down a bit") and planner.plan("turn it down a bit") is not None
    planner.refresh()                                                   # "Check" in Settings also resets it
    wait_ready(planner)


def test_normal_answers_do_not_count_as_failures(ollama: FakeOllama) -> None:
    planner, _ = make_planner(ollama.url)
    planner.start()
    wait_ready(planner)
    for _ in range(5):
        assert planner.plan("make it feel cozy in here") is None       # "something else" is not a failure
    assert planner.eligible("turn it down a bit")


def test_the_logprob_parsers_read_both_shapes_and_refuse_a_model_that_is_not_choosing() -> None:
    letters = {"A", "B", "C"}
    native = {"logprobs": [{"token": " B", "logprob": math.log(0.8), "top_logprobs": [
        {"token": " B", "logprob": math.log(0.6)}, {"token": "B", "logprob": math.log(0.2)},
        {"token": "C", "logprob": math.log(0.2)}]}]}
    probs = lm.extract_letter_probs(native, letters)
    assert probs is not None and probs["B"] == pytest.approx(0.8) and probs["C"] == pytest.approx(0.2)
    openai = {"choices": [{"logprobs": {"content": [{"token": "A", "logprob": -0.05, "top_logprobs": [
        {"token": "A", "logprob": -0.05}]}]}}]}
    assert lm.extract_letter_probs(openai, letters) == {"A": 1.0}
    off_topic = {"logprobs": [{"token": "Sure", "logprob": -0.1, "top_logprobs": [
        {"token": "Sure", "logprob": -0.1}, {"token": "A", "logprob": -5.0}]}]}
    assert lm.extract_letter_probs(off_topic, letters) is None
    assert lm.extract_letter_probs({}, letters) is None and lm.extract_letter_probs({"logprobs": []}, letters) is None
    assert lm.first_letter({"message": {"content": " **c**"}}, letters) == "C"
    assert lm.first_letter({"message": {"content": "I think A"}}, letters) is None


def test_slots_must_really_be_in_the_command() -> None:
    assert lm.slot_grounded("spotify", "fire up the spotify thing", "name")
    assert lm.slot_grounded("cheap flights", "google cheap flights to goa", "query")
    assert not lm.slot_grounded("chrome", "fire up the spotify thing", "name")
    assert not lm.slot_grounded("", "x", "name") and not lm.slot_grounded("a" * 70, "a" * 70, "name")
    assert lm.slot_grounded("30", "set the sound to 30 percent", "percent")
    assert not lm.slot_grounded("80", "set the sound to 30 percent", "percent")
    assert not lm.slot_grounded("300", "set the sound to 300 percent", "percent")


# ------------------------------------------------------------------ the hook in main
class FakePlanner:
    def __init__(self, eligible: bool, plan: Any) -> None:
        self._eligible, self._plan = eligible, plan

    def eligible(self, text: str) -> bool:
        return self._eligible

    def plan(self, text: str) -> Any:
        return self._plan


def _app(quick_label: str | None, planner: Any) -> tuple[Any, dict[str, list[Any]]]:
    seen: dict[str, list[Any]] = {"tasks": [], "state": [], "events": [], "noted": [], "ran": [], "said": []}
    app = types.SimpleNamespace(
        local_planner=planner, perception=types.SimpleNamespace(target_window=lambda: 7),
        speaker=types.SimpleNamespace(stop=lambda: None, say=lambda text, sound=None: seen["said"].append(sound)),
        session=types.SimpleNamespace(event=lambda kind, **d: seen["events"].append((kind, d))),
        agent=types.SimpleNamespace(note_finished=lambda c, s: seen["noted"].append(c)),
        ui=types.SimpleNamespace(state=lambda n, i: seen["state"].append((n, i.get("message")))),
        quick=types.SimpleNamespace(run=lambda plan, target: seen["ran"].append(plan) or quick_label),
        log=types.SimpleNamespace(exception=lambda *a, **k: None), _open_followup_after=lambda status: None,
        start_task=lambda text, spec, meta: seen["tasks"].append((text, meta)))
    return app, seen


def _wait(cond: Any) -> None:
    end = time.monotonic() + 3
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)


def test_main_runs_a_confident_local_plan_and_says_done() -> None:
    app, seen = _app("Volume 40%", FakePlanner(True, Plan("volume_step", -0.1)))
    assert main.SkyfallApp._start_local_plan(app, "turn it down a bit", "voice", app.local_planner) is True
    _wait(lambda: seen["state"])
    assert seen["state"] == [("done", "Volume 40%")] and seen["tasks"] == [] and seen["noted"] == ["turn it down a bit"]
    assert seen["events"][0][0] == "local_model" and seen["events"][0][1]["ok"] is True


def test_main_hands_everything_else_to_claude() -> None:
    app, seen = _app(None, FakePlanner(True, None))                     # the model gave nothing
    main.SkyfallApp._start_local_plan(app, "make it cozy", "text", app.local_planner)
    _wait(lambda: seen["tasks"])
    assert seen["tasks"] == [("make it cozy", {"source": "text", "local_model": "fallthrough"})]
    assert seen["state"] == [] and seen["ran"] == []
    app2, seen2 = _app(None, FakePlanner(True, Plan("media", "medianext")))   # the action itself failed
    main.SkyfallApp._start_local_plan(app2, "skip this", "voice", app2.local_planner)
    _wait(lambda: seen2["tasks"])
    assert seen2["tasks"][0][1] == {"source": "voice", "quick_fallback": "media"}
    app3, seen3 = _app("x", types.SimpleNamespace(plan=lambda t: (_ for _ in ()).throw(RuntimeError("boom"))))
    main.SkyfallApp._start_local_plan(app3, "skip this", "voice", app3.local_planner)
    _wait(lambda: seen3["tasks"])
    assert seen3["tasks"][0][1]["local_model"] == "fallthrough"           # even a crash costs nothing


def test_the_try_quick_hook_only_asks_when_eligible() -> None:
    """Existing instant commands and Claude's path are unchanged: a missing or ineligible planner is skipped."""
    quick = QuickCommands(FakePC(), apps=[AppEntry("Spotify", "Spotify!App")])
    asked: list[str] = []

    def app_with(planner: Any) -> Any:
        app = types.SimpleNamespace(
            quick=quick, cfg=types.SimpleNamespace(QUICK_COMMANDS=True), _busy=threading.Lock(),
            log=types.SimpleNamespace(exception=lambda *a, **k: None),
            local_planner=planner, perception=types.SimpleNamespace(target_window=lambda: 1),
            speaker=types.SimpleNamespace(stop=lambda: None, say=lambda *a, **k: None),
            session=types.SimpleNamespace(event=lambda *a, **k: None),
            agent=types.SimpleNamespace(note_finished=lambda *a: None), _open_followup_after=lambda s: None)
        app.ui = types.SimpleNamespace(state=lambda *a: None)
        app.start_task = lambda *a, **k: None
        app._is_personal = lambda text: False
        app._try_open_then = lambda text, source: False
        app._start_local_plan = lambda text, source, planner: asked.append(text) or True
        return app

    text = "turn it down a bit"                                           # no regex rule matches this
    assert main.SkyfallApp._try_quick(app_with(None), text, "text") is False
    assert main.SkyfallApp._try_quick(app_with(FakePlanner(False, None)), text, "text") is False
    assert asked == []
    assert main.SkyfallApp._try_quick(app_with(FakePlanner(True, None)), text, "text") is True
    assert asked == [text]
    for t in [t for t in threading.enumerate() if t.name == "quick-command"]:
        t.join(3)                                                         # the regex command runs on a thread
    assert main.SkyfallApp._try_quick(app_with(FakePlanner(True, None)), "volume up", "text") is True   # regex wins
    assert asked == [text]
    for t in [t for t in threading.enumerate() if t.name == "quick-command"]:
        t.join(3)                                                         # the regex command runs on a thread
