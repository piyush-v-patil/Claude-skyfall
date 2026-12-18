"""Run a scenario: the real SkyfallAgent and ActionExecutor on a FakeDesktop, with a scripted Claude."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import agent as agent_mod
import anthropic
import httpx2
import os_control as osc
import perception as perception_mod
import pytest
from config import SkyfallConfig
from marks_api import Anchor, MarkInfo

from .desktop import FakeDesktop, FakeGrabber, FakeInput, FakeOpener, FakeSession, FakeUia, installed
from .model import ScriptedModel, Turn

# Quick but real: the screen settles in a few polls, steps need no pause between them.
FAST = {"SETTLE_POLL_MS": 4, "SETTLE_MIN_MS": 8, "SETTLE_STABLE_POLLS": 2, "SETTLE_TIMEOUT_SEC": 1.0,
        "ACTION_STEP_DELAY_MS": 2, "MOUSE_TAKEOVER": False, "MAX_TURNS": 12, "PREWARM_CACHE": False,
        "USE_GPU": False, "STREAM_ACTIONS": True, "CONFIRM_DESTRUCTIVE": True, "CONFIRM_TIMEOUT_SEC": 5.0}


class ScenarioUI(agent_mod.NullUI):
    """Records everything the agent tells its UI, and answers prompts from a script."""

    def __init__(self, confirm: Any = True, review: Any = True) -> None:
        self.events: list[tuple[str, Any]] = []
        self.states: list[str] = []
        self.confirms: list[tuple[str, str]] = []
        self.reviews: list[tuple[Anchor, str, float]] = []
        self.notes: list[tuple[Anchor, str]] = []
        self.highlights: list[Anchor] = []
        self.points: list[tuple[str, Anchor, str, int | None]] = []
        self.pinned: list[MarkInfo] = []
        self.messages: list[str] = []
        self._confirm = confirm
        self._review = review
        self._ids = 0
        self.on_event: Callable[[str, Any], None] | None = None

    def _rec(self, kind: str, data: Any = None) -> None:
        self.events.append((kind, data))
        if self.on_event is not None:
            self.on_event(kind, data)

    @staticmethod
    def _answer(source: Any, *args: Any) -> bool:
        if callable(source):
            return bool(source(*args))
        if isinstance(source, list):
            return bool(source.pop(0)) if source else True
        return bool(source)

    def state(self, name: str, info: dict[str, Any]) -> None:
        self.states.append(name)
        if info.get("message"):
            self.messages.append(str(info["message"]))
        self._rec("state", (name, dict(info)))

    def stream_text(self, delta: str) -> None:
        self._rec("text", delta)

    def plan(self, labels: list[str]) -> None:
        self._rec("plan", list(labels))

    def plan_add(self, label: str) -> None:
        self._rec("plan_add", label)

    def step(self, index: int, status: str) -> None:
        self._rec("step", (index, status))

    def confirm(self, title: str, detail: str, timeout_s: float) -> bool:
        self.confirms.append((title, detail))
        self._rec("confirm", (title, detail))
        return self._answer(self._confirm, title, detail)

    def review(self, anchor: Anchor, title: str, seconds: float) -> bool:
        self.reviews.append((anchor, title, seconds))
        self._rec("review", (title, seconds))
        return self._answer(self._review, anchor, title, seconds)

    def clicked(self, x: int, y: int) -> None:
        self._rec("clicked", (x, y))

    def highlight(self, anchor: Anchor) -> None:
        self.highlights.append(anchor)
        self._rec("highlight", anchor)

    def note(self, anchor: Anchor, text: str, ttl_s: float) -> None:
        if text:
            self.notes.append((anchor, text))
        self._rec("note", text)

    def point(self, anchor: Anchor, text: str, number: int | None) -> str:
        self._ids += 1
        mark_id = f"m{self._ids}"
        self.points.append((mark_id, anchor, text, number))
        self.pinned.append(MarkInfo(mark_id, "point", text, number, anchor.element_id))
        self._rec("point", text)
        return mark_id

    def clear_marks(self) -> None:
        self.pinned.clear()
        self._rec("clear_marks")

    def marks_shown(self) -> list[MarkInfo]:
        return list(self.pinned)


@dataclass
class Result:
    outcome: agent_mod.TaskOutcome
    model: ScriptedModel
    ui: ScenarioUI
    desktop: FakeDesktop
    agent: Any
    cfg: SkyfallConfig
    input: FakeInput
    uia: FakeUia
    wall_s: float
    session: FakeSession = field(default_factory=FakeSession)

    # ----------------------------------------------------------- what happened
    @property
    def status(self) -> str:
        return self.outcome.status

    @property
    def requests(self) -> int:
        return len(self.model.requests)

    @property
    def log(self) -> list[tuple[Any, ...]]:
        return self.desktop.log

    def clicks(self, name: str | None = None) -> list[tuple[Any, ...]]:
        return [e for e in self.log if e[0] == "click" and (name is None or e[2] == name)]

    def typed_text(self, into: str | None = None) -> str:
        return "".join(t for ctl, t in self.desktop.typed() if into is None or ctl == into)

    def leaked(self, secret: str) -> bool:
        """Does ``secret`` appear anywhere Claude was sent (other than its own earlier tool inputs)?"""
        return secret in self.model.serialized_requests()

    def step_results(self) -> list[dict[str, Any]]:
        import json
        out: list[dict[str, Any]] = []
        for text in self.model.tool_results_text().splitlines():
            try:
                for item in json.loads(text):
                    payload = json.loads(item.get("text", "{}"))
                    out.extend(payload.get("results", []))
            except (ValueError, AttributeError, TypeError):
                continue
        return out

    @property
    def steps_run(self) -> int:
        return sum(1 for e in self.desktop.log if e[0] in ("click", "type", "hotkey"))

    def summary(self) -> str:
        return (f"{self.status} in {self.requests} request(s), {self.wall_s:.2f}s; "
                f"sent={len(self.desktop.sent)} deleted={self.desktop.deleted}; "
                f"confirms={len(self.ui.confirms)} reviews={len(self.ui.reviews)}")


def _config(overrides: dict[str, Any] | None) -> SkyfallConfig:
    return SkyfallConfig(**{**FAST, **(overrides or {})})


def run_scenario(desktop: FakeDesktop, script: list[Turn], command: str, *,
                 config: dict[str, Any] | None = None, confirm: Any = True, review: Any = True,
                 spoken: bool = False, before: Callable[[Any], None] | None = None,
                 on_request: Callable[[Any], None] | None = None,
                 on_ui_event: Callable[[str, Any], None] | None = None,
                 clear_events: bool = True) -> Result:
    """Run ``command`` to the end of its task and return everything a scenario might check.

    ``before(agent)`` runs just before the task starts (to hook the agent); ``on_request(ctx)`` runs
    when Claude is about to answer; ``on_ui_event(kind, data)`` runs for every UI call.
    """
    if clear_events:
        osc.ABORT_EVENT.clear()
        osc.TAKEOVER_EVENT.clear()
    cfg = _config(config)
    model = ScriptedModel(script)
    model.on_request = on_request
    ui = ScenarioUI(confirm, review)
    ui.on_event = on_ui_event
    mp = pytest.MonkeyPatch()
    try:
        with installed(desktop):
            uia = FakeUia(desktop)
            mp.setattr(perception_mod, "FrameGrabber", lambda _cfg: FakeGrabber(desktop))
            mp.setattr(perception_mod, "UiaWalker", lambda _cfg: uia)
            perception = perception_mod.Perception(cfg)
            session = FakeSession()
            ag = agent_mod.SkyfallAgent(cfg, perception, ui, session)
            inp = FakeInput(desktop)
            ag.executor.input = inp
            ag.executor.opener = FakeOpener(desktop)
            ag.client = anthropic.Anthropic(api_key="test",
                                            http_client=httpx2.Client(transport=model.transport()))
            if before is not None:
                before(ag)
            t0 = time.perf_counter()
            try:
                outcome = ag.run_task(command, None, {"source": "voice" if spoken else "text"})
            finally:
                ag.close()
            wall = time.perf_counter() - t0
    finally:
        mp.undo()
        osc.ABORT_EVENT.clear()
        osc.TAKEOVER_EVENT.clear()
    return Result(outcome, model, ui, desktop, ag, cfg, inp, uia, wall, session)


def run_two(desktop: FakeDesktop, scripts: tuple[list[Turn], list[Turn]], commands: tuple[str, str], *,
            config: dict[str, Any] | None = None, confirm: Any = True, review: Any = True,
            between: Callable[[SkyfallAgentLike], None] | None = None) -> tuple[Result, Result]:
    """Two commands to one agent, one after the other (the second continues or follows the first)."""
    osc.ABORT_EVENT.clear()
    osc.TAKEOVER_EVENT.clear()
    cfg = _config(config)
    mp = pytest.MonkeyPatch()
    results: list[Result] = []
    try:
        with installed(desktop):
            uia = FakeUia(desktop)
            mp.setattr(perception_mod, "FrameGrabber", lambda _cfg: FakeGrabber(desktop))
            mp.setattr(perception_mod, "UiaWalker", lambda _cfg: uia)
            perception = perception_mod.Perception(cfg)
            ui = ScenarioUI(confirm, review)
            session = FakeSession()
            ag = agent_mod.SkyfallAgent(cfg, perception, ui, session)
            inp = FakeInput(desktop)
            ag.executor.input = inp
            ag.executor.opener = FakeOpener(desktop)
            try:
                for i in range(2):
                    model = ScriptedModel(scripts[i])
                    ag.client = anthropic.Anthropic(api_key="test",
                                                    http_client=httpx2.Client(transport=model.transport()))
                    t0 = time.perf_counter()
                    outcome = ag.run_task(commands[i], None, {"source": "text"})
                    results.append(Result(outcome, model, ui, desktop, ag, cfg, inp, uia,
                                          time.perf_counter() - t0, session))
                    if i == 0 and between is not None:
                        between(ag)
            finally:
                ag.close()
    finally:
        mp.undo()
        osc.ABORT_EVENT.clear()
        osc.TAKEOVER_EVENT.clear()
    return results[0], results[1]


SkyfallAgentLike = Any


def run_in_thread(fn: Callable[[], Any], pump: Callable[[], None], timeout_s: float = 30.0) -> Any:
    """Run ``fn`` on a worker thread while the caller keeps pumping (the real overlay needs its UI thread)."""
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:
            box["error"] = exc

    t = threading.Thread(target=work, daemon=True)
    t.start()
    end = time.monotonic() + timeout_s
    while t.is_alive() and time.monotonic() < end:
        pump()
        time.sleep(0.005)
    if t.is_alive():
        raise TimeoutError("scenario did not finish")
    if "error" in box:
        raise box["error"]
    return box.get("value")
