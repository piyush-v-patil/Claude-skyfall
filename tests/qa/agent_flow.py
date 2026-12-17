"""The real agent loop (mocked Claude API, fake input, fake screen) driving the real overlay.

``run_agent_task`` plays one task end to end on the fake clock: every UI call the agent makes is forwarded to
the OverlayController and snapshotted, so what the user would see is checked exactly as the agent produces it
(order, repeats, text), not as a hand-written timeline imagines it.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))                    # tests/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root

import agent as agent_mod
import anthropic
import httpx2
from config import SkyfallConfig

import session_replay as sr


def _sse(events: list[dict[str, Any]]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def message(model: str, blocks: list[dict[str, Any]], stop: str = "tool_use") -> bytes:
    """A streamed reply: text word by word, tool input in small JSON pieces (as the API streams it)."""
    ev: list[dict[str, Any]] = [{"type": "message_start", "message": {
        "id": "msg_x", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}}}]
    for i, b in enumerate(blocks):
        if b["type"] == "text":
            ev.append({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            for k, w in enumerate(b["text"].split(" ")):                  # the API puts the space first
                ev.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "text_delta", "text": w if k == 0 else " " + w}})
        else:
            ev.append({"type": "content_block_start", "index": i, "content_block": {
                "type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}})
            raw = json.dumps(b["input"])
            for k in range(0, len(raw), 9):
                ev.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "input_json_delta", "partial_json": raw[k:k + 9]}})
        ev.append({"type": "content_block_stop", "index": i})
    ev += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": 40}}, {"type": "message_stop"}]
    return _sse(ev)


class ForwardingUI(agent_mod.NullUI):
    """Everything the agent tells its UI goes to the real controller; time passes a little with each call."""

    def __init__(self, rig: sr.Rig) -> None:
        self.rig = rig
        self.ctl = rig.ctl
        self.calls: list[tuple[float, str, Any]] = []

    def _fwd(self, name: str, *args: Any, dt: float = 0.03) -> Any:
        self.calls.append((self.rig.clock.now - 1000, name, args))
        out = getattr(self.ctl, name)(*args)
        self.rig.pump(dt)
        label = f"{name}{self._short(args)}"
        self.rig.record(label)
        return out

    @staticmethod
    def _short(args: tuple[Any, ...]) -> str:
        if not args:
            return ""
        a = args[0]
        s = a if isinstance(a, str) else str(a)
        return f"({s[:36]})"

    def state(self, name: str, info: dict[str, Any]) -> None:
        self._fwd("state", name, info)

    def stream_text(self, delta: str) -> None:
        self._fwd("stream_text", delta, dt=0.04)

    def plan(self, labels: list[str]) -> None:
        self._fwd("plan", labels)

    def plan_add(self, label: str) -> None:
        self._fwd("plan_add", label)

    def step(self, index: int, status: str) -> None:
        self._fwd("step", index, status, dt=0.12)

    def input_active(self, on: bool) -> None:
        self.ctl.input_active(on)

    def clicked(self, x: int, y: int) -> None:
        self._fwd("clicked", x, y)

    def highlight(self, anchor: Any) -> None:
        self._fwd("highlight", anchor)

    def note(self, anchor: Any, text: str, ttl_s: float) -> None:
        self._fwd("note", anchor, text, ttl_s)

    def point(self, anchor: Any, text: str, number: int | None) -> str:
        return self._fwd("point", anchor, text, number)

    def clear_marks(self) -> None:
        self._fwd("clear_marks")

    def marks_shown(self) -> list[Any]:
        return self.ctl.marks_shown()

    def review(self, anchor: Any, title: str, seconds: float) -> bool:
        return True

    def confirm(self, title: str, detail: str, timeout_s: float) -> bool:
        return True


def run_agent_task(rig: sr.Rig, command: str, replies: list[list[dict[str, Any]]], *,
                   spoken: bool = True, config: dict[str, Any] | None = None) -> agent_mod.TaskOutcome:
    """``replies``: what Claude says on request 1, 2, ... (blocks as for ``message``)."""
    import pytest
    from test_agent_loop import FakePerception, FakeSession

    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, CONFIRM_DESTRUCTIVE=False, STREAM_ACTIONS=True,
                        MAX_TURNS=6, **(config or {}))
    fui = ForwardingUI(rig)
    ag = agent_mod.SkyfallAgent(cfg, FakePerception(), fui, FakeSession())
    inp = ag.executor.input
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(inp, "wait_for_physical_modifiers_released", lambda *a: True)
        mp.setattr(inp, "hotkey", lambda keys: None)
        mp.setattr(inp, "type_text", lambda text: None)
        mp.setattr(inp, "click", lambda *a, **k: None)
        mp.setattr(inp, "_sleep", lambda ms: rig.pump(ms / 1000.0))
        mp.setattr(ag.perception, "uia", type("U", (), {"focused": lambda self: None,
                                                        "element_at": lambda self, x, y: None})(), raising=False)
        count = {"n": 0}

        def handler(_request: httpx2.Request) -> httpx2.Response:
            blocks = replies[min(count["n"], len(replies) - 1)]
            count["n"] += 1
            stop = "end_turn" if all(b["type"] == "text" for b in blocks) else "tool_use"
            return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                                   content=message(cfg.FAST_MODEL, blocks, stop))

        ag.client = anthropic.Anthropic(api_key="test",
                                        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
        rig.ctl.state("transcribing", {})
        out = ag.run_task(command, None, {"source": "voice" if spoken else "text"})
    finally:
        mp.undo()
        ag.close()
    return out


def batch(*steps: dict[str, Any], expect_change: bool = True, final: bool = False, msg: str = "") -> dict[str, Any]:
    return {"type": "tool_use", "id": f"toolu_{abs(hash(json.dumps(steps))) % 99999}", "name": "execute_actions",
            "input": {"actions": list(steps), "stop_condition": "done", "expect_change": expect_change,
                      "final": final, "final_message": msg}}


def finish(status: str, message: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": "toolu_fin", "name": "finish", "input": {"status": status, "message": message}}


def text(t: str) -> dict[str, Any]:
    return {"type": "text", "text": t}


AGENT_SESSIONS: dict[str, Callable[[sr.Rig], Any]] = {}


def agent_session(name: str) -> Callable[[Callable[[sr.Rig], Any]], Callable[[sr.Rig], Any]]:
    def deco(fn: Callable[[sr.Rig], Any]) -> Callable[[sr.Rig], Any]:
        AGENT_SESSIONS[name] = fn
        return fn
    return deco


@agent_session("agent_two_turns")
def _two_turns(rig: sr.Rig) -> Any:
    """Turn 1: say what it does, click twice; turn 2: finish. The shape of nearly every real task."""
    out = run_agent_task(rig, "open settings and turn on night light", [
        [text("Opening Settings and turning on Night light."),
         batch({"type": "hotkey", "keys": ["win", "i"]},
               {"type": "click", "element_id": "e1", "label": "Click the search box"})],
        [text("Turning it on."),
         batch({"type": "click", "element_id": "e1"}, {"type": "hotkey", "keys": ["enter"]}, expect_change=False)],
        [finish("done", "Night light is on.")],
    ])
    rig.say(out.message)
    rig.wait(5.0, "reading the result")
    rig.settle("end", 25.0, rest=True)
    return out


@agent_session("agent_final_batch")
def _final_batch(rig: sr.Rig) -> Any:
    out = run_agent_task(rig, "open the run dialog", [
        [text("Opening Run."), batch({"type": "hotkey", "keys": ["win", "r"]}, final=True, msg="Opened Run.")],
    ])
    rig.say(out.message)
    rig.settle("end", 25.0, rest=True)
    return out


@agent_session("agent_question")
def _question(rig: sr.Rig) -> Any:
    out = run_agent_task(rig, "what's the capital of france", [[text("Paris."), finish("done", "Paris.")]])
    rig.say(out.message)
    rig.settle("end", 25.0, rest=True)
    return out


@agent_session("agent_needs_user")
def _needs_user(rig: sr.Rig) -> Any:
    out = run_agent_task(rig, "save the file", [[text("Saving."), finish("needs_user", "Which folder should I use?")]])
    rig.say(out.message)
    rig.settle("end", 25.0, rest=True)
    return out


@agent_session("agent_guide")
def _guide(rig: sr.Rig) -> Any:
    out = run_agent_task(rig, "show me where night light is", [
        [text("Pointing at Display."),
         batch({"type": "point", "element_id": "e1", "text": "Open Display", "number": 1}, expect_change=False)],
        [finish("done", "Open Display first. Then switch Night light on.")],
    ])
    rig.say(out.message)
    rig.wait(6.0, "guide on screen")
    rig.ctl.clear_marks()
    rig.settle("end", 25.0, rest=True)
    return out


def run_agent_session(name: str, layout: dict[str, Any], film: bool = False) -> sr.Rig:
    with sr.fake_time() as clock:
        rig = sr.Rig(clock, film=film, name=name, **layout)
        try:
            AGENT_SESSIONS[name](rig)
        finally:
            rig.close()
    return rig


if __name__ == "__main__":
    sr.qapp()
    film = "--film" in sys.argv
    for nm in AGENT_SESSIONS:
        for lay in sr.LAYOUTS[:2]:
            rig = run_agent_session(nm, lay, film=film)
            print(f"\n### {nm} / {sr.layout_id(lay)}: {len(rig.violations)} violations; bar showed {rig.bar_texts}")
            seen = set()
            for v in rig.violations:
                k = (v.rule, v.detail)
                if k in seen:
                    continue
                seen.add(k)
                print("  ", v)
            if film:
                rig.write_film(f"/tmp/claude-0/s/921284558523/scratchpad/bug/film_{nm}_{lay['position']}.png")
