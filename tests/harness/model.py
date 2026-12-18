"""A scripted stand-in for Claude, served through httpx2's MockTransport.

A script is a list of turns. A turn is a list of content blocks (as for ``message``), or a function of what
Claude would have just seen: ``lambda ctx: [...]``. ``ctx.element("Send")`` finds a control's id in the latest
UI table, ``ctx.last_results`` holds the previous batch's step results, so a script can react (retry after a
failure, point at what it finds) the way the real model does. Every request is checked against the API's
rules and measured (tokens sent, tokens a prompt cache would have reused).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx2

IMAGE_TOKENS = 1500
SYSTEM_TOKENS = 4200          # the system prompt and tools: cached from the second request on

Block = dict[str, Any]
Turn = list[Block] | Callable[["Ctx"], list[Block]]


# --------------------------------------------------------------------------- blocks
def text(t: str) -> Block:
    return {"type": "text", "text": t}


def batch(*steps: dict[str, Any], expect_change: bool = True, final: bool = False, msg: str = "",
          tool_id: str | None = None) -> Block:
    return {"type": "tool_use", "id": tool_id or f"toolu_{abs(hash(json.dumps(steps, sort_keys=True))) % 10**8}",
            "name": "execute_actions",
            "input": {"actions": list(steps), "stop_condition": "done", "expect_change": expect_change,
                      "final": final, "final_message": msg}}


def finish(status: str, message: str) -> Block:
    return {"type": "tool_use", "id": f"toolu_fin{abs(hash(message)) % 10**6}", "name": "finish",
            "input": {"status": status, "message": message}}


def click(element_id: str, **kw: Any) -> dict[str, Any]:
    return {"type": "click", "element_id": element_id, **kw}


def type_(txt: str, **kw: Any) -> dict[str, Any]:
    return {"type": "type", "text": txt, **kw}


def hotkey(*keys: str) -> dict[str, Any]:
    return {"type": "hotkey", "keys": list(keys)}


# --------------------------------------------------------------------------- SSE
def _sse(events: list[dict[str, Any]]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def message(model: str, blocks: list[Block], stop: str, usage: dict[str, int]) -> bytes:
    """A streamed reply: text word by word, tool input in small JSON pieces (as the API streams it)."""
    ev: list[dict[str, Any]] = [{"type": "message_start", "message": {
        "id": "msg_x", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {**usage, "output_tokens": 1}}}]
    for i, b in enumerate(blocks):
        if b["type"] == "text":
            ev.append({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            for k, w in enumerate(b["text"].split(" ")):
                ev.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "text_delta", "text": w if k == 0 else " " + w}})
        else:
            ev.append({"type": "content_block_start", "index": i, "content_block": {
                "type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}})
            raw = json.dumps(b["input"])
            for k in range(0, len(raw), 11):
                ev.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "input_json_delta", "partial_json": raw[k:k + 11]}})
        ev.append({"type": "content_block_stop", "index": i})
    ev += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": 40}}, {"type": "message_stop"}]
    return _sse(ev)


# --------------------------------------------------------------------------- token accounting
def _block_tokens(b: Any) -> int:
    if not isinstance(b, dict):
        return max(1, len(str(b)) // 4)
    kind = b.get("type")
    if kind == "image":
        return IMAGE_TOKENS
    if kind == "text":
        return max(1, len(b.get("text", "")) // 4)
    if kind == "tool_result":
        content = b.get("content")
        if isinstance(content, list):
            return 8 + sum(_block_tokens(c) for c in content)
        return 8 + len(str(content)) // 4
    return max(1, len(json.dumps({k: v for k, v in b.items() if k != "signature"}, default=str)) // 4)


def _message_tokens(m: dict[str, Any]) -> int:
    content = m.get("content")
    if isinstance(content, str):
        return max(1, len(content) // 4)
    return sum(_block_tokens(b) for b in content or [])


def _same(a: Any, b: Any) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def reusable_tokens(prev: list[dict[str, Any]] | None, cur: list[dict[str, Any]]) -> int:
    """Tokens at the start of ``cur`` that are byte-identical to ``prev`` (what a prompt cache could reuse)."""
    if not prev:
        return 0
    total = 0
    for pm, cm in zip(prev, cur, strict=False):
        if _same(pm, cm):
            total += _message_tokens(cm)
            continue
        pc, cc = pm.get("content"), cm.get("content")
        if pm.get("role") == cm.get("role") and isinstance(pc, list) and isinstance(cc, list):
            for pb, cb in zip(pc, cc, strict=False):
                if not _same(pb, cb):
                    break
                total += _block_tokens(cb)
        break
    return total


@dataclass
class TurnStats:
    index: int
    total_tokens: int
    cache_read: int
    images: int

    @property
    def uncached(self) -> int:
        return self.total_tokens - self.cache_read

    @property
    def reuse(self) -> float:
        return self.cache_read / self.total_tokens if self.total_tokens else 0.0


# --------------------------------------------------------------------------- context for scripts
@dataclass
class Ctx:
    n: int                                   # 0 for the first request
    body: dict[str, Any]
    elements: list[dict[str, Any]] = field(default_factory=list)     # the latest UI table
    context: dict[str, Any] = field(default_factory=dict)
    last_results: list[dict[str, Any]] = field(default_factory=list)  # the previous batch's step results
    last_error: str = ""                                              # text of an is_error tool result
    last_texts: list[str] = field(default_factory=list)               # every text block of the last user turn

    def element(self, name: str) -> str:
        """The id of the control whose name contains ``name`` (case-insensitive), from the latest table."""
        want = name.casefold()
        for el in self.elements:
            if want in str(el.get("n", "")).casefold():
                return str(el["id"])
        raise LookupError(f"no control named like {name!r} in {[e.get('n') for e in self.elements]}")

    def has(self, name: str) -> bool:
        return any(name.casefold() in str(e.get("n", "")).casefold() for e in self.elements)

    def saw(self, needle: str) -> bool:
        return any(needle.casefold() in t.casefold() for t in self.last_texts)

    @property
    def failed(self) -> bool:
        return any(not r.get("ok", True) for r in self.last_results)


_CTX_RE = re.compile(r"<screen_context[^>]*>\s*(\{.*\})\s*</screen_context>", re.S)


class ScriptedModel:
    """Serves the script through a MockTransport; keeps everything a scenario wants to check afterwards."""

    def __init__(self, script: list[Turn], model_name: str = "claude-haiku-5-5") -> None:
        self.script = script
        self.model_name = model_name
        self.requests: list[dict[str, Any]] = []
        self.stats: list[TurnStats] = []
        self.errors: list[BaseException] = []
        self._ctx: dict[str, Any] = {}
        self._elements: list[dict[str, Any]] = []
        self.on_request: Callable[[Ctx], None] | None = None

    # ------------------------------------------------------------- transport
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self._handle)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        try:
            return self._respond(request)
        except Exception as exc:  # a script or API-rule failure: loud (a 400 is not retried), and recorded
            self.errors.append(exc)
            return httpx2.Response(400, json={"type": "error", "error": {
                "type": "invalid_request_error", "message": f"harness: {type(exc).__name__}: {exc}"}})

    def _respond(self, request: httpx2.Request) -> httpx2.Response:
        from test_agent_loop import _check_api_rules

        body = json.loads(request.content)
        _check_api_rules(body)
        n = len(self.requests)
        prev = self.requests[-1]["messages"] if self.requests else None
        self.requests.append(body)
        msgs = body["messages"]
        total = SYSTEM_TOKENS + sum(_message_tokens(m) for m in msgs)
        images = sum(1 for m in msgs if isinstance(m.get("content"), list)
                     for b in m["content"] if isinstance(b, dict) and b.get("type") == "image")
        cached = (SYSTEM_TOKENS + reusable_tokens(prev, msgs)) if n else 0
        self.stats.append(TurnStats(n, total, cached, images))
        ctx = self._context(n, body)
        if self.on_request is not None:
            self.on_request(ctx)
        turn = self.script[min(n, len(self.script) - 1)]
        blocks = turn(ctx) if callable(turn) else turn
        stop = "end_turn" if all(b["type"] == "text" for b in blocks) else "tool_use"
        usage = {"input_tokens": total - cached, "cache_read_input_tokens": cached,
                 "cache_creation_input_tokens": 0}
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=message(body.get("model", self.model_name), blocks, stop, usage))

    # ------------------------------------------------------------- what Claude has just seen
    def _context(self, n: int, body: dict[str, Any]) -> Ctx:
        last = body["messages"][-1]
        blocks = last["content"] if isinstance(last.get("content"), list) else [text(str(last.get("content")))]
        texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
        results: list[dict[str, Any]] = []
        error = ""
        for b in blocks:
            if b.get("type") != "tool_result":
                continue
            content = b.get("content")
            if isinstance(content, list):      # the new screenshot and UI table ride inside a tool result
                texts.extend(c.get("text", "") for c in content if c.get("type") == "text")
            parts = ([c.get("text", "") for c in content if c.get("type") == "text"] if isinstance(content, list)
                     else [str(content)])
            if b.get("is_error"):
                error += " ".join(parts) + " "
            for part in parts:
                try:
                    data = json.loads(part)
                except ValueError:
                    continue
                if isinstance(data, dict):
                    results.extend(data.get("results", []))
        every = texts
        if not self._elements:                # a follow-up command: the table came with an earlier message
            every = [c.get("text", "") for m in body["messages"] if isinstance(m.get("content"), list)
                     for b in m["content"] if isinstance(b, dict)
                     for c in ([b] if b.get("type") == "text" else
                               (b.get("content") if isinstance(b.get("content"), list) else []))
                     if isinstance(c, dict)] + texts
        for t in every:
            m = _CTX_RE.search(t)
            if m:
                try:
                    self._ctx = json.loads(m.group(1))
                    self._elements = list(self._ctx.get("uia_elements", []))
                except ValueError:
                    pass
        return Ctx(n, body, list(self._elements), dict(self._ctx), results, error.strip(), texts)

    # ------------------------------------------------------------- checks after the run
    def serialized_requests(self, *, without_assistant_inputs: bool = True) -> str:
        """Every request as text (images dropped), without Claude's own tool inputs unless asked."""
        out: list[str] = []
        for body in self.requests:
            for m in body["messages"]:
                content = m.get("content")
                if isinstance(content, str):
                    out.append(content)
                    continue
                for b in content or []:
                    if b.get("type") == "image":
                        continue
                    if without_assistant_inputs and m.get("role") == "assistant":
                        continue
                    out.append(json.dumps(b, ensure_ascii=False))
        return "\n".join(out)

    def tool_results_text(self) -> str:
        out: list[str] = []
        for body in self.requests:
            for m in body["messages"]:
                if m.get("role") != "user" or not isinstance(m.get("content"), list):
                    continue
                for b in m["content"]:
                    if b.get("type") == "tool_result":
                        out.append(json.dumps(b.get("content"), ensure_ascii=False))
        return "\n".join(out)
