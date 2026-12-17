"""The control server: who may talk to it, what the protocol does, and that it cannot be used to skip a
confirmation. Real HTTP on a loopback port, with a fake bridge (and, for the app side, the real executor)."""

from __future__ import annotations

import http.client
import json
import logging
import os
import socket
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_agent_loop import FakePerception, FakeSession, RecordingUI

import agent as agent_mod
import control_server as cs
import os_control as osc
from config import SkyfallConfig

DEFAULT = "use-the-real-token"


class FakeBridge:
    def __init__(self) -> None:
        self.calls: list[Any] = []
        self.busy = False

    def status(self) -> dict[str, Any]:
        return {"busy": self.busy}

    def doctor(self) -> dict[str, Any]:
        return {"windows": False}

    def observe(self) -> list[dict[str, Any]]:
        self.calls.append("observe")
        if self.busy:
            raise cs.BusyError
        return [{"type": "image", "data": "AAAA", "mimeType": "image/webp"}, {"type": "text", "text": "ctx"}]

    def act(self, batch: Any, screenshot: bool) -> dict[str, Any]:
        self.calls.append(("act", batch, screenshot))
        if self.busy:
            raise cs.BusyError
        return {"status": "ok", "results": [{"i": 0, "type": "hotkey", "ok": True, "detail": "ok"}], "not_run": 0}

    def run(self, goal: str) -> dict[str, Any]:
        self.calls.append(("run", goal))
        return {"status": "done", "message": "ok", "turns": 1, "seconds": 0.1}

    def stop(self) -> bool:
        self.calls.append("stop")
        return False


class Env:
    def __init__(self, tmp: Path) -> None:
        self.bridge = FakeBridge()
        self.dry = True
        self.tokens = cs.TokenStore(tmp / "control_token")
        self.token = self.tokens.get()
        self.server = cs.ControlServer(self.bridge, self.tokens, 0, lambda: self.dry,
                                       limiter=cs.RateLimiter(10_000, 10_000), guard=cs.AuthGuard(limit=10_000))
        self.server.start()
        self.port = self.server.port

    def post(self, payload: Any = None, *, token: str | None = DEFAULT, headers: dict[str, str] | None = None,
             raw: bytes | None = None, content_type: str = "application/json",
             path: str = "/mcp") -> tuple[int, Any, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        hdrs = {"Content-Type": content_type}
        if token == DEFAULT:
            token = self.token
        if token is not None:
            hdrs["Authorization"] = f"Bearer {token}"
        hdrs.update(headers or {})
        body = raw if raw is not None else json.dumps(payload).encode()
        conn.request("POST", path, body, hdrs)
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        parsed = json.loads(data) if data else None
        return resp.status, parsed, resp

    def rpc(self, method: str, params: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
        status, body, _ = self.post({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}, **kw)
        assert status == 200, (status, body)
        return body

    def tool(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.rpc("tools/call", {"name": name, "arguments": args or {}})

    def raw_http(self, text: str) -> int:
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as sock:
            sock.sendall(text.encode())
            sock.settimeout(5)
            return int(sock.recv(4096).split(b" ", 2)[1])


@pytest.fixture
def env(tmp_path: Path):  # noqa: ANN201
    e = Env(tmp_path)
    yield e
    e.server.stop()


def _text(result: dict[str, Any]) -> str:
    return result["result"]["content"][0]["text"]


# ------------------------------------------------------------------ the token
def test_token_is_long_private_persistent_and_replaceable(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "control_token"
    store = cs.TokenStore(path)
    token = store.get()
    assert len(token) >= cs.MIN_TOKEN_CHARS and token.isascii() and " " not in token
    assert cs.TokenStore(path).get() == token                           # kept between runs
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600                     # owner only
    new = store.regenerate()
    assert new != token and cs.TokenStore(path).get() == new
    path.write_text("short")                                            # a weak or damaged token is replaced
    assert len(cs.TokenStore(path).get()) >= cs.MIN_TOKEN_CHARS
    assert token not in cs.mask_token(token) and cs.mask_token(token).startswith(token[:4])


# ------------------------------------------------------------------ who may talk to it
def test_listens_on_loopback_only_and_refuses_other_peers(env: Env) -> None:
    assert env.server._httpd.server_address[0] == "127.0.0.1"
    ok = cs.check_request("127.0.0.1", f"127.0.0.1:{env.port}", None, env.port)
    assert ok is None and cs.check_request("::1", f"[::1]:{env.port}", None, env.port) is None
    assert cs.check_request("::ffff:127.0.0.1", f"localhost:{env.port}", None, env.port) is None
    for peer in ("192.168.1.20", "10.0.0.5", "8.8.8.8", "fe80::1", "not-an-ip"):
        assert cs.check_request(peer, f"127.0.0.1:{env.port}", None, env.port)[0] == 403


def test_token_is_required_and_checked(env: Env) -> None:
    body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    status, _, resp = env.post(body, token=None)
    assert status == 401 and resp.getheader("WWW-Authenticate") == "Bearer"
    assert env.post(body, token="x" * 43)[0] == 401
    assert env.post(body, token=env.token[:-1])[0] == 401
    assert env.post(body, token=None, headers={"Authorization": f"Basic {env.token}"})[0] == 401
    assert env.post(body, token=None, path=f"/mcp?token={env.token}")[0] == 401        # never from a URL
    assert env.post(body)[0] == 200
    env.tokens.regenerate()                                                            # the old one stops at once
    assert env.post(body)[0] == 401


def test_dns_rebinding_and_browser_requests_are_refused(env: Env) -> None:
    body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    for host in ("evil.com", f"evil.com:{env.port}", f"127.0.0.1.evil.com:{env.port}", "127.0.0.1",
                 f"127.0.0.1:{env.port + 1}", ""):
        assert env.post(body, headers={"Host": host})[0] == 403, host
    assert env.post(body, headers={"Host": f"localhost:{env.port}"})[0] == 200
    for origin in ("https://evil.com", "http://localhost:3000", "null", f"http://127.0.0.1:{env.port}"):
        assert env.post(body, headers={"Origin": origin})[0] == 403, origin       # even with the right token


def test_no_cors_and_only_post(env: Env) -> None:
    for method in ("GET", "OPTIONS", "PUT", "DELETE", "HEAD"):
        conn = http.client.HTTPConnection("127.0.0.1", env.port, timeout=5)
        conn.request(method, "/mcp", headers={"Origin": "https://evil.com",
                                              "Access-Control-Request-Method": "POST"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 405 and resp.getheader("Allow") == "POST"
        assert not any(h.lower().startswith("access-control") for h, _ in resp.getheaders())
        conn.close()
    assert env.post({"jsonrpc": "2.0", "id": 1, "method": "ping"}, path="/other")[0] == 404


def test_request_size_type_and_length_rules(env: Env) -> None:
    auth = f"Authorization: Bearer {env.token}\r\nHost: 127.0.0.1:{env.port}\r\nContent-Type: application/json\r\n"
    assert env.raw_http(f"POST /mcp HTTP/1.1\r\n{auth}Content-Length: 300000\r\n\r\n") == 413    # not even read
    assert env.raw_http(f"POST /mcp HTTP/1.1\r\n{auth}\r\n") == 411                               # no length
    assert env.raw_http(f"POST /mcp HTTP/1.1\r\n{auth}Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n") == 411
    assert env.raw_http(f"POST /mcp HTTP/1.1\r\n{auth}Content-Length: -5\r\n\r\n") == 411
    assert env.post({"jsonrpc": "2.0", "id": 1, "method": "ping"}, content_type="text/plain")[0] == 415
    big = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"x": "y" * 300_000}}).encode()
    assert env.post(raw=big)[0] == 413


def test_wrong_tokens_lock_the_door_for_a_while(tmp_path: Path) -> None:
    now = [0.0]
    guard = cs.AuthGuard(clock=lambda: now[0])
    e = Env(tmp_path)
    e.server.guard = guard
    try:
        body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
        for _ in range(cs.AUTH_FAIL_LIMIT):
            assert e.post(body, token="wrong")[0] == 401  # noqa: S106
        status, _, resp = e.post(body)                                   # even the right token waits now
        assert status == 429 and int(resp.getheader("Retry-After")) >= 1
        now[0] += cs.AUTH_LOCK_S + 1
        assert e.post(body)[0] == 200
    finally:
        e.server.stop()


def test_rate_limit_is_a_token_bucket() -> None:
    now = [0.0]
    limiter = cs.RateLimiter(rate=2.0, burst=3, clock=lambda: now[0])
    assert [limiter.allow() for _ in range(4)] == [True, True, True, False]
    now[0] += 1.0                                                        # two tokens back
    assert [limiter.allow() for _ in range(3)] == [True, True, False]


def test_server_answers_429_when_rate_limited(tmp_path: Path) -> None:
    e = Env(tmp_path)
    e.server.limiter = cs.RateLimiter(rate=0.0001, burst=2)
    try:
        codes = [e.post({"jsonrpc": "2.0", "id": 1, "method": "ping"})[0] for _ in range(4)]
        assert codes[:2] == [200, 200] and codes[2:] == [429, 429]
    finally:
        e.server.stop()


# ------------------------------------------------------------------ the protocol
def test_initialize_lists_tools_and_answers_ping(env: Env) -> None:
    init = env.rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                  "clientInfo": {"name": "t", "version": "1"}})["result"]
    assert init["protocolVersion"] == "2025-03-26" and "tools" in init["capabilities"]
    assert init["serverInfo"]["name"] == "skyfall"
    assert env.rpc("initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-06-18"
    assert env.rpc("ping")["result"] == {}
    tools = {t["name"]: t for t in env.rpc("tools/list")["result"]["tools"]}
    assert set(tools) == {"skyfall_status", "skyfall_doctor", "skyfall_observe", "skyfall_act", "skyfall_run",
                          "skyfall_stop"}
    for tool in tools.values():
        assert tool["inputSchema"]["type"] == "object" and tool["inputSchema"]["additionalProperties"] is False
    assert tools["skyfall_observe"]["annotations"]["readOnlyHint"] is True
    assert tools["skyfall_act"]["annotations"]["destructiveHint"] is True


def test_notifications_get_202_and_errors_are_json_rpc(env: Env) -> None:
    status, body, _ = env.post({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert status == 202 and body is None
    assert env.rpc("nope")["error"]["code"] == -32601
    status, body, _ = env.post(raw=b"{not json")
    assert status == 400 and body["error"]["code"] == -32700
    status, body, _ = env.post([{"jsonrpc": "2.0", "id": 1, "method": "ping"}])
    assert status == 400 and body["error"]["code"] == -32600                       # no batches
    status, body, _ = env.post({"id": 1, "method": "ping"})                         # no jsonrpc field
    assert status == 400 and body["error"]["code"] == -32600
    assert env.post({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": [1]})[1]["error"][
        "code"] == -32602
    assert env.rpc("tools/call", {"name": "nope", "arguments": {}})["error"]["code"] == -32602
    assert env.rpc("tools/call", {"name": "skyfall_status", "arguments": []})["error"]["code"] == -32602


def test_a_crashing_tool_is_an_internal_error_without_details(env: Env) -> None:
    env.bridge.status = lambda: (_ for _ in ()).throw(RuntimeError("secret internals C:\\Users\\me"))  # type: ignore[method-assign]
    out = env.tool("skyfall_status")
    assert out["error"]["code"] == -32603 and "secret" not in json.dumps(out)


def test_status_doctor_observe_and_stop(env: Env) -> None:
    status = json.loads(_text(env.tool("skyfall_status")))
    assert status["dry_run"] is True and status["busy"] is False
    assert json.loads(_text(env.tool("skyfall_doctor")))["windows"] is False
    content = env.tool("skyfall_observe")["result"]["content"]
    assert content[0] == {"type": "image", "data": "AAAA", "mimeType": "image/webp"}
    assert json.loads(_text(env.tool("skyfall_stop"))) == {"stopped": False} and "stop" in env.bridge.calls


# ------------------------------------------------------------------ dry run, real runs, busy
ACTIONS = [{"type": "hotkey", "keys": ["ctrl", "l"]}, {"type": "type", "text": "github.com\n"}]


def test_dry_run_only_describes(env: Env) -> None:
    out = env.tool("skyfall_act", {"actions": ACTIONS})
    data = json.loads(_text(out))
    assert data["status"] == "dry_run" and data["would_run"][0].startswith("1. Press Ctrl+L")
    assert out["result"]["isError"] is False
    run = json.loads(_text(env.tool("skyfall_run", {"goal": "open github"})))
    assert run["status"] == "dry_run" and run["would_run"] == "open github"
    assert [c for c in env.bridge.calls if isinstance(c, tuple)] == []          # nothing reached the app


def test_real_mode_runs_the_validated_batch(env: Env) -> None:
    env.dry = False
    out = env.tool("skyfall_act", {"actions": ACTIONS, "stop_condition": "github", "screenshot": True})
    assert json.loads(_text(out))["status"] == "ok"
    (_, batch, screenshot), = [c for c in env.bridge.calls if isinstance(c, tuple) and c[0] == "act"]
    assert isinstance(batch, agent_mod.ActionBatch) and len(batch.actions) == 2 and screenshot is True
    assert batch.final is False and batch.escalate_to_sonnet is False         # a tool cannot set these
    run = json.loads(_text(env.tool("skyfall_run", {"goal": "  open github  "})))
    assert run["status"] == "done" and ("run", "open github") in env.bridge.calls


def test_invalid_actions_are_a_tool_error_that_names_the_problem(env: Env) -> None:
    env.dry = False
    out = env.tool("skyfall_act", {"actions": [{"type": "click"}]})["result"]
    assert out["isError"] is True and "needs element_id or x+y" in out["content"][0]["text"]
    assert env.tool("skyfall_act", {"actions": [{"type": "nope"}]})["result"]["isError"] is True
    assert env.tool("skyfall_act", {"actions": []})["result"]["isError"] is True
    assert env.tool("skyfall_act", {"actions": [ACTIONS[0]] * 17})["result"]["isError"] is True
    assert env.tool("skyfall_act", {"actions": ACTIONS, "screenshot": "yes"})["error"]["code"] == -32602
    assert [c for c in env.bridge.calls if isinstance(c, tuple)] == []


def test_busy_is_refused_politely(env: Env) -> None:
    env.dry = False
    env.bridge.busy = True
    for name, args in (("skyfall_act", {"actions": ACTIONS}), ("skyfall_observe", {})):
        out = env.tool(name, args)["result"]
        assert out["isError"] is True and "busy" in out["content"][0]["text"]


def test_a_tool_can_never_answer_a_confirmation(env: Env) -> None:
    env.dry = False
    tools = {t["name"]: t for t in env.rpc("tools/list")["result"]["tools"]}
    for tool in tools.values():
        assert not {"confirm", "approve", "allow", "yes", "deny", "answer"} & set(tool["inputSchema"]["properties"])
    for arg in ("confirm", "approve", "allow", "yes", "answer", "dry_run", "confirm_destructive"):
        out = env.tool("skyfall_act", {"actions": ACTIONS, arg: True})
        assert out["error"]["code"] == -32602, arg
    # nor smuggled inside an action step: the same model the agent uses rejects unknown fields
    out = env.tool("skyfall_act", {"actions": [{"type": "hotkey", "keys": ["enter"], "confirmed": True}]})
    assert out["result"]["isError"] is True
    assert [c for c in env.bridge.calls if isinstance(c, tuple)] == []


def test_credentials_are_never_accepted_as_arguments(env: Env) -> None:
    for arg in ("api_key", "anthropic_api_key", "token", "Password", "authorization", "secret", "accessKey",
                "session_cookie"):
        out = env.tool("skyfall_run", {"goal": "x", arg: "sk-ant-123"})
        assert out["error"]["code"] == -32602 and "never accepts" in out["error"]["message"], arg
    assert env.tool("skyfall_run", {"goal": "x", "wat": 1})["error"]["message"].startswith("Unexpected argument")
    assert env.tool("skyfall_run", {"goal": ""})["error"]["code"] == -32602
    assert env.tool("skyfall_run", {"goal": "x" * 2001})["error"]["code"] == -32602


def test_many_requests_at_once_are_all_answered(env: Env) -> None:
    results: list[int] = []

    def go() -> None:
        results.append(env.post({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})[0])

    threads = [threading.Thread(target=go) for _ in range(30)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert results == [200] * 30


def test_the_token_and_the_request_are_never_logged(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    env.dry = False
    caplog.set_level(logging.DEBUG)
    env.post({"jsonrpc": "2.0", "id": 1, "method": "ping"}, token="a-wrong-token-" + "z" * 30)
    env.tool("skyfall_run", {"goal": "my secret goal text"})
    env.tool("skyfall_act", {"actions": ACTIONS})
    assert env.token not in caplog.text and "my secret goal" not in caplog.text
    assert "a-wrong-token" not in caplog.text


def test_events_name_the_tool_and_nothing_else(tmp_path: Path) -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    bridge = FakeBridge()
    server = cs.ControlServer(bridge, cs.TokenStore(tmp_path / "t"), 0, lambda: False,
                              on_event=lambda k, d: events.append((k, d)), limiter=cs.RateLimiter(1000, 1000))
    server.start()
    try:
        token = server.tokens.get()
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": "skyfall_run", "arguments": {"goal": "private goal"}}})
        conn.request("POST", "/mcp", body, {"Content-Type": "application/json",
                                            "Authorization": f"Bearer {token}"})
        conn.getresponse().read()
    finally:
        server.stop()
    assert ("control_tool", {"tool": "skyfall_run"}) in events and "private goal" not in json.dumps(events)


# ------------------------------------------------------------------ the app side (real executor)
class Hold:
    """A UI whose confirmation the test decides, to prove the prompt is the user's."""

    def __init__(self, allow: bool) -> None:
        self.allow = allow
        self.asked: list[str] = []


def _app_bridge(monkeypatch: pytest.MonkeyPatch, allow: bool = False, dry_run: bool = False):  # noqa: ANN202
    cfg = SkyfallConfig(USE_GPU=False, PREWARM_CACHE=False, CONFIRM_DESTRUCTIVE=True)
    hold = Hold(allow)

    class UI(RecordingUI):
        def confirm(self, title: str, detail: str, timeout_s: float) -> bool:
            hold.asked.append(title)
            return hold.allow

    ui = UI()
    agent = agent_mod.SkyfallAgent(cfg, FakePerception(), ui, FakeSession())
    inp = agent.executor.input
    pressed: list[Any] = []
    monkeypatch.setattr(inp, "wait_for_physical_modifiers_released", lambda *a: True)
    monkeypatch.setattr(inp, "hotkey", lambda keys: pressed.append(tuple(keys)))
    monkeypatch.setattr(inp, "_sleep", lambda ms: None)
    monkeypatch.setattr(inp, "held_modifiers", set)
    monkeypatch.setattr(agent.perception, "uia",
                        types.SimpleNamespace(focused=lambda: None, element_at=lambda x, y: None), raising=False)
    busy, lifecycle = threading.Lock(), threading.Lock()
    bridge = cs.AppBridge(agent=agent, perception=agent.perception, ui=ui, session=FakeSession(), busy=busy,
                          lifecycle=lifecycle, dry_run=lambda: dry_run, port=lambda: 1234)
    return bridge, agent, hold, pressed, busy


def _batch(*actions: dict[str, Any]) -> agent_mod.ActionBatch:
    return agent_mod.ActionBatch.model_validate({"actions": list(actions), "stop_condition": "x"})


def test_a_remote_batch_runs_through_the_real_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge, _agent, hold, pressed, busy = _app_bridge(monkeypatch)
    out = bridge.act(_batch({"type": "hotkey", "keys": ["ctrl", "l"]}), False)
    assert out["status"] == "ok" and pressed == [("ctrl", "l")] and out["not_run"] == 0 and hold.asked == []
    assert not busy.locked() and not osc.ABORT_EVENT.is_set()


def test_the_users_prompt_decides_a_risky_remote_step(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge, _agent, hold, pressed, busy = _app_bridge(monkeypatch, allow=False)
    out = bridge.act(_batch({"type": "hotkey", "keys": ["shift", "delete"]},
                            {"type": "hotkey", "keys": ["ctrl", "l"]}), False)
    assert out["status"] == "denied" and hold.asked == ["Permanently delete?"]     # asked ON the user's screen
    assert pressed == [] and out["not_run"] == 1 and "Do not retry" in out["note"]      # 1 denied, 1 never ran
    assert [r["ok"] for r in out["results"]] == [False]
    assert not busy.locked()
    bridge2, _a2, hold2, pressed2, _b2 = _app_bridge(monkeypatch, allow=True)       # the user said yes
    assert bridge2.act(_batch({"type": "hotkey", "keys": ["shift", "delete"]}), False)["status"] == "ok"
    assert hold2.asked == ["Permanently delete?"] and pressed2 == [("shift", "delete")]


def test_mouse_takeover_and_stop_end_a_remote_batch_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge, agent, _hold, _pressed, busy = _app_bridge(monkeypatch)

    def moved(keys: list[str]) -> None:
        raise osc.TookOverError("You moved the mouse")

    monkeypatch.setattr(agent.executor.input, "hotkey", moved)
    out = bridge.act(_batch({"type": "hotkey", "keys": ["ctrl", "l"]}), False)
    assert out["status"] == "paused" and "mouse" in out["note"] and not busy.locked()
    monkeypatch.setattr(agent.executor.input, "hotkey", lambda keys: (_ for _ in ()).throw(osc.AbortedError("x")))
    assert bridge.act(_batch({"type": "hotkey", "keys": ["ctrl", "l"]}), False)["status"] == "stopped"


def test_only_one_task_at_a_time_and_stop_works(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge, agent, _hold, _pressed, busy = _app_bridge(monkeypatch)
    started, release = threading.Event(), threading.Event()

    def slow_run(goal: str, obs: Any = None, meta: Any = None) -> agent_mod.TaskOutcome:
        started.set()
        release.wait(5)
        return agent_mod.TaskOutcome("done", "fine", 1, 12.0)

    monkeypatch.setattr(agent, "run_task", slow_run)
    first: list[Any] = []
    t = threading.Thread(target=lambda: first.append(bridge.run("do it")))
    t.start()
    assert started.wait(5) and busy.locked()
    with pytest.raises(cs.BusyError):
        bridge.run("another")
    with pytest.raises(cs.BusyError):
        bridge.observe()
    with pytest.raises(cs.BusyError):
        bridge.act(_batch({"type": "hotkey", "keys": ["ctrl", "l"]}), False)
    aborted: list[bool] = []
    monkeypatch.setattr(agent, "abort", lambda *a, **k: aborted.append(True))
    assert bridge.stop() is True and aborted == [True]
    release.set()
    t.join(5)
    assert first == [{"status": "done", "message": "fine", "turns": 1, "seconds": 0.0}] and not busy.locked()
    assert bridge.stop() is False and not osc.ABORT_EVENT.is_set()


def test_observe_returns_an_image_and_the_control_table(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge, *_ = _app_bridge(monkeypatch)
    content = bridge.observe()
    assert content[0]["type"] == "image" and content[0]["mimeType"] == "image/webp" and content[0]["data"]
    assert content[1]["type"] == "text" and "uia_elements" in content[1]["text"]
    assert bridge.status()["busy"] is False and bridge.doctor()["windows"] in (True, False)


def test_a_screenshot_can_ride_along_with_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge, *_ = _app_bridge(monkeypatch)
    out = bridge.act(_batch({"type": "hotkey", "keys": ["ctrl", "l"]}), True)
    assert out.pop("content")[0]["type"] == "image" and out["status"] == "ok"


def test_the_server_starts_and_stops_and_port_conflicts_raise(tmp_path: Path) -> None:
    a = cs.ControlServer(FakeBridge(), cs.TokenStore(tmp_path / "t"), 0, lambda: True)
    port = a.start()
    try:
        assert a.running and port > 1023
        b = cs.ControlServer(FakeBridge(), cs.TokenStore(tmp_path / "t"), port, lambda: True)
        with pytest.raises(OSError):
            b.start()
    finally:
        a.stop()
    assert not a.running
    time.sleep(0.05)
