"""Let other tools (Claude Code, Cursor, scripts) drive Skyfall, safely.

An MCP server (JSON-RPC over streamable HTTP, stateless, plain JSON responses) that listens on this PC only.
It is off by default and starts only when Settings > Advanced > "Let other tools control Skyfall" is on.

What makes it safe to switch on (the open-source look-alikes this came from skip most of these):

* **Loopback only.** It binds 127.0.0.1 and also rejects any peer that is not loopback.
* **A secret token, never in a URL.** 43 random characters, kept in the settings folder, sent as
  ``Authorization: Bearer ...`` and compared in constant time. Five wrong tries lock it for 30 s.
* **No browser can reach it.** The Host header must be this exact loopback host and port (DNS rebinding),
  any request that carries an Origin header is refused (a web page always sends one), and there is no CORS.
* **Small and slow-friendly.** Requests over 256 KiB, missing or chunked lengths and wrong content types are
  refused, and requests are rate limited.
* **A dry run by default.** ``skyfall_act`` and ``skyfall_run`` only describe what they would do, until the
  separate "dry run" switch in Settings is turned off.
* **The same gates as your own voice.** Actions run through the real executor, so every Allow / Deny prompt,
  the send countdown, mouse takeover and Esc-Esc work exactly as for a spoken command. A tool cannot approve
  its own confirmation: the prompt is on your screen, and no tool has an argument that answers it.
* **One task at a time.** A second request while Skyfall is busy is refused.
* **No credentials as arguments, no secrets in logs.** Only the tool name and the outcome are logged.

The protocol layer (:class:`ControlService`) knows nothing about Skyfall; an :class:`AppBridge` connects it to
the running app, and tests use a fake bridge.
"""

from __future__ import annotations

import hmac
import http.server
import ipaddress
import json
import logging
import os
import secrets
import socketserver
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger("skyfall.control")

SERVER_NAME = "skyfall"
PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
MAX_BODY_BYTES = 256 * 1024
MIN_TOKEN_CHARS = 32
RATE_PER_S = 20.0
RATE_BURST = 40
AUTH_FAIL_LIMIT = 5
AUTH_WINDOW_S = 60.0
AUTH_LOCK_S = 30.0
MAX_GOAL_CHARS = 2000
CREDENTIAL_WORDS = ("key", "token", "secret", "password", "passwd", "authorization", "bearer", "credential",
                    "cookie")


def looks_like_credential(name: str) -> bool:
    """An argument whose name suggests a key or password: refused outright, so one can never be passed in."""
    lowered = str(name).lower()
    return any(w in lowered for w in CREDENTIAL_WORDS)


class BusyError(Exception):
    """Skyfall is already doing something: one task at a time."""


# ============================================================================= token
class TokenStore:
    """The secret token: generated once, kept in the settings folder, replaceable from Settings."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._token: str | None = None

    @property
    def path(self) -> Path:
        if self._path is not None:
            return self._path
        from user_settings import settings_dir  # noqa: PLC0415

        return settings_dir() / "control_token"

    @staticmethod
    def _valid(token: str) -> bool:
        return len(token) >= MIN_TOKEN_CHARS and token.isascii() and token.isprintable() and " " not in token

    def get(self) -> str:
        with self._lock:
            if self._token is None:
                try:
                    stored = self.path.read_text(encoding="utf-8").strip()
                except OSError:
                    stored = ""
                self._token = stored if self._valid(stored) else self._write(secrets.token_urlsafe(32))
            return self._token

    def regenerate(self) -> str:
        with self._lock:
            self._token = self._write(secrets.token_urlsafe(32))
            return self._token

    def _write(self, token: str) -> str:
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)      # owner-only where the OS has modes
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(token)
        tmp.replace(path)
        return token


TOKENS = TokenStore()


def mask_token(token: str) -> str:
    return f"{token[:4]}\u2026{token[-4:]}" if len(token) > 12 else "\u2026"


def claude_code_command(port: int, token: str) -> str:
    return (f'claude mcp add --transport http skyfall http://127.0.0.1:{port}/mcp '
            f'--header "Authorization: Bearer {token}"')


# ============================================================================= guards
class RateLimiter:
    """A token bucket: ``rate`` requests a second with a burst of ``burst``."""

    def __init__(self, rate: float = RATE_PER_S, burst: int = RATE_BURST,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.rate, self.burst, self._clock = rate, float(burst), clock
        self._tokens = float(burst)
        self._at = clock()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            now = self._clock()
            self._tokens = min(self.burst, self._tokens + (now - self._at) * self.rate)
            self._at = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False


class AuthGuard:
    """Too many wrong tokens in a short time locks the door for a while (even for the right token)."""

    def __init__(self, limit: int = AUTH_FAIL_LIMIT, window_s: float = AUTH_WINDOW_S, lock_s: float = AUTH_LOCK_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.limit, self.window_s, self.lock_s, self._clock = limit, window_s, lock_s, clock
        self._fails: list[float] = []
        self._locked_until = 0.0
        self._lock = threading.Lock()

    def locked_for(self) -> float:
        with self._lock:
            return max(0.0, self._locked_until - self._clock())

    def failed(self) -> None:
        with self._lock:
            now = self._clock()
            self._fails = [t for t in self._fails if now - t < self.window_s] + [now]
            if len(self._fails) >= self.limit:
                self._locked_until = now + self.lock_s
                self._fails = []


def is_loopback(peer: str) -> bool:
    try:
        addr = ipaddress.ip_address(peer.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.is_loopback


def check_request(peer: str, host: str | None, origin: str | None, port: int) -> tuple[int, str] | None:
    """None if the request may go on, else (HTTP status, reason). Runs before the token is looked at."""
    if not is_loopback(peer):
        return 403, "this server only talks to this PC"
    allowed = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
    if host is None or host.strip().lower() not in allowed:
        return 403, "unexpected Host header"                 # DNS rebinding: a web page reaching us by name
    if origin is not None:
        return 403, "browser requests are not allowed"       # web pages always send Origin; tools do not
    return None


# ============================================================================= the tools
class Bridge(Protocol):
    """What the tools need from the running app. All calls block; ``BusyError`` means one is already running."""

    def status(self) -> dict[str, Any]: ...
    def doctor(self) -> dict[str, Any]: ...
    def observe(self) -> list[dict[str, Any]]: ...                      # MCP content blocks
    def act(self, batch: Any, screenshot: bool) -> dict[str, Any]: ...  # {"status", "results", "content"?}
    def run(self, goal: str) -> dict[str, Any]: ...                     # {"status", "message", ...}
    def stop(self) -> bool: ...


def _tool(name: str, title: str, desc: str, props: dict[str, Any], required: list[str] | None = None,
          *, read_only: bool = False) -> dict[str, Any]:
    return {"name": name, "title": title, "description": desc,
            "inputSchema": {"type": "object", "properties": props, "required": required or [],
                            "additionalProperties": False},
            "annotations": {"readOnlyHint": read_only, "destructiveHint": not read_only, "openWorldHint": False}}


def tool_definitions() -> list[dict[str, Any]]:
    try:
        from agent import _STEP_SCHEMA  # noqa: PLC0415
        step: dict[str, Any] = dict(_STEP_SCHEMA)
    except Exception:  # noqa: BLE001 - the schema is a convenience for the client; validation is server-side
        step = {"type": "object"}
    return [
        _tool("skyfall_status", "Skyfall status", "Is Skyfall busy, and is it in dry-run mode.", {},
              read_only=True),
        _tool("skyfall_doctor", "Skyfall check", "Checks that Skyfall can see and operate this PC.", {},
              read_only=True),
        _tool("skyfall_observe", "Look at the screen",
              "A screenshot plus the table of on-screen controls (ids, names, centres). Password fields are "
              "blacked out. The person using the PC can see that you looked.", {}, read_only=True),
        _tool("skyfall_act", "Do some actions",
              "Run one batch of mouse and keyboard actions (the same actions Skyfall's own agent uses; element ids "
              "come from skyfall_observe). In dry-run mode nothing is done: you get the plan back. Risky steps "
              "still ask the person on their screen; you cannot answer for them.",
              {"actions": {"type": "array", "items": step, "minItems": 1, "maxItems": 16},
               "stop_condition": {"type": "string", "maxLength": 300,
                                  "description": "What the screen should show when this worked."},
               "expect_change": {"type": "boolean", "default": True},
               "screenshot": {"type": "boolean", "default": False,
                              "description": "Also return a screenshot after the actions."}},
              ["actions"]),
        _tool("skyfall_run", "Give Skyfall a goal",
              "Hand a goal in plain words to Skyfall's own agent, which looks at the screen and acts until it is "
              "done. In dry-run mode nothing starts. Returns when the task ends.",
              {"goal": {"type": "string", "minLength": 1, "maxLength": MAX_GOAL_CHARS}}, ["goal"]),
        _tool("skyfall_stop", "Stop", "Stops whatever Skyfall is doing now.", {}),
    ]


def _text(text: str, *, error: bool = False, extra: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}, *(extra or [])], "isError": error}


def _json_text(data: Any, *, error: bool = False, extra: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return _text(json.dumps(data, ensure_ascii=False, indent=2), error=error, extra=extra)


class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


class ControlService:
    """MCP over JSON-RPC: no HTTP, no Skyfall. ``handle`` takes one decoded message, returns the reply (or None)."""

    def __init__(self, bridge: Bridge, dry_run: Callable[[], bool],
                 on_event: Callable[[str, dict[str, Any]], None] | None = None) -> None:
        self.bridge = bridge
        self.dry_run = dry_run
        self._on_event = on_event
        self._tools = {t["name"]: t for t in tool_definitions()}

    # ------------------------------------------------------------ JSON-RPC
    def handle(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(
                message.get("method"), str):
            return self._error(message.get("id") if isinstance(message, dict) else None, -32600, "Invalid request")
        msg_id, method = message.get("id"), message["method"]
        notification = "id" not in message
        params = message.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return None if notification else self._error(msg_id, -32602, "params must be an object")
        try:
            result = self._dispatch(method, params, notification)
        except RpcError as exc:
            return None if notification else self._error(msg_id, exc.code, exc.message)
        except Exception:
            log.exception("control request failed (%s)", method)
            return None if notification else self._error(msg_id, -32603, "Internal error")
        if notification:
            return None
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    @staticmethod
    def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    def _dispatch(self, method: str, params: dict[str, Any], notification: bool) -> Any:
        if method == "initialize":
            wanted = params.get("protocolVersion")
            return {"protocolVersion": wanted if wanted in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "title": "Claude-Skyfall", "version": "1"},
                    "instructions": (
                        "Skyfall operates a Windows PC for its user. Start with skyfall_observe. skyfall_act and "
                        "skyfall_run only describe what they would do while the user's dry-run switch is on. "
                        "Risky steps always ask the user on their own screen.")}
        if method.startswith("notifications/"):
            return None
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": list(self._tools.values())}
        if method == "tools/call":
            return self._call(params)
        if notification:
            return None
        raise RpcError(-32601, f"Method not found: {method}")

    # ------------------------------------------------------------ tools
    def _call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        args = params.get("arguments", {})
        if args is None:
            args = {}
        if not isinstance(name, str) or name not in self._tools:
            raise RpcError(-32602, f"Unknown tool: {str(name)[:60]}")
        if not isinstance(args, dict):
            raise RpcError(-32602, "arguments must be an object")
        allowed = set(self._tools[name]["inputSchema"]["properties"])
        for key in args:
            if looks_like_credential(key):
                raise RpcError(-32602, "Skyfall never accepts keys, tokens or passwords as arguments")
            if key not in allowed:
                raise RpcError(-32602, f"Unexpected argument: {str(key)[:40]}")
        self._event("control_tool", tool=name)
        try:
            return getattr(self, f"_tool_{name}")(args)
        except BusyError:
            return _text("Skyfall is busy with another task. Try again when it is done, or call skyfall_stop.",
                         error=True)

    def _event(self, kind: str, **data: Any) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, data)
            except Exception:  # noqa: BLE001 - logging must never break a request
                pass

    def _tool_skyfall_status(self, _args: dict[str, Any]) -> dict[str, Any]:
        return _json_text({**self.bridge.status(), "dry_run": bool(self.dry_run())})

    def _tool_skyfall_doctor(self, _args: dict[str, Any]) -> dict[str, Any]:
        return _json_text({**self.bridge.doctor(), "dry_run": bool(self.dry_run())})

    def _tool_skyfall_observe(self, _args: dict[str, Any]) -> dict[str, Any]:
        blocks = self.bridge.observe()
        return {"content": blocks, "isError": False}

    def _tool_skyfall_stop(self, _args: dict[str, Any]) -> dict[str, Any]:
        was_running = self.bridge.stop()
        return _json_text({"stopped": bool(was_running)})

    def _tool_skyfall_act(self, args: dict[str, Any]) -> dict[str, Any]:
        from pydantic import ValidationError  # noqa: PLC0415

        from agent import ActionBatch, step_label  # noqa: PLC0415

        screenshot = args.get("screenshot", False)
        if not isinstance(screenshot, bool):
            raise RpcError(-32602, "screenshot must be true or false")
        try:
            batch = ActionBatch.model_validate({"actions": args.get("actions"),
                                                "stop_condition": args.get("stop_condition", ""),
                                                "expect_change": args.get("expect_change", True)})
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5])
            return _text(f"Invalid actions, nothing was done. {problems}", error=True)
        if self.dry_run():
            plan = [f"{i + 1}. {step_label(step, None)}" for i, step in enumerate(batch.actions)]
            return _json_text({"status": "dry_run", "would_run": plan,
                               "note": "Nothing was done: the user's dry-run switch is on in Skyfall's Settings."})
        outcome = self.bridge.act(batch, screenshot)
        extra = outcome.pop("content", None)
        bad = outcome.get("status") in ("failed", "denied", "paused", "stopped")
        return _json_text(outcome, error=bad, extra=extra)

    def _tool_skyfall_run(self, args: dict[str, Any]) -> dict[str, Any]:
        goal = args.get("goal")
        if not isinstance(goal, str) or not goal.strip():
            raise RpcError(-32602, "goal must be a non-empty string")
        if len(goal) > MAX_GOAL_CHARS:
            raise RpcError(-32602, f"goal is longer than {MAX_GOAL_CHARS} characters")
        if self.dry_run():
            return _json_text({"status": "dry_run", "would_run": goal.strip(),
                               "note": "Nothing was started: the user's dry-run switch is on in Skyfall's Settings."})
        outcome = self.bridge.run(goal.strip())
        return _json_text(outcome, error=outcome.get("status") in ("error", "refusal"))


# ============================================================================= HTTP
class _Handler(http.server.BaseHTTPRequestHandler):
    server_version = "Skyfall"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 15

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, status: int, body: dict[str, Any] | None = None, headers: dict[str, str] | None = None,
              *, close: bool = False) -> None:
        raw = b"" if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        if raw:
            self.wfile.write(raw)

    def _reject(self, status: int, message: str, headers: dict[str, str] | None = None) -> None:
        self._send(status, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": message}},
                   headers, close=True)

    def _method_not_allowed(self) -> None:
        self._send(405, None, {"Allow": "POST"}, close=True)

    def do_GET(self) -> None:
        self._method_not_allowed()

    def do_PUT(self) -> None:
        self._method_not_allowed()

    def do_DELETE(self) -> None:
        self._method_not_allowed()

    def do_PATCH(self) -> None:
        self._method_not_allowed()

    def do_OPTIONS(self) -> None:
        self._method_not_allowed()

    def do_HEAD(self) -> None:
        self._method_not_allowed()

    def do_POST(self) -> None:
        srv: ControlServer = self.server.control  # type: ignore[attr-defined]
        if self.path.split("?", 1)[0] != "/mcp":
            return self._reject(404, "not found")
        denied = check_request(self.client_address[0], self.headers.get("Host"), self.headers.get("Origin"), srv.port)
        if denied is not None:
            return self._reject(*denied)
        if not srv.limiter.allow():
            return self._reject(429, "slow down", {"Retry-After": "1"})
        locked = srv.guard.locked_for()
        if locked > 0:
            return self._reject(429, "too many wrong tokens; try again later", {"Retry-After": str(int(locked) + 1)})
        if not srv.authorised(self.headers.get("Authorization")):
            srv.guard.failed()
            srv.event("control_auth_failed", {})
            return self._reject(401, "missing or wrong token", {"WWW-Authenticate": "Bearer"})
        if (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower() != "application/json":
            return self._reject(415, "send application/json")
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            return self._reject(411, "send a Content-Length")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._reject(411, "send a Content-Length")
        if length < 0:
            return self._reject(411, "send a Content-Length")
        if length > MAX_BODY_BYTES:
            return self._reject(413, f"requests over {MAX_BODY_BYTES // 1024} KiB are refused")
        try:
            body = self.rfile.read(length)
        except OSError:
            return self._reject(408, "request timed out")
        try:
            message = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return self._send(400, {"jsonrpc": "2.0", "id": None,
                                    "error": {"code": -32700, "message": "Parse error"}})
        if isinstance(message, list):
            return self._send(400, {"jsonrpc": "2.0", "id": None,
                                    "error": {"code": -32600, "message": "Batches are not supported"}})
        reply = srv.service.handle(message)
        if reply is None:
            return self._send(202)
        self._send(200 if "result" in reply or reply["error"]["code"] != -32600 else 400, reply)


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 16
    control: ControlServer


class ControlServer:
    def __init__(self, bridge: Bridge, tokens: TokenStore, port: int, dry_run: Callable[[], bool],
                 on_event: Callable[[str, dict[str, Any]], None] | None = None,
                 limiter: RateLimiter | None = None, guard: AuthGuard | None = None) -> None:
        self.tokens = tokens
        self._requested_port = port
        self.on_event = on_event
        self.service = ControlService(bridge, dry_run, on_event)
        self.limiter = limiter or RateLimiter()
        self.guard = guard or AuthGuard()
        self._httpd: _Server | None = None
        self._thread: threading.Thread | None = None
        self.port = port

    def event(self, kind: str, data: dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(kind, data)
            except Exception:  # noqa: BLE001
                pass

    def authorised(self, header: str | None) -> bool:
        expected = self.tokens.get().encode("utf-8")
        scheme, _, supplied = (header or "").partition(" ")
        if scheme.lower() != "bearer":
            hmac.compare_digest(b"x" * len(expected), expected)          # same work either way
            return False
        return hmac.compare_digest(supplied.strip().encode("utf-8", "replace"), expected)

    def start(self) -> int:
        """Bind 127.0.0.1 and serve in the background. Returns the port. OSError if it can't bind."""
        httpd = _Server(("127.0.0.1", self._requested_port), _Handler)
        httpd.control = self
        self.port = int(httpd.server_address[1])
        self._httpd = httpd
        self._thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.2},
                                        name="control-server", daemon=True)
        self._thread.start()
        log.info("control server listening on 127.0.0.1:%d", self.port)
        return self.port

    def stop(self) -> None:
        httpd, self._httpd = self._httpd, None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    @property
    def running(self) -> bool:
        return self._httpd is not None


# ============================================================================= the running app
class AppBridge:
    """Connects the tools to the running Skyfall, through the same objects the app's own commands use."""

    def __init__(self, *, agent: Any, perception: Any, ui: Any, session: Any, busy: threading.Lock,
                 lifecycle: threading.Lock, dry_run: Callable[[], bool], port: Callable[[], int]) -> None:
        self.agent, self.perception, self.ui, self.session = agent, perception, ui, session
        self._busy, self._lifecycle = busy, lifecycle
        self._dry_run, self._port = dry_run, port

    # ---- one task at a time, exactly like main.start_task
    def _begin(self) -> None:
        with self._lifecycle:
            if not self._busy.acquire(blocking=False):
                raise BusyError
        self.perception.grabber.acquire_active()
        # Everything one task builds up in the executor (typed-text guard and its approvals, the injection
        # warning, stuck tracking, the last zoom picture, batch runs with their frames) starts clean: the
        # control server never calls run_task, which is what does this for the app's own commands.
        executor = getattr(self.agent, "executor", None)
        new_task = getattr(executor, "new_task", None)
        if callable(new_task):
            new_task()
        else:
            guard = getattr(self.agent, "guard", None)
            if guard is not None:
                guard.new_task()                # approvals from an earlier task never carry over

    def _end(self) -> None:
        try:
            self.perception.grabber.release_active()
        finally:
            import os_control as osc  # noqa: PLC0415

            with self._lifecycle:
                osc.ABORT_EVENT.clear()
                self._busy.release()

    # ---- tools
    def status(self) -> dict[str, Any]:
        return {"busy": self._busy.locked(), "server": {"host": "127.0.0.1", "port": self._port()}}

    def doctor(self) -> dict[str, Any]:
        import os_control as osc  # noqa: PLC0415

        uia = getattr(self.perception, "uia", None)
        error = getattr(uia, "_init_error", None)
        return {"windows": bool(osc.IS_WINDOWS),
                "ui_automation": "unavailable: " + str(error) if error else ("ready" if uia is not None else "n/a"),
                "busy": self._busy.locked()}

    def observe(self) -> list[dict[str, Any]]:
        from agent import observation_blocks  # noqa: PLC0415

        self._begin()
        try:
            obs = self.perception.observe()
            return to_mcp_content(observation_blocks(obs, 0))
        finally:
            self._end()

    def act(self, batch: Any, screenshot: bool) -> dict[str, Any]:
        import os_control as osc  # noqa: PLC0415
        from agent import observation_blocks, step_label  # noqa: PLC0415
        from telemetry import now_ms  # noqa: PLC0415

        self._begin()
        status, watch, run, obs = "ok", None, None, None
        try:
            obs = self.perception.observe()
            self.ui.plan([step_label(s, obs) for s in batch.actions])
            self.ui.state("acting", {"stop_condition": batch.stop_condition})
            start_watch = getattr(self.agent, "_start_cursor_watch", None)
            watch = start_watch() if start_watch is not None else None       # moving the mouse always wins
            run = self.agent.executor.start_batch(obs)
            try:
                for step in batch.actions:
                    if not run.step(step):
                        break
            except osc.TookOverError:
                status = "paused"
            except osc.AbortedError:
                status = "stopped"
            finally:
                run.close()
            results = run.results
            if status == "ok":
                if any(r.log_record.get("denied") for r in results):
                    status = "denied"
                elif len(results) < len(batch.actions) or not all(r.ok for r in results):
                    status = "failed"
            extra: list[dict[str, Any]] | None = None
            if screenshot and status != "paused":
                after = self.perception.observe(settle_from_ms=now_ms(), baseline=obs)
                extra = to_mcp_content(observation_blocks(after, 1))
            out: dict[str, Any] = {
                "status": status,
                "results": [{"i": r.index, "type": r.type, "ok": r.ok, "detail": r.detail} for r in results],
                "not_run": len(batch.actions) - len(results)}
            if status == "paused":
                out["note"] = "The user moved the mouse, so Skyfall stopped. The user's input always wins."
            elif status == "stopped":
                out["note"] = "The user stopped Skyfall (Esc twice or Stop)."
            elif status == "denied":
                out["note"] = "The user said no on their screen. Do not retry that action."
            if extra:
                out["content"] = extra
            return out
        finally:
            stop_watch = getattr(self.agent, "_stop_cursor_watch", None)
            if stop_watch is not None and watch is not None:
                stop_watch(watch)
            drop_runs = getattr(getattr(self.agent, "executor", None), "drop_runs", None)
            if callable(drop_runs):
                drop_runs()                     # nothing judges these batches: don't keep their frames
            self.ui.state("idle", {})
            self._end()

    def run(self, goal: str) -> dict[str, Any]:
        self._begin()
        try:
            outcome = self.agent.run_task(goal, None, {"source": "control"})
        finally:
            self._end()
        return {"status": outcome.status, "message": outcome.message, "turns": outcome.turns,
                "seconds": round(outcome.wall_ms / 1000.0, 1)}

    def stop(self) -> bool:
        import os_control as osc  # noqa: PLC0415

        with self._lifecycle:
            running = self._busy.locked()
            self.agent.abort()
            if not running:
                osc.ABORT_EVENT.clear()
        return running


def to_mcp_content(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Anthropic-style content blocks (image / text) as MCP content."""
    out: list[dict[str, Any]] = []
    for b in blocks:
        if b.get("type") == "image":
            src = b.get("source", {})
            out.append({"type": "image", "data": src.get("data", ""), "mimeType": src.get("media_type", "image/webp")})
        elif b.get("type") == "text":
            out.append({"type": "text", "text": b.get("text", "")})
    return out
