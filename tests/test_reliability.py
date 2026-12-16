"""Guards against the small mistakes: typing into the wrong place, double submits, retyping,
clicking something that is now covered, racing the Start menu, and opening apps / sites."""

from __future__ import annotations

import os
import threading
import time
import types
from typing import Any

import numpy as np
import pytest

import agent as agent_mod
import main
import os_control as osc
from config import SkyfallConfig
from perception import HitInfo, Observation, UIElement
from quick_commands import AppEntry, QuickCommands, WindowInfo


class FakeInput:
    def __init__(self) -> None:
        self.log: list[tuple[str, Any]] = []

    def wait_for_physical_modifiers_released(self) -> bool:
        return True

    def check_abort(self) -> None: ...
    def release_all(self) -> None: ...

    def _sleep(self, ms: float) -> None: ...

    def held_modifiers(self) -> set[str]:
        return set()

    def click(self, x: int, y: int, **kw: Any) -> None:
        self.log.append(("click", (x, y)))

    def type_text(self, text: str) -> None:
        self.log.append(("type", text))

    def hotkey(self, keys: list[str]) -> None:
        self.log.append(("hotkey", tuple(keys)))


class FakeUia:
    def __init__(self, *focus: HitInfo | None) -> None:
        self.focus = list(focus)

    def focused(self) -> HitInfo | None:
        return self.focus.pop(0) if len(self.focus) > 1 else self.focus[0]

    def element_at(self, x: int, y: int) -> None:
        return None


def _executor(*focus: HitInfo | None) -> tuple[agent_mod.ActionExecutor, FakeInput]:
    ex = agent_mod.ActionExecutor(SkyfallConfig(USE_GPU=False, CONFIRM_DESTRUCTIVE=False),
                                  types.SimpleNamespace(uia=FakeUia(*focus)), agent_mod.NullUI())
    ex.input = FakeInput()  # type: ignore[assignment]
    return ex, ex.input  # type: ignore[return-value]


def _obs() -> Observation:
    mon = osc.Monitor(0, r"\\.\DISPLAY1", osc.Rect(0, 0, 1920, 1080), osc.Rect(0, 0, 1920, 1040), True)
    return Observation(seq=1, captured_ms=0.0, monitor=mon, frame=np.zeros((4, 4, 3), np.uint8), image=b"",
                       img_w=1920, img_h=1080, fg_hwnd=7, window_title="Inbox", process="msedge.exe",
                       elements=[UIElement("e1", "Edit", "Search", osc.Rect(100, 100, 300, 130)),
                                 UIElement("e2", "Button", "Send", osc.Rect(400, 100, 460, 130))])


def _batch(*actions: dict[str, Any]) -> agent_mod.ActionBatch:
    return agent_mod.ActionBatch.model_validate({"actions": list(actions), "stop_condition": "x"})


def test_typing_refused_when_focus_is_on_a_button() -> None:
    ex, inp = _executor(HitInfo("Button", "Like"))
    results = ex.run(_batch({"type": "type", "text": "hello world"}), _obs())
    assert not results[0].ok and "not a text field" in results[0].detail
    assert inp.log == []


def test_typing_waits_for_the_field_to_take_focus_after_a_click() -> None:
    ex, inp = _executor(HitInfo("Pane", "page"), HitInfo("Pane", "page"), HitInfo("Edit", "Search"))
    results = ex.run(_batch({"type": "click", "element_id": "e1"}, {"type": "type", "text": "cats"}), _obs())
    assert all(r.ok for r in results) and inp.log[-1] == ("type", "cats")


def test_typing_goes_ahead_without_ui_automation() -> None:
    ex, inp = _executor(None)
    assert ex.run(_batch({"type": "type", "text": "hi"}), _obs())[0].ok and inp.log == [("type", "hi")]


def test_text_already_in_the_field_is_not_typed_again_but_still_submitted() -> None:
    ex, inp = _executor(HitInfo("Edit", "Search", value="weather in  Pune"))
    results = ex.run(_batch({"type": "type", "text": "Weather in Pune\n"}), _obs())
    assert results[0].ok and "not typed again" in results[0].detail
    assert inp.log == [("type", "\n")]
    # A short or different text is typed as usual.
    ex, inp = _executor(HitInfo("Edit", "Search", value="hello there"))
    ex.run(_batch({"type": "type", "text": "there"}), _obs())
    assert inp.log == [("type", "there")]


def test_enter_after_text_ending_in_newline_is_not_pressed_twice() -> None:
    ex, inp = _executor(HitInfo("Edit", "Search"))
    results = ex.run(_batch({"type": "type", "text": "cats\n"}, {"type": "hotkey", "keys": ["enter"]}), _obs())
    assert all(r.ok for r in results) and "skipped" in results[1].detail
    assert inp.log == [("type", "cats\n")]


def test_click_on_a_covered_element_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(osc, "IS_WINDOWS", True)
    monkeypatch.setattr(osc, "root_window", lambda h: h)
    monkeypatch.setattr(osc, "top_window_at", lambda x, y: 99)
    monkeypatch.setattr(osc, "window_pid", lambda h: {7: 100, 99: 200}.get(h, 0))
    monkeypatch.setattr(osc, "window_title", lambda h: "Steam")
    ex, inp = _executor(HitInfo("Edit", "Search"))
    results = ex.run(_batch({"type": "click", "element_id": "e2"}), _obs())
    assert not results[0].ok and "covered by “Steam”" in results[0].detail and inp.log == []
    # Our own overlay, or a menu of the same app, is fine.
    monkeypatch.setattr(osc, "window_pid", lambda h: {7: 100, 99: os.getpid()}.get(h, 0))
    assert ex.run(_batch({"type": "click", "element_id": "e2"}), _obs())[0].ok


def test_batch_stops_if_the_start_menu_never_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(osc, "IS_WINDOWS", True)
    monkeypatch.setattr(osc, "foreground_window", lambda: 7)
    monkeypatch.setattr(osc, "foreground_process", lambda: "msedge")
    monkeypatch.setattr(agent_mod, "START_MENU_WAIT_S", 0.05)
    ex, inp = _executor(HitInfo("Edit", "Search"))
    results = ex.run(_batch({"type": "hotkey", "keys": ["win"]}, {"type": "type", "text": "notepad\n"}), _obs())
    assert results[0].ok and not results[1].ok and "Start menu did not open" in results[1].detail
    assert ("type", "notepad\n") not in inp.log
    monkeypatch.setattr(osc, "foreground_process", lambda: "searchhost")
    results = ex.run(_batch({"type": "hotkey", "keys": ["win"]}, {"type": "type", "text": "notepad\n"}), _obs())
    assert all(r.ok for r in results) and inp.log[-1] == ("type", "notepad\n")


class FakePC:
    def __init__(self) -> None:
        self.did: list[tuple[str, Any]] = []

    def windows(self) -> list[WindowInfo]:
        return [WindowInfo(5, "Spotify Premium", "spotify")]

    def launch_app(self, app_id: str) -> None:
        self.did.append(("launch_app", app_id))

    def focus(self, hwnd: int) -> bool:
        self.did.append(("focus", hwnd))
        return True

    def open_url(self, url: str) -> None:
        self.did.append(("open_url", url))


def test_open_app_and_open_url_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    pc = FakePC()
    quick = QuickCommands(pc, apps=[AppEntry("Notepad", "Microsoft.Notepad!App")])
    calls = iter(range(1000))
    monkeypatch.setattr(osc, "front_signature", lambda: (next(calls), ""))  # a new window comes to the front
    ex, _ = _executor(HitInfo("Edit", ""))
    ex.opener = quick
    results = ex.run(_batch({"type": "open_app", "text": "Notepad"}, {"type": "open_app", "text": "spotify"},
                            {"type": "open_url", "text": "youtube.com"}), _obs())
    assert all(r.ok for r in results), [r.detail for r in results]
    assert pc.did == [("launch_app", "Microsoft.Notepad!App"), ("focus", 5), ("open_url", "https://youtube.com")]
    bad = ex.run(_batch({"type": "open_app", "text": "Flurbo Studio"}), _obs())
    assert not bad[0].ok and "no app called" in bad[0].detail
    for url in ("file:///C:/Windows", "javascript:alert(1)", "hello world"):
        res = ex.run(_batch({"type": "open_url", "text": url}), _obs())
        assert not res[0].ok and "not a web address" in res[0].detail
    assert agent_mod.step_label(_batch({"type": "open_url", "text": "https://www.github.com"}).actions[0], None) \
        == "Open github.com"


def test_open_actions_need_text_and_are_in_the_schema() -> None:
    with pytest.raises(ValueError):
        agent_mod.ActionStep.model_validate({"type": "open_app"})
    enum = agent_mod.TOOLS[0]["input_schema"]["properties"]["actions"]["items"]["properties"]["type"]["enum"]
    assert {"open_app", "open_url"} <= set(enum)
    prompt = agent_mod.system_prompt()
    assert "open_app" in prompt and "hotkey [\"win\"], type the app name" not in prompt


def test_open_then_opens_the_app_here_and_leaves_the_rest_to_claude() -> None:
    quick = QuickCommands(FakePC(), apps=[AppEntry("Notepad", "Microsoft.Notepad!App")])
    plan, rest = quick.match_open_then("Open Notepad and write a shopping list")
    assert plan.kind == "launch_app" and rest == "write a shopping list"
    plan, rest = quick.match_open_then("open spotify, then play focus music please")
    assert plan.kind == "focus" and plan.arg == 5 and rest == "play focus music"
    assert quick.match_open_then("open the pod bay doors and let me in") is None
    assert quick.match_open_then("open notepad") is None              # a plain open is an instant command


def test_app_opens_first_then_hands_over(monkeypatch: pytest.MonkeyPatch) -> None:
    pc = FakePC()
    quick = QuickCommands(pc, apps=[AppEntry("Notepad", "Microsoft.Notepad!App")])
    fronts = iter(range(1000))
    monkeypatch.setattr(osc, "front_signature", lambda: (next(fronts), ""))
    tasks: list[tuple[str, Any]] = []
    app = types.SimpleNamespace(
        quick=quick, voice=None, cfg=types.SimpleNamespace(QUICK_COMMANDS=True), _busy=threading.Lock(),
        log=types.SimpleNamespace(exception=lambda *a, **k: None), speaker=types.SimpleNamespace(stop=lambda: None),
        session=types.SimpleNamespace(event=lambda kind, **d: None),
        start_task=lambda text, spec, meta: tasks.append((text, meta)))
    app._try_open_then = lambda text, source: main.SkyfallApp._try_open_then(app, text, source)
    app._open_followup_after = lambda status, wait_s=30.0: main.SkyfallApp._open_followup_after(app, status, wait_s)
    assert main.SkyfallApp._try_quick(app, "open notepad and type hello", "voice")
    end = time.monotonic() + 2
    while not tasks and time.monotonic() < end:
        time.sleep(0.01)
    assert pc.did == [("launch_app", "Microsoft.Notepad!App")]
    assert tasks == [("open notepad and type hello",
                      {"source": "voice", "done_already": "Opened Notepad", "quick_prefix": "launch_app"})]


def test_switching_to_an_open_app_does_not_wait() -> None:
    ex, _ = _executor(HitInfo("Edit", ""))
    ex.opener = QuickCommands(FakePC())
    t0 = time.monotonic()
    assert ex.run(_batch({"type": "open_app", "text": "Spotify"}), _obs())[0].ok
    assert time.monotonic() - t0 < 0.5


def test_claude_is_told_what_was_already_opened() -> None:
    cfg = SkyfallConfig(USE_GPU=False)
    agent = agent_mod.SkyfallAgent.__new__(agent_mod.SkyfallAgent)
    agent.cfg, agent._conversation, agent._recent = cfg, None, []
    conv = agent._start_conversation("open notepad and type hi", _obs(), done_already="Opened Notepad")
    intro = conv.messages[0]["content"][1]["text"]
    assert "Already done by Skyfall before you were asked: Opened Notepad" in intro


class SwitchUI(agent_mod.NullUI):
    def __init__(self, allow: bool = True) -> None:
        self.events: list[Any] = []
        self.allow = allow

    def input_active(self, on: bool) -> None:
        self.events.append(on)

    def confirm(self, title: str, detail: str, timeout_s: float) -> bool:
        self.events.append("confirm")
        return self.allow


def test_capsule_lets_clicks_through_only_while_a_batch_runs() -> None:
    ex, _ = _executor(HitInfo("Edit", "Search"))
    ex.ui = SwitchUI()
    ex.run(_batch({"type": "click", "element_id": "e1"}, {"type": "type", "text": "hi"}), _obs())
    assert ex.ui.events == [True, False]


def test_confirm_buttons_are_clickable_mid_batch() -> None:
    ex, _ = _executor(HitInfo("Pane", ""))
    ex.cfg = SkyfallConfig(USE_GPU=False, CONFIRM_DESTRUCTIVE=True)
    ex.ui = SwitchUI(allow=False)
    results = ex.run(_batch({"type": "hotkey", "keys": ["shift", "delete"]}), _obs())
    assert not results[0].ok
    assert ex.ui.events == [True, False, "confirm", True, False]


def _quick_app(quick: QuickCommands) -> tuple[Any, list[Any], list[Any]]:
    tasks: list[Any] = []
    states: list[Any] = []
    app = types.SimpleNamespace(
        quick=quick, voice=None, cfg=types.SimpleNamespace(QUICK_COMMANDS=True), _busy=threading.Lock(),
        log=types.SimpleNamespace(exception=lambda *a, **k: None),
        ui=types.SimpleNamespace(state=lambda name, info: states.append((name, info.get("message")))),
        start_task=lambda text, spec, meta: tasks.append(text))
    app._is_personal = lambda text: main.SkyfallApp._is_personal(app, text)
    app._try_open_then = lambda text, source: main.SkyfallApp._try_open_then(app, text, source)
    app._open_followup_after = lambda status, wait_s=30.0: main.SkyfallApp._open_followup_after(app, status, wait_s)
    return app, tasks, states


def test_a_broken_local_check_hands_the_command_to_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    quick = QuickCommands(FakePC(), shortcuts={"work mode": ("notepad",)})

    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("bad cache")

    monkeypatch.setattr(quick, "local_plan", boom)
    app, _tasks, states = _quick_app(quick)
    assert main.SkyfallApp._try_quick(app, "summarise this page", "text") is False      # Claude takes it
    assert states == []
    assert main.SkyfallApp._try_quick(app, "work mode", "voice") is True                # personal: stays local
    assert states and states[0][0] == "error"
    monkeypatch.setattr(quick, "match_open_then", boom)
    assert main.SkyfallApp._try_open_then(app, "open notepad and type hi", "voice") is False
