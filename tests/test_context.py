"""What Claude gets with each screenshot: other open windows, the browser's address, and switching windows."""

from __future__ import annotations

import dataclasses
import os
import sys
import types
from typing import Any

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent as agent_mod
import os_control as osc
import perception
from config import SkyfallConfig
from tests.test_agent_loop import FakePerception


def test_addresses_keep_the_page_but_not_secrets() -> None:
    assert perception.clean_url("github.com/anthropics") == "https://github.com/anthropics"
    url = perception.clean_url("https://www.google.com/search?q=weather+pune&token=abc123&sig=zz#frag")
    assert "q=weather+pune" in url and "abc123" not in url and "zz" not in url and "#frag" not in url
    assert perception.clean_url("https://login.example.com/cb?code=SECRET&state=X") \
        == "https://login.example.com/cb?code=hidden&state=hidden"
    assert len(perception.clean_url("https://a.com/" + "x" * 500)) <= 200


def _obs(**extra: Any) -> Any:
    return dataclasses.replace(FakePerception().observe(), **extra)


def test_context_carries_url_and_windows_without_handles() -> None:
    obs = _obs(browser_url="https://mail.google.com/mail/u/0/#inbox",
               windows=[{"id": "w1", "hwnd": 42, "title": "Budget.xlsx - Excel", "app": "excel", "minimized": False},
                        {"id": "w2", "hwnd": 43, "title": "Spotify", "app": "spotify", "minimized": True}])
    ctx = obs.context()
    assert ctx["window"]["url"] == "https://mail.google.com/mail/u/0/#inbox"
    assert ctx["open_windows"] == [{"id": "w1", "title": "Budget.xlsx - Excel", "app": "excel"},
                                   {"id": "w2", "title": "Spotify", "app": "spotify", "minimized": True}]
    assert obs.window_hwnd("w2") == 43 and obs.window_hwnd("w9") is None
    bare = _obs().context()
    assert "url" not in bare["window"] and "open_windows" not in bare


def test_other_windows_exclude_the_front_one_and_skyfall(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [osc.WindowEntry(i, f"Window {i}", "app", False) for i in range(1, 15)]
    monkeypatch.setattr(osc, "list_windows", lambda: entries)
    p = perception.Perception.__new__(perception.Perception)
    p.ignore_hwnds = {3}
    out = p._other_windows(fg_hwnd=1)
    assert [w["hwnd"] for w in out][:3] == [2, 4, 5] and len(out) == 10
    assert [w["id"] for w in out[:2]] == ["w1", "w2"]


def test_focus_window_action(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SkyfallConfig(USE_GPU=False)
    ex = agent_mod.ActionExecutor(cfg, types.SimpleNamespace(uia=None), agent_mod.NullUI())
    monkeypatch.setattr(ex.input, "wait_for_physical_modifiers_released", lambda: True)
    focused: list[int] = []
    monkeypatch.setattr(osc, "focus_window", lambda hwnd: focused.append(hwnd) or True)
    obs = _obs(windows=[{"id": "w1", "hwnd": 42, "title": "Inbox - Outlook", "app": "olk", "minimized": False}])
    batch = agent_mod.ActionBatch.model_validate(
        {"actions": [{"type": "focus_window", "window_id": "w1"}], "stop_condition": "Outlook in front"})
    assert agent_mod.step_label(batch.actions[0], obs) == "Switch to “Inbox - Outlook”"
    results = ex.run(batch, obs)
    assert results[0].ok and focused == [42]
    bad = agent_mod.ActionBatch.model_validate(
        {"actions": [{"type": "focus_window", "window_id": "w7"}], "stop_condition": "x"})
    results = ex.run(bad, obs)
    assert not results[0].ok and "unknown window_id" in results[0].detail
    with pytest.raises(ValueError):
        agent_mod.ActionStep.model_validate({"type": "focus_window"})


def test_prompt_and_tool_explain_the_new_context() -> None:
    prompt = agent_mod.system_prompt("recap")
    assert "open_windows" in prompt and "focus_window" in prompt and "url" in prompt
    step = next(t for t in agent_mod.TOOLS if t["name"] == "execute_actions")["input_schema"]["properties"]
    assert "focus_window" in step["actions"]["items"]["properties"]["type"]["enum"]
