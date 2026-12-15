"""Settings window persistence: settings.json feeds load_config with the right precedence."""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import user_settings as us
from config import load_config


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN001, ANN201
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("APPDATA", raising=False)
    for name in list(os.environ):
        if name.startswith("SKYFALL_"):
            monkeypatch.delenv(name)
    return tmp_path


def test_save_merges_and_round_trips() -> None:
    us.save_settings({"MAX_TURNS": 40})
    us.save_settings({"ENABLE_VOICE": False})
    assert us.load_settings() == {"MAX_TURNS": 40, "ENABLE_VOICE": False}


def test_saved_settings_reach_config() -> None:
    us.save_settings({"MAX_TURNS": 40, "OVERLAY_POSITION": "top_center", "ENABLE_VOICE": False,
                      "USE_GPU": False})
    cfg = load_config()
    assert (cfg.MAX_TURNS, cfg.OVERLAY_POSITION, cfg.ENABLE_VOICE, cfg.USE_GPU) == (40, "top_center", False, False)


def test_env_and_cli_beat_saved_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    us.save_settings({"MAX_TURNS": 40, "MAX_TASK_SECONDS": 300})
    monkeypatch.setenv("SKYFALL_MAX_TURNS", "12")
    cfg = load_config(MAX_TASK_SECONDS=90, USE_GPU=False)
    assert (cfg.MAX_TURNS, cfg.MAX_TASK_SECONDS) == (12, 90)


def test_bad_saved_values_never_block_startup(isolated_settings) -> None:  # noqa: ANN001
    us.save_settings({"OVERLAY_POSITION": "nowhere", "MAX_TURNS": "lots", "UNKNOWN": 1})
    cfg = load_config(USE_GPU=False)
    assert cfg.OVERLAY_POSITION == "bottom_center"
    assert cfg.MAX_TURNS == 25
    (isolated_settings / "claude-skyfall" / "settings.json").write_text("{not json", encoding="utf-8")
    assert load_config(USE_GPU=False).MAX_TURNS == 25


def test_settings_file_is_plain_json(isolated_settings) -> None:  # noqa: ANN001
    us.save_settings({"DEBUG_SAVE_FRAMES": True})
    raw = (isolated_settings / "claude-skyfall" / "settings.json").read_text(encoding="utf-8")
    assert json.loads(raw) == {"DEBUG_SAVE_FRAMES": True}
