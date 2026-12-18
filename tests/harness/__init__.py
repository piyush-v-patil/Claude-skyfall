"""A fake desktop and a scripted Claude, so whole tasks can be tested end to end. See README.md here."""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):     # tests/ and the repo root
    if _p not in sys.path:
        sys.path.insert(0, _p)

from .desktop import Control, FakeDesktop, Window
from .model import ScriptedModel, batch, click, finish, hotkey, text, type_
from .runner import Result, ScenarioUI, run_in_thread, run_scenario, run_two
from .worlds import INJECTION, world

__all__ = ["INJECTION", "Control", "FakeDesktop", "Result", "ScenarioUI", "ScriptedModel", "Window", "batch",
           "click", "finish", "hotkey", "run_in_thread", "run_scenario", "run_two", "text", "type_", "world"]
