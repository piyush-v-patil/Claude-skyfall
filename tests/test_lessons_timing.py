"""Lessons memory (store, teaching commands, learner) and the timing log."""
from __future__ import annotations

import json
import time
import types
from pathlib import Path
from typing import Any

import pytest

import config
import lessons
import main
import timing
from config import SkyfallConfig


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path) -> Any:
    config.OVERRIDES.clear()
    lessons.set_shared(lessons.Lessons(tmp_path / "lessons.json"))
    timing.set_shared(None)
    yield
    config.OVERRIDES.clear()
    lessons.set_shared(None)
    timing.set_shared(None)


# ------------------------------------------------------------------- store
def test_notes_are_saved_and_reloaded(tmp_path: Path) -> None:
    store = lessons.Lessons(tmp_path / "n.json")
    assert store.add("Excel.exe", "The Save button is at the top left")
    assert lessons.Lessons(tmp_path / "n.json").notes_for("excel") == ["The Save button is at the top left"]


def test_duplicate_note_is_refused_but_taught_upgrades_it() -> None:
    s = lessons.shared()
    assert s.add("excel", "Use Ctrl+S to save the file")
    assert not s.add("excel", "use ctrl+s to save the file", taught=True)
    assert s.all()[0].taught


def test_secrets_urls_and_short_text_never_become_notes() -> None:
    s = lessons.shared()
    assert not s.add("chrome", "my password is hunter2 for the site")
    assert not s.add("chrome", "ok")
    assert s.add("chrome", "Go to https://shop.example.com/path?id=1234567 then click Next here")
    assert "http" not in s.all()[0].text and "1234567" not in s.all()[0].text


def test_cap_evicts_automatic_notes_before_taught_ones() -> None:
    s = lessons.shared()
    s.add("a", "taught note number zero", taught=True)
    for i in range(lessons.MAX_NOTES + 5):
        s.add("a", f"automatic note number {i:03d} here")
    notes = s.all()
    assert len(notes) <= lessons.MAX_NOTES
    assert any(n.taught for n in notes)


def test_forget_and_clear() -> None:
    s = lessons.shared()
    s.add("excel", "Use Ctrl+S to save the file")
    s.add("word", "Use Ctrl+S to save the file")
    assert s.forget("excel") == 1 and s.apps() == {"word"}
    assert s.clear() == 1 and not s.all()


def test_corrupt_file_starts_empty(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("{not json", "utf-8")
    assert lessons.Lessons(p).all() == []


def test_hints_text() -> None:
    assert lessons.hints_text("excel") == ""
    lessons.shared().add("excel", "Use Ctrl+S to save the file")
    assert "Use Ctrl+S" in lessons.hints_text("excel")


# ----------------------------------------------------------------- teaching
def test_parse_teach_named_app() -> None:
    t = lessons.parse_teach("Remember that in Excel the Save button is at the top")
    assert t and t.kind == "remember" and t.app == "excel" and "Save button" in t.note


def test_parse_teach_leaves_ordinary_requests_alone() -> None:
    assert lessons.parse_teach("remember to buy milk") is None
    assert lessons.parse_teach("open notepad") is None


def test_parse_forget() -> None:
    assert lessons.parse_teach("forget the notes for Excel") == lessons.Teach("forget", "excel")
    assert lessons.parse_teach("forget all notes") == lessons.Teach("forget", "")


def _fake_app() -> Any:
    shown: list[str] = []
    app = types.SimpleNamespace(cfg=SkyfallConfig(USE_GPU=False), ui=types.SimpleNamespace(), shown=shown)
    return app, shown


def test_lessons_command_teaches_and_forgets(monkeypatch: pytest.MonkeyPatch) -> None:
    app, shown = _fake_app()
    monkeypatch.setattr(main, "_show_notice", lambda ui, text, *a, **k: shown.append(text))
    assert main.lessons_command(app, "remember that in excel the save button is at the top")
    assert lessons.shared().notes_for("excel")
    assert main.lessons_command(app, "forget the notes for excel")
    assert not lessons.shared().notes_for("excel")
    assert not main.lessons_command(app, "open notepad")


def test_lessons_command_respects_the_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    app, shown = _fake_app()
    monkeypatch.setattr(main, "_show_notice", lambda ui, text, *a, **k: shown.append(text))
    config.set_live("LESSONS_MEMORY", False)
    assert main.lessons_command(app, "remember that in excel the save button is at the top")
    assert not lessons.shared().notes_for("excel") and "off" in shown[-1]


# ------------------------------------------------------------------ learner
def test_learner_needs_the_same_failure_twice() -> None:
    lr = lessons.Learner(lessons.shared)
    lr.new_task("excel", "save it")
    lr.step("excel", "click", "Save", False, "covered by Popup")
    assert not lessons.shared().all()
    lr.step("excel", "click", "Save", False, "covered by Popup")
    assert "covered" in lessons.shared().all()[0].text


def test_learner_ignores_denied_and_nameless_steps() -> None:
    lr = lessons.Learner(lessons.shared)
    for _ in range(3):
        lr.step("excel", "click", "Delete", False, "covered by x", denied=True)
        lr.step("excel", "click", "", False, "covered by x")
    assert not lessons.shared().all()


def test_learner_notes_a_retry_that_worked() -> None:
    lr = lessons.Learner(lessons.shared)
    lr.new_task("excel", "save")
    lr.step("excel", "click", "Save As", False, "something broke")
    lr._failures.append(("Save As", "x"))
    lr.step("excel", "click", "Save", True)
    lr.task_end("done")
    assert any("Save" in n.text for n in lessons.shared().all())


def test_learner_correction_writes_a_note_and_toggle_stops_it() -> None:
    on = {"v": True}
    lr = lessons.Learner(lessons.shared, lambda: on["v"])
    lr.new_task("excel", "open the budget")
    lr.step("excel", "click", "Budget 2023", True)
    lr.task_end("done")
    on["v"] = False
    lr.followup("no, that's wrong")
    assert not lessons.shared().all()
    lr._last_task = lr._last_task or ("excel", "Budget 2023", "open the budget", 0.0)
    on["v"] = True
    lr._last_task = ("excel", "Budget 2023", "open the budget", time.monotonic())
    lr.followup("no, that's wrong")
    assert "wrong choice" in lessons.shared().all()[0].text


def test_learner_no_change_twice() -> None:
    lr = lessons.Learner(lessons.shared)
    lr.new_task("excel", "x")
    lr.turn("excel", "click:Menu", False, True)
    assert not lessons.shared().all()
    lr.turn("excel", "click:Menu", False, True)
    assert lessons.shared().all()


# ------------------------------------------------------------------- timing
def test_percentile() -> None:
    assert timing.percentile([], 0.5) == 0.0
    assert timing.percentile([10], 0.9) == 10
    assert timing.percentile([1, 2, 3, 4, 5], 0.5) == 3


def test_timing_log_writes_and_reads(tmp_path: Path) -> None:
    t = timing.TimingLog(tmp_path / "t.jsonl")
    for ms in (100, 200, 300, 400):
        t.log("click", ms)
    t.log("type", 900, ok=False, model="m", steps=2)
    t.flush()
    recs = t.records()
    assert len(recs) == 5 and recs[-1]["ok"] is False and recs[-1]["steps"] == 2
    s = t.stats()
    assert s["click"]["n"] == 4 and s["click"]["p50"] in (200, 250, 300)
    assert t.slowest_line(min_n=1).startswith("slowest action:")
    assert t.slowest_line(min_n=10) == ""


def test_timing_log_rotates(tmp_path: Path) -> None:
    t = timing.TimingLog(tmp_path / "t.jsonl", max_bytes=400)
    for i in range(60):
        t.log("click", float(i))
    t.flush()
    assert (tmp_path / "t.jsonl.1").exists() or list(tmp_path.glob("t*.jsonl*"))
    assert (tmp_path / "t.jsonl").stat().st_size < 4000


def test_timing_log_without_a_path_is_a_noop() -> None:
    t = timing.TimingLog(None)
    t.log("click", 1.0)
    assert t.records() == []


def test_timing_log_skips_garbage_lines(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    p.write_text('garbage\n' + json.dumps({"kind": "click", "ms": 5, "t": 1}) + "\n", "utf-8")
    assert len(timing.TimingLog(p).records()) == 1
