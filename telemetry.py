"""Latency / token telemetry, the rich terminal HUD, and the rolling debug trace.

Every task turn produces one :class:`TurnMetrics` row. Rows are

* printed to the terminal as a compact, colour-coded HUD line,
* appended to ``logs/session_<timestamp>/trace.jsonl`` (always), and
* optionally accompanied by ``turn_XX_annotated.webp`` (``DEBUG_SAVE_FRAMES``)
  showing the exact click targets drawn on the 1568px frame Claude saw.

Only the newest ``KEEP_SESSIONS`` session folders are kept.
"""

from __future__ import annotations

import io
import json
import logging
import shutil
import threading
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table
from rich.text import Text

log = logging.getLogger("skyfall.telemetry")

CONSOLE = Console(highlight=False, soft_wrap=False)
_PRINT_LOCK = threading.Lock()


def now_ms() -> float:
    return time.perf_counter_ns() / 1_000_000.0


class Stopwatch:
    """``with Stopwatch() as sw: ...`` then ``sw.ms``; or ``sw.lap()`` for splits."""

    __slots__ = ("_end", "_start")

    def __init__(self) -> None:
        self._start = time.perf_counter_ns()
        self._end: int | None = None

    def __enter__(self) -> Stopwatch:
        self._start = time.perf_counter_ns()
        self._end = None
        return self

    def __exit__(self, *exc: object) -> None:
        self._end = time.perf_counter_ns()

    @property
    def ms(self) -> float:
        end = self._end if self._end is not None else time.perf_counter_ns()
        return (end - self._start) / 1_000_000.0

    @property
    def us(self) -> float:
        end = self._end if self._end is not None else time.perf_counter_ns()
        return (end - self._start) / 1_000.0


@dataclass
class TurnMetrics:
    task_id: str
    turn: int
    model: str = ""
    route_reason: str = ""
    streamed: bool = False            # actions ran while Claude was still writing them
    settle_ms: float = 0.0
    settled: bool = True
    encode_ms: float = 0.0
    uia_ms: float = 0.0
    uia_count: int = 0
    ttft_ms: float = 0.0
    api_ms: float = 0.0
    exec_ms: float = 0.0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    action_ok: bool = True
    screen_changed: bool | None = None
    dropped_thinking_blocks: int = 0
    note: str = ""

    @property
    def cache_hit_pct(self) -> float:
        total = self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
        return 100.0 * self.cache_read_tokens / total if total else 0.0

    def to_record(self) -> dict[str, Any]:
        rec = asdict(self)
        rec["cache_hit_pct"] = round(self.cache_hit_pct, 1)
        rec["ts"] = datetime.now().isoformat(timespec="milliseconds")
        for key in ("settle_ms", "encode_ms", "uia_ms", "ttft_ms", "api_ms", "exec_ms"):
            rec[key] = round(rec[key], 2)
        return rec


def _ms_style(value: float, good: float, ok: float) -> str:
    if value <= good:
        return "green"
    if value <= ok:
        return "yellow"
    return "red"


def _short_model(model: str) -> str:
    return model.replace("claude-", "")


def print_turn(m: TurnMetrics) -> None:
    """One dense HUD line per turn:  Settle | Encode | UIA | TTFT | API | Exec | Cache."""
    t = Text()
    t.append(f" T{m.turn:02d} ", style="bold black on #FF8A4C")
    t.append(f" {_short_model(m.model):<12}", style="bold cyan")
    t.append(" │ Settle ", style="dim")
    t.append(f"{m.settle_ms:6.0f}ms", style=_ms_style(m.settle_ms, 150, 600))
    if not m.settled:
        t.append("*", style="red")
    t.append(" │ Encode ", style="dim")
    t.append(f"{m.encode_ms:5.1f}ms", style=_ms_style(m.encode_ms, 8, 25))
    t.append(" │ UIA ", style="dim")
    t.append(f"{m.uia_ms:5.1f}ms", style=_ms_style(m.uia_ms, 30, 80))
    t.append(f" ({m.uia_count:>2})", style="dim")
    t.append(" │ TTFT ", style="dim")
    t.append(f"{m.ttft_ms:6.0f}ms", style=_ms_style(m.ttft_ms, 700, 1500))
    t.append(" │ API ", style="dim")
    t.append(f"{m.api_ms / 1000:5.2f}s", style=_ms_style(m.api_ms, 1500, 3500))
    t.append(" │ Exec ", style="dim")
    t.append(f"{m.exec_ms:6.0f}ms", style=_ms_style(m.exec_ms, 300, 1200))
    t.append(" │ Cache ", style="dim")
    t.append(f"{m.cache_hit_pct:5.1f}%", style="green" if m.cache_hit_pct >= 50 else "yellow")
    t.append(f" │ {len(m.actions)} act", style="dim")
    if m.screen_changed is False:
        t.append(" · no change", style="yellow")
    if not m.action_ok:
        t.append(" · action error", style="red")
    if m.dropped_thinking_blocks:
        t.append(f" · {m.dropped_thinking_blocks} thinking dropped", style="dim")
    with _PRINT_LOCK:
        CONSOLE.print(t)


def _slowest_action() -> str:
    """One line from the local timing log (see timing.py), or '' (off, empty, or any trouble)."""
    try:
        import timing  # noqa: PLC0415

        log = timing.peek()
        return log.slowest_line() if log is not None else ""
    except Exception:  # noqa: BLE001 - a summary line must never break a task
        return ""


def print_task_summary(task_id: str, command: str, rows: Iterable[TurnMetrics], outcome: str,
                       wall_ms: float) -> None:
    rows = list(rows)
    table = Table(title=f"Task {task_id} · {outcome}", title_style="bold", show_edge=False,
                  header_style="bold dim", pad_edge=False)
    for col in ("turns", "wall", "avg settle", "avg UIA", "avg TTFT", "avg API", "tokens in/out",
                "cache hit"):
        table.add_column(col, justify="right")
    n = max(len(rows), 1)
    tin = sum(r.input_tokens + r.cache_read_tokens + r.cache_write_tokens for r in rows)
    tread = sum(r.cache_read_tokens for r in rows)
    table.add_row(
        str(len(rows)),
        f"{wall_ms / 1000:.2f}s",
        f"{sum(r.settle_ms for r in rows) / n:.0f}ms",
        f"{sum(r.uia_ms for r in rows) / n:.1f}ms",
        f"{sum(r.ttft_ms for r in rows) / n:.0f}ms",
        f"{sum(r.api_ms for r in rows) / n / 1000:.2f}s",
        f"{tin}/{sum(r.output_tokens for r in rows)}",
        f"{(100.0 * tread / tin) if tin else 0:.1f}%",
    )
    with _PRINT_LOCK:
        CONSOLE.print(Text(f"  “{command}”", style="italic dim"))
        CONSOLE.print(table)
        slowest = _slowest_action()
        if slowest:
            CONSOLE.print(Text(f"  {slowest}", style="dim"))
        CONSOLE.print()


def print_banner(summary: dict[str, Any]) -> None:
    table = Table(show_header=False, show_edge=False, box=None, pad_edge=False)
    table.add_column(style="dim", justify="right")
    table.add_column(style="bold")
    for key, value in summary.items():
        table.add_row(key, str(value))
    with _PRINT_LOCK:
        CONSOLE.rule("[bold #FF8A4C]◉ Claude-Skyfall[/]")
        CONSOLE.print(table)
        CONSOLE.rule(style="dim")


def print_event(message: str, style: str = "dim") -> None:
    with _PRINT_LOCK:
        CONSOLE.print(Text(f"  {message}", style=style))


class SessionLogger:
    """Owns ``logs/session_<timestamp>/`` - trace.jsonl plus optional annotated frames."""

    def __init__(self, log_dir: str, keep_sessions: int, save_frames: bool) -> None:
        root = Path(log_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = root / f"session_{stamp}"
        suffix = 1
        while self.dir.exists():
            self.dir = root / f"session_{stamp}_{suffix}"
            suffix += 1
        self.dir.mkdir()
        self.save_frames = save_frames
        self._lock = threading.Lock()
        self._trace = (self.dir / "trace.jsonl").open("a", encoding="utf-8")
        self._prune(root, keep_sessions)

    @staticmethod
    def _prune(root: Path, keep: int) -> None:
        sessions = sorted((p for p in root.glob("session_*") if p.is_dir()), key=lambda p: p.stat().st_mtime)
        for stale in sessions[:-keep]:
            shutil.rmtree(stale, ignore_errors=True)

    def write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self._trace.write(line + "\n")
            self._trace.flush()

    def turn(self, metrics: TurnMetrics) -> None:
        self.write({"event": "turn", **metrics.to_record()})

    def event(self, kind: str, **data: Any) -> None:
        self.write({"event": kind, "ts": datetime.now().isoformat(timespec="milliseconds"), **data})

    def save_annotated_frame(self, task_id: str, turn: int, webp_bytes: bytes,
                             markers: list[tuple[float, float, str]]) -> Path | None:
        """Draw crosshairs at image-space ``(x, y, label)`` points and save as WebP."""
        if not self.save_frames:
            return None
        from PIL import Image, ImageDraw  # noqa: PLC0415 - debug-only path

        try:
            img = Image.open(io.BytesIO(webp_bytes)).convert("RGB")
            draw = ImageDraw.Draw(img)
            for x, y, label in markers:
                r = 9
                draw.ellipse((x - r, y - r, x + r, y + r), outline=(255, 64, 64), width=3)
                draw.line((x - 2 * r, y, x + 2 * r, y), fill=(255, 64, 64), width=2)
                draw.line((x, y - 2 * r, x, y + 2 * r), fill=(255, 64, 64), width=2)
                if label:
                    draw.rectangle((x + r + 2, y - 8, x + r + 8 + 7 * len(label), y + 8), fill=(20, 20, 20))
                    draw.text((x + r + 5, y - 7), label, fill=(255, 220, 200))
            path = self.dir / f"{task_id}_turn_{turn:02d}_annotated.webp"
            img.save(path, "WEBP", quality=85)
            return path
        except Exception as exc:  # noqa: BLE001 - debug output must never break a task
            log.warning("could not save annotated frame: %s", exc)
            return None

    def close(self) -> None:
        with self._lock:
            if not self._trace.closed:
                self._trace.close()
