"""A local timing log: one JSON line per executed action and per Claude turn, so speed can be tuned with
real numbers (``timings.jsonl`` in the logs folder; rotated at 5 MB, one old file kept).

Only what the action was and how long it took: no screenshots, no typed text, no control names.
Writing happens on a background thread, so the action thread never waits for the disk.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

log = logging.getLogger("skyfall.timing")

MAX_BYTES = 5 * 1024 * 1024
READ_LINES = 5000                      # statistics come from the newest records only


def percentile(values: list[float], q: float) -> float:
    """The q-quantile (0..1) of ``values`` by linear interpolation; 0.0 for no values."""
    if not values:
        return 0.0
    data = sorted(values)
    pos = (len(data) - 1) * min(max(q, 0.0), 1.0)
    lo = int(pos)
    hi = min(lo + 1, len(data) - 1)
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


class TimingLog:
    def __init__(self, path: Path | None, max_bytes: int = MAX_BYTES) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self._q: queue.SimpleQueue[dict[str, Any] | None] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._size = -1

    # ------------------------------------------------------------- writing
    def log(self, kind: str, ms: float, ok: bool = True, model: str = "", steps: int | None = None) -> None:
        if self.path is None:
            return
        rec: dict[str, Any] = {"t": round(time.time(), 3), "kind": kind, "ms": round(float(ms), 1), "ok": bool(ok)}
        if model:
            rec["model"] = model
        if steps is not None:
            rec["steps"] = int(steps)
        self._q.put(rec)
        self._ensure_thread()

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._writer, name="timing-log", daemon=True)
                self._thread.start()

    def _writer(self) -> None:
        while True:
            first = self._q.get()
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic() + 0.5          # gather a burst into one write
            while len(batch) < 50 and time.monotonic() < deadline:
                try:
                    item = self._q.get(timeout=0.1)
                except queue.Empty:
                    break
                if item is None:
                    self._write(batch)
                    return
                batch.append(item)
            self._write(batch)

    def _write(self, records: list[dict[str, Any]]) -> None:
        assert self.path is not None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self._size < 0:
                self._size = self.path.stat().st_size if self.path.exists() else 0
            if self._size >= self.max_bytes:
                old = self.path.with_name(self.path.name + ".1")
                old.unlink(missing_ok=True)
                self.path.replace(old)
                self._size = 0
            data = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(data)
            self._size += len(data.encode("utf-8"))
        except OSError:
            log.debug("could not write the timing log", exc_info=True)

    def flush(self, timeout: float = 3.0) -> None:
        """Wait until everything queued has been written (tests, shutdown)."""
        end = time.monotonic() + timeout
        while not self._q.empty() and time.monotonic() < end:
            time.sleep(0.02)
        time.sleep(0.15)
        with self._lock:
            pass

    # ------------------------------------------------------------- reading
    def records(self, limit: int = READ_LINES) -> list[dict[str, Any]]:
        if self.path is None or not self.path.is_file():
            return []
        try:
            lines = self.path.read_text("utf-8", errors="replace").splitlines()[-limit:]
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and "kind" in rec and "ms" in rec:
                out.append(rec)
        return out

    def stats(self, since: float | None = None) -> dict[str, dict[str, float]]:
        """{kind: {"n", "p50", "p90"}} over the newest records (or those since a time)."""
        by_kind: dict[str, list[float]] = defaultdict(list)
        for rec in self.records():
            if since is not None and float(rec.get("t", 0)) < since:
                continue
            by_kind[str(rec["kind"])].append(float(rec["ms"]))
        return {k: {"n": float(len(v)), "p50": percentile(v, 0.5), "p90": percentile(v, 0.9)}
                for k, v in by_kind.items()}

    def slowest_line(self, since: float | None = None, min_n: int = 3) -> str:
        """"slowest action: type p90 410 ms (p50 120 ms, n=18)" - or '' when there is nothing to say."""
        rows = [(k, s) for k, s in self.stats(since).items() if s["n"] >= min_n and k != "turn"]
        if not rows:
            return ""
        kind, s = max(rows, key=lambda r: r[1]["p90"])
        return f"slowest action: {kind} p90 {s['p90']:.0f} ms (p50 {s['p50']:.0f} ms, n={int(s['n'])})"


_shared: TimingLog | None = None
_shared_lock = threading.Lock()


def shared(log_dir: str | None = None) -> TimingLog:
    """The log in the logs folder (``Path(log_dir)/timings.jsonl``, resolved like the session logs)."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = TimingLog(Path(log_dir or "logs").resolve() / "timings.jsonl")
        return _shared


def peek() -> TimingLog | None:
    """The log if one exists (never creates it)."""
    return _shared


def set_shared(store: TimingLog | None) -> None:
    global _shared
    with _shared_lock:
        _shared = store
