"""Live terminal summary for a batch evaluation.

The upper terminal region remains a normal scrolling log.  ANSI scroll margins
reserve the bottom rows for a compact metric table.  Redirected output falls
back to one plain summary line per completed trajectory.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import threading
import time
from typing import Any


SEGMENTS = ("full", "grasp", "place")
PREFERRED_METRICS = ("sr", "ne", "osr", "spl", "ndtw", "irr_pick")


class LiveEvalDashboard:
    def __init__(self, *, enabled: bool = True, expected_passes: int = 1) -> None:
        self.enabled = enabled
        self.expected_passes = max(int(expected_passes), 1)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._tty: Any | None = None
        self._terminal_size: tuple[int, int] | None = None
        self._reserved_rows = 0
        self._started_at = time.monotonic()
        self._metric_names: list[str] = ["sr"]
        self._items: dict[str, list[dict[str, Any]]] = {segment: [] for segment in SEGMENTS}
        self._planned = 0
        self._current = "waiting"
        self._run_id = ""
        self._segment = "full"
        if enabled and sys.stdout.isatty() and os.environ.get("TERM", "") not in {"", "dumb"}:
            try:
                self._tty = open("/dev/tty", "w", encoding="utf-8", buffering=1)
            except OSError:
                self._tty = None

    def register_run(self, run_id: str, segment: str, count: int, metric_names: list[str]) -> None:
        with self._lock:
            if self._planned == 0:
                self._planned = count * self.expected_passes
            self._run_id = run_id
            self._segment = segment
            self._current = "preparing scene"
            for name in metric_names:
                if name not in self._metric_names:
                    self._metric_names.append(name)
            if self._tty is not None and self._thread is None:
                self._thread = threading.Thread(target=self._refresh_loop, daemon=True)
                self._thread.start()
            self._render()

    def set_current(self, evaluation_id: str) -> None:
        with self._lock:
            self._current = evaluation_id
            self._render()

    def record(self, item: dict[str, Any], segment: str) -> None:
        with self._lock:
            self._items[segment].append(item)
            for name in dict(item.get("metrics", {})):
                if name not in self._metric_names:
                    self._metric_names.append(name)
            self._render()
            if self.enabled and (self._tty is None or self._reserved_rows == 0):
                print(self._plain_summary(), flush=True)

    def _refresh_loop(self) -> None:
        while not self._stop.wait(1.0):
            with self._lock:
                self._render()

    def _all_items(self) -> list[dict[str, Any]]:
        return [item for segment in SEGMENTS for item in self._items[segment]]

    @staticmethod
    def _metric_cell(items: list[dict[str, Any]], name: str) -> str:
        values = []
        for item in items:
            raw = dict(item.get("metrics", {})).get(name)
            if raw is None and name == "sr" and int(item.get("returncode", 0)) != 0:
                raw = 0.0
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.append(value)
        if not values:
            return "—"
        mean = sum(values) / len(values)
        if name == "sr":
            return f"{mean * 100:.1f}% ({round(sum(values))}/{len(values)})"
        return f"{mean:.3f} (n={len(values)})"

    def _plain_summary(self) -> str:
        items = self._all_items()
        fields = [f"[{self._segment} {len(items)}/{self._planned}]", f"current={self._current}"]
        for segment in ("all", *SEGMENTS):
            rows = items if segment == "all" else self._items[segment]
            fields.append(f"sr_{segment}={self._metric_cell(rows, 'sr')}")
        for name in self._metric_names:
            if name != "sr":
                fields.append(f"{name}={self._metric_cell(items, name)}")
                for segment in SEGMENTS:
                    if self._items[segment]:
                        fields.append(f"{segment}.{name}={self._metric_cell(self._items[segment], name)}")
        return " ".join(fields)

    def _lines(self, width: int, height: int) -> list[str]:
        items = self._all_items()
        elapsed = int(time.monotonic() - self._started_at)
        current = self._current
        lines = [
            f"BENCHMARK {len(items)}/{self._planned}  phase={self._segment}  elapsed={elapsed // 60:02d}:{elapsed % 60:02d}  current={current}",
            f"run={self._run_id}  nonzero_rc={sum(int(item.get('returncode', 0) != 0) for item in items)}",
        ]
        cell_width = max(12, (width - 12) // 4)
        lines.append(f"{'metric':<10}" + "".join(f"{label[:cell_width - 1]:<{cell_width}}" for label in ("all units", "full", "grasp", "place")))
        ordered = [name for name in PREFERRED_METRICS if name in self._metric_names]
        ordered.extend(name for name in self._metric_names if name not in ordered)
        metric_lines = []
        for name in ordered:
            values = [self._metric_cell(items, name)]
            values.extend(self._metric_cell(self._items[segment], name) for segment in SEGMENTS)
            metric_lines.append(f"{name[:9]:<10}" + "".join(f"{value[:cell_width - 1]:<{cell_width}}" for value in values))
        capacity = max(1, height - 5)
        if len(metric_lines) > capacity:
            page_count = math.ceil(len(metric_lines) / capacity)
            page = int(time.monotonic() // 4) % page_count
            metric_lines = metric_lines[page * capacity:(page + 1) * capacity]
            lines.append(f"metrics page {page + 1}/{page_count}")
        lines.extend(metric_lines)
        lines.append("SR(all units) pools evaluated segments; full/grasp/place columns stay separate.")
        return [line[:width - 1] for line in lines]

    def _render(self) -> None:
        if self._tty is None or self._planned == 0:
            return
        size = shutil.get_terminal_size(fallback=(100, 30))
        width, height = size.columns, size.lines
        if width < 62 or height < 15:
            if self._reserved_rows:
                self._tty.write("\x1b[r")
                self._tty.flush()
                self._reserved_rows = 0
                self._terminal_size = None
            return
        desired = min(height - 4, max(7, len(self._metric_names) + 5))
        scroll_bottom = height - desired
        if self._terminal_size != (width, height) or self._reserved_rows != desired:
            prefix = f"\x1b[r\x1b[1;{scroll_bottom}r\x1b[{scroll_bottom};1H\x1b7"
            self._terminal_size = (width, height)
            self._reserved_rows = desired
        else:
            prefix = "\x1b7"
        lines = self._lines(width, desired)
        output = [prefix]
        for index in range(desired):
            content = lines[index] if index < len(lines) else ""
            output.append(f"\x1b[{scroll_bottom + index + 1};1H\x1b[2K{content}")
        output.append("\x1b8")
        try:
            self._tty.write("".join(output))
            self._tty.flush()
        except OSError:
            self._tty = None

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            if self._tty is not None:
                try:
                    width, height = self._terminal_size or (100, 30)
                    output = ["\x1b[r"]
                    for row in range(height - self._reserved_rows + 1, height + 1):
                        output.append(f"\x1b[{row};1H\x1b[2K")
                    output.append(f"\x1b[{height};1H\n")
                    self._tty.write("".join(output))
                    self._tty.flush()
                finally:
                    self._tty.close()
                    self._tty = None
            if self.enabled and self._planned:
                print(self._plain_summary(), flush=True)
