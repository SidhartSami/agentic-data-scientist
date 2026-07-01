"""Thread-safe event queue for streaming agent progress to the Streamlit UI."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class LogEvent:
    timestamp: float
    event_type: str  # "step" | "tool_call" | "tool_result" | "info" | "error" | "done"
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def now(cls, event_type: str, message: str, **data: Any) -> "LogEvent":
        return cls(timestamp=time.time(), event_type=event_type, message=message, data=data)


class RunLog:
    def __init__(self) -> None:
        self._events: queue.Queue[LogEvent] = queue.Queue()
        self._lock = threading.Lock()
        self._finished = threading.Event()
        self._error: str | None = None
        self._start_ts: float = time.time()

    def push(self, event_type: str, message: str, **data: Any) -> LogEvent:
        ev = LogEvent.now(event_type, message, **data)
        self._events.put(ev)
        return ev

    def info(self, message: str, **data: Any) -> None:
        self.push("info", message, **data)

    def step(self, message: str, **data: Any) -> None:
        self.push("step", message, **data)

    def tool_call(self, tool: str, input_preview: str, **data: Any) -> None:
        self.push("tool_call", f"🔧 {tool}: {input_preview}", tool=tool, **data)

    def tool_result(self, tool: str, output_preview: str, **data: Any) -> None:
        self.push("tool_result", f"↳ {output_preview}", tool=tool, **data)

    def error(self, message: str, **data: Any) -> None:
        self.push("error", f"❌ {message}", **data)

    def finish(self, error: str | None = None) -> None:
        with self._lock:
            self._error = error
            self._finished.set()
        self.push("done", "✅ done" if error is None else f"❌ {error}", error=error or "")

    @property
    def is_finished(self) -> bool:
        return self._finished.is_set()

    @property
    def error_message(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def elapsed(self) -> float:
        return time.time() - self._start_ts

    def snapshot(self) -> list[LogEvent]:
        out: list[LogEvent] = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except queue.Empty:
                break
        return out

    def stream(self) -> Iterator[LogEvent]:
        while True:
            ev = self._events.get()
            yield ev
            if ev.event_type == "done":
                return
