"""Real-time event stream: JSONL file + in-process subscribers (SSE)."""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

from .capture import now_ms

SCHEMA_VERSION = 1


class EventBus:
    def __init__(self, session_id: str, path: Path | None):
        self.session = session_id
        self.path = path
        self.seq = 0
        self._lock = threading.Lock()
        self._subs: list[queue.Queue] = []
        self._fh = open(path, "a", buffering=1) if path else None
        self.counts: dict[str, int] = {}

    def emit(self, type_: str, **data) -> dict:
        with self._lock:
            self.seq += 1
            ev = {"v": SCHEMA_VERSION, "seq": self.seq, "ts": round(time.time(), 3),
                  "mono_ms": round(now_ms(), 1), "session": self.session, "type": type_}
            ev.update(data)
            line = json.dumps(ev, ensure_ascii=False, default=_default)
            if self._fh:
                self._fh.write(line + "\n")
            self.counts[type_] = self.counts.get(type_, 0) + 1
            for q in list(self._subs):
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    pass
        return ev

    def subscribe(self, maxsize=1000) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=maxsize)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q):
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def close(self):
        if self._fh:
            self._fh.close()
            self._fh = None


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
    except Exception:
        pass
    return str(o)
