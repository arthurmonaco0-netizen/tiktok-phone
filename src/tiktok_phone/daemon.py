"""Local control API: one engine at a time, HTTP on 127.0.0.1.

    POST /start   {"profile": "path.yaml" | {...}, "duration_min": 30, "observe": false}
    POST /stop
    GET  /status
    GET  /events?types=video.,alert   (Server-Sent Events, live)
    GET  /health

Events are also appended to ~/.tiktok-phone/sessions/<id>/events.jsonl so
Claude Code can follow them with `tail -f` / Monitor.
"""
from __future__ import annotations

import json
import os
import queue
import threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

from .config import load_profile
from .models import HOME

DEFAULT_PORT = int(os.environ.get("TIKTOK_PHONE_PORT", "8765"))
STATE = HOME / "daemon.json"


class Controller:
    def __init__(self):
        self.engine = None
        self.thread = None
        self.error = None
        self.lock = threading.Lock()

    def start(self, body: dict) -> dict:
        from .engine import Engine
        with self.lock:
            if self.engine is not None and self.thread and self.thread.is_alive():
                return {"ok": False, "error": "a session is already running",
                        "session": self.engine.id}
            prof = load_profile(body["profile"])
            eng = Engine(prof, duration_min=body.get("duration_min"), observe=body.get("observe"))
            self.engine, self.error = eng, None

            def run():
                try:
                    eng.run()
                except Exception as e:
                    self.error = str(e)
                finally:
                    # one session per daemon: exiting releases every
                    # ScreenCaptureKit resource (a lingering process was seen
                    # blocking new captures by other processes)
                    def bye():
                        import time as _t
                        _t.sleep(2.0)
                        STATE.unlink(missing_ok=True)
                        os._exit(0)
                    threading.Thread(target=bye, daemon=True).start()
            self.thread = threading.Thread(target=run, daemon=True)
            self.thread.start()
            return {"ok": True, "session": eng.id, "events": str(eng.dir / "events.jsonl")}

    def stop(self) -> dict:
        if self.engine is None:
            return {"ok": True, "running": False}
        self.engine.stop()
        if self.thread:
            self.thread.join(10)
        return {"ok": True, "session": self.engine.id, "stats": self.engine.stats}

    def status(self) -> dict:
        e = self.engine
        running = bool(e and self.thread and self.thread.is_alive())
        out = {"running": running, "error": self.error}
        if e:
            out.update(session=e.id, state=e.state, stats=e.stats,
                       video=e.video.idx if e.video else None,
                       events=str(e.dir / "events.jsonl"))
        return out


CTL = Controller()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/status":
            return self._json(200, CTL.status())
        if u.path == "/health":
            return self._json(200, {"ok": True})
        if u.path == "/events":
            types = [t for t in parse_qs(u.query).get("types", [""])[0].split(",") if t]
            e = CTL.engine
            if e is None:
                return self._json(404, {"error": "no session"})
            q = e.bus.subscribe()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                while True:
                    try:
                        ev = q.get(timeout=15)
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    if types and not any(ev["type"].startswith(t) for t in types):
                        continue
                    self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n".encode())
                    self.wfile.flush()
                    if ev["type"] == "session.stopped":
                        break
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                e.bus.unsubscribe(q)
            return
        self._json(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        u = urlparse(self.path)
        try:
            if u.path == "/start":
                return self._json(200, CTL.start(body))
            if u.path == "/stop":
                return self._json(200, CTL.stop())
        except Exception as e:
            return self._json(400, {"ok": False, "error": str(e)})
        self._json(404, {"error": "not found"})


def serve(port: int = DEFAULT_PORT):
    HOME.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    STATE.write_text(json.dumps({"pid": os.getpid(), "port": port}))
    try:
        srv.serve_forever()
    finally:
        CTL.stop()
        STATE.unlink(missing_ok=True)
