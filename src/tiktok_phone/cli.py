"""tiktok-phone command line (what Claude Code calls)."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("PHONE_HARNESS_TELEMETRY", "0")

from .models import HOME


def _port(a):
    return a.port or int(os.environ.get("TIKTOK_PHONE_PORT", "8765"))


def _req(port, method, path, body=None, timeout=10):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read())


def _daemon_up(port) -> bool:
    try:
        return _req(port, "GET", "/health", timeout=1).get("ok", False)
    except Exception:
        return False


def _ensure_daemon(port):
    if _daemon_up(port):
        return
    log = HOME / "daemon.log"
    HOME.mkdir(parents=True, exist_ok=True)
    subprocess.Popen([sys.executable, "-m", "tiktok_phone.cli", "--port", str(port), "serve"],
                     stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(50):
        if _daemon_up(port):
            return
        time.sleep(0.2)
    raise SystemExit(f"daemon did not start, see {log}")


def _print(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _latest_session() -> Path | None:
    d = HOME / "sessions"
    if not d.exists():
        return None
    s = sorted(p for p in d.iterdir() if (p / "events.jsonl").exists())
    return s[-1] if s else None


# ------------------------------------------------------------------ commands
def cmd_doctor(a):
    from .doctor import run
    ok = run()
    raise SystemExit(0 if ok else 1)


def cmd_models(a):
    from . import models
    if a.action == "fetch":
        models.fetch(a.variant)
    else:
        print(json.dumps({"dir": str(models.MODELS), "clip_" + a.variant: models.have_clip(a.variant)}))


def cmd_run(a):
    """Foreground session (blocks). Prints the events file path first."""
    from .config import load_profile
    from .engine import Engine
    prof = load_profile(a.profile)
    eng = Engine(prof, duration_min=a.duration, observe=a.observe or None)
    signal.signal(signal.SIGTERM, lambda *_: eng.stop())
    signal.signal(signal.SIGINT, lambda *_: eng.stop())
    print(json.dumps({"session": eng.id, "events": str(eng.dir / "events.jsonl")}), flush=True)
    eng.run()
    print(json.dumps({"stopped": eng.id, "stats": eng.stats}), flush=True)


def cmd_serve(a):
    from .daemon import serve
    serve(_port(a))


def cmd_start(a):
    port = _port(a)
    _ensure_daemon(port)
    body = {"profile": str(Path(a.profile).resolve()), "duration_min": a.duration,
            "observe": a.observe}
    _print(_req(port, "POST", "/start", body, timeout=30))


def cmd_stop(a):
    port = _port(a)
    if not _daemon_up(port):
        _print({"ok": True, "running": False})
        return
    _print(_req(port, "POST", "/stop", {}, timeout=20))
    if a.shutdown:
        st = json.loads((HOME / "daemon.json").read_text()) if (HOME / "daemon.json").exists() else {}
        if st.get("pid"):
            os.kill(st["pid"], signal.SIGTERM)


def cmd_status(a):
    port = _port(a)
    if not _daemon_up(port):
        s = _latest_session()
        out = {"running": False, "last_session": str(s) if s else None}
        if s:
            evs = [json.loads(l) for l in open(s / "events.jsonl") if l.strip()]
            end = [e for e in evs if e["type"] in ("session.stopped", "session.error")]
            out["last_event"] = end[-1] if end else evs[-1] if evs else None
        _print(out)
        return
    _print(_req(port, "GET", "/status"))


def cmd_events(a):
    """Print events (JSON lines) of a session; --follow keeps streaming."""
    path = Path(a.file) if a.file else None
    if path is None:
        s = Path(a.session) if a.session else _latest_session()
        if s is None:
            raise SystemExit("no session yet")
        if not s.is_absolute() and not s.exists():
            s = HOME / "sessions" / s
        path = s / "events.jsonl"
    types = [t for t in (a.types or "").split(",") if t]
    with open(path) as fh:
        if a.follow and not a.all:
            fh.seek(0, 2)
        while True:
            line = fh.readline()
            if not line:
                if not a.follow:
                    return
                time.sleep(0.1)
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if types and not any(ev["type"].startswith(t) for t in types):
                continue
            if a.compact:
                ev = {k: v for k, v in ev.items() if k not in ("v", "session", "layout", "window", "text")}
            print(json.dumps(ev, ensure_ascii=False), flush=True)
            if a.follow and ev["type"] in ("session.stopped", "session.error"):
                return


def cmd_bench(a):
    from .bench import report
    sessions = [Path(s) for s in a.sessions] or [p for p in [_latest_session()] if p]
    out = report(sessions, labels=Path(a.labels) if a.labels else None)
    print(out["markdown"])
    if a.out:
        Path(a.out).write_text(out["markdown"])
        Path(a.out).with_suffix(".json").write_text(json.dumps(out["data"], indent=2, default=str))


def cmd_calibrate(a):
    """Fire N next-video gestures and report how many really advanced."""
    from .calibrate import calibrate_gesture
    _print(calibrate_gesture(a.n, a.method, a.duration_ms))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tiktok-phone",
                                 description="Low-latency TikTok navigation via iPhone Mirroring")
    ap.add_argument("--port", type=int, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="check permissions, window, TikTok screen, models").set_defaults(f=cmd_doctor)
    m = sub.add_parser("models", help="download / check local models")
    m.add_argument("action", choices=["fetch", "check"])
    m.add_argument("--variant", default="s2", choices=["s0", "s1", "s2", "blt"])
    m.set_defaults(f=cmd_models)

    for name, fn, h in (("run", cmd_run, "run a session in the foreground"),
                        ("start", cmd_start, "start a session in the background daemon")):
        p = sub.add_parser(name, help=h)
        p.add_argument("--profile", "-p", required=True)
        p.add_argument("--duration", "-d", type=float, default=None, help="minutes")
        p.add_argument("--observe", action="store_true",
                       help="benchmark mode: let watched videos loop to measure end prediction")
        p.set_defaults(f=fn)

    p = sub.add_parser("stop", help="stop the running session")
    p.add_argument("--shutdown", action="store_true", help="also stop the daemon")
    p.set_defaults(f=cmd_stop)
    sub.add_parser("status", help="state of the running session").set_defaults(f=cmd_status)
    p = sub.add_parser("serve", help="run the daemon in the foreground")
    p.set_defaults(f=cmd_serve)

    p = sub.add_parser("events", help="print/follow session events (JSON lines)")
    p.add_argument("--session", "-s")
    p.add_argument("--file")
    p.add_argument("--follow", "-f", action="store_true")
    p.add_argument("--all", action="store_true", help="with --follow, start from the beginning")
    p.add_argument("--types", "-t", help="comma-separated prefixes, e.g. alert,stats,session")
    p.add_argument("--compact", action="store_true")
    p.set_defaults(f=cmd_events)

    p = sub.add_parser("bench", help="benchmark report from session logs")
    p.add_argument("sessions", nargs="*")
    p.add_argument("--labels", help="CSV video,in_niche (1/0) for classification precision")
    p.add_argument("--out", help="write markdown (+ .json) here")
    p.set_defaults(f=cmd_bench)

    p = sub.add_parser("calibrate", help="test the swipe gesture N times")
    p.add_argument("-n", type=int, default=10)
    p.add_argument("--method", default="trackpad")
    p.add_argument("--duration-ms", type=float, default=64)
    p.set_defaults(f=cmd_calibrate)

    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
