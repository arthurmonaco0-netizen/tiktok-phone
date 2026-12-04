"""Measure the next-video gesture: does every swipe really advance one video?"""
from __future__ import annotations

import time

import numpy as np
from phone_harness import mirror

from .capture import WindowStream, StreamSpec, window_size_px
from .gestures import Swiper
from .signals import vshift


def calibrate_gesture(n=10, method="trackpad", duration_ms=64.0) -> dict:
    win = mirror.find_window(on_screen=False)
    sw = Swiper(method, duration_ms=duration_ms, prime=False).arm()
    tiny = WindowStream(win["id"], StreamSpec(*window_size_px(win, 0.25), fps=60, ring=900)).start()
    time.sleep(0.6)
    lat, ok = [], 0
    try:
        for _ in range(n):
            if not sw.is_armed():
                sw.arm(force_activate=True)
            before = tiny.latest()
            t0 = sw.next()
            time.sleep(0.8)
            prev, first, total = before.img, None, 0
            for f in [f for f in tiny.frames if f.display_ms >= t0 - 20]:
                sh, e, e0 = vshift(prev, f.img, 0.08, 0.90, max_shift=90)
                if sh != 0 and e < 0.6 * e0 and e0 > 2:
                    total += sh
                    first = first if first is not None else f.display_ms - t0
                prev = f.img
            if first is not None:
                ok += 1
                lat.append(first)
            sw.wait_idle()
            time.sleep(0.4)
    finally:
        tiny.stop()
    return {"method": method, "n": n, "advanced": ok,
            "motion_latency_ms": {"p50": float(np.median(lat)) if lat else None,
                                  "p95": float(np.percentile(lat, 95)) if lat else None}}
