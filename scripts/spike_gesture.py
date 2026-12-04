"""Spike: fire one gesture and measure motion in the tiny stream."""
import os, sys, time
os.environ.setdefault("DO_NOT_TRACK", "1")
import numpy as np
from PIL import Image
from phone_harness import mirror
from tiktok_phone.capture import WindowStream, StreamSpec, window_size_px, now_ms
from tiktok_phone.gestures import Swiper
from tiktok_phone.signals import vshift, mad

method = sys.argv[1]; sign = int(sys.argv[2]); trials = int(sys.argv[3]) if len(sys.argv) > 3 else 1
kw = {}
for a in sys.argv[4:]:
    k, v = a.split("="); kw[k] = float(v) if "." in v else int(v)
win = mirror.find_window(on_screen=False)
sw = Swiper(method, sign=sign, **kw).arm()
s = WindowStream(win["id"], StreamSpec(*window_size_px(win, 0.25), fps=60, ring=600), name="tiny").start()
time.sleep(0.8)
res = []
for t in range(trials):
    before = s.latest()
    t0 = sw.next()
    time.sleep(1.4); sw.wait_idle()
    frs = [f for f in s.frames if f.display_ms >= t0 - 50]
    first_motion = None; total = 0; settle = None; prev = before.img
    for f in frs:
        sh, e, e0 = vshift(prev, f.img, 0.08, 0.90, max_shift=90)
        moving = sh != 0 and e < 0.6 * e0 and e0 > 2
        if moving:
            total += sh
            if first_motion is None: first_motion = f.display_ms - t0
            settle = f.display_ms - t0
        prev = f.img
    end = frs[-1].img
    changed = mad(before.img, end)
    res.append((first_motion, settle, total, changed))
    print(f"{method} sign={sign} trial={t}: first_motion={first_motion} ms settle={settle} ms total_shift={total}px changed_mad={changed:.1f} frames={len(frs)}")
    strip = [before.img] + [min(frs, key=lambda f: abs(f.display_ms - t0 - d)).img for d in (50, 120, 200, 300, 450, 700, 1300)]
    Image.fromarray(np.hstack(strip)).resize((sum(i.shape[1] for i in strip)*2, strip[0].shape[0]*2)).save(
        f"/private/tmp/claude-501/s/511911024663/scratchpad/g_{method}_{sign}_{t}.png")
    time.sleep(0.8)
s.stop()
