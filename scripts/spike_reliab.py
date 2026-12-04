"""Fire N next-video gestures; save the settled frame after each for review."""
import os, sys, time
os.environ.setdefault("DO_NOT_TRACK", "1")
import numpy as np
from PIL import Image
from phone_harness import mirror
from tiktok_phone.capture import WindowStream, StreamSpec, window_size_px
from tiktok_phone.gestures import Swiper
from tiktok_phone.signals import vshift
n = int(sys.argv[1]); kw = {}
for a in sys.argv[2:]:
    k, v = a.split("="); kw[k] = float(v)
win = mirror.find_window(on_screen=False)
gap = kw.pop("gap", 0.5); sw = Swiper("trackpad", **kw).arm()
tiny = WindowStream(win["id"], StreamSpec(*window_size_px(win, 0.25), fps=60, ring=900), name="tiny").start()
col = WindowStream(win["id"], StreamSpec(*window_size_px(win, 0.5), fps=5, color=True), name="col").start()
time.sleep(0.6)
thumbs = [col.latest().img[..., [2,1,0]]]
for t in range(n):
    if not sw.is_armed(): sw.arm()
    before = tiny.latest()
    t0 = sw.next()
    time.sleep(0.9)
    frs = [f for f in tiny.frames if f.display_ms >= t0 - 20]
    prev = before.img; first = None; last = None; tot = 0
    for f in frs:
        sh, e, e0 = vshift(prev, f.img, 0.08, 0.90, max_shift=90)
        if sh != 0 and e < 0.6 * e0 and e0 > 2:
            tot += sh; last = f.display_ms - t0
            if first is None: first = f.display_ms - t0
        prev = f.img
    sw.wait_idle()
    time.sleep(0.3)
    thumbs.append(col.latest().img[..., [2,1,0]])
    print(f"#{t}: first_motion={first and round(first)}ms last_motion={last and round(last)}ms shift={tot}")
    time.sleep(gap)
tiny.stop(); col.stop()
Image.fromarray(np.hstack(thumbs)).save("/private/tmp/claude-501/s/511911024663/scratchpad/rel.png")
