"""Record raw bar strips (+ color frames) across several videos for offline work.

Usage: record_dataset.py OUT.npz SECONDS [watch_s_per_video]
Each video is watched until it loops once (observed via the bar is NOT used
here -- we simply watch `watch_s` seconds, long enough to include a loop for
short videos), then we swipe.
"""
import os, sys, time
os.environ.setdefault("DO_NOT_TRACK", "1")
import numpy as np
from phone_harness import mirror
from tiktok_phone.capture import WindowStream, StreamSpec, window_size_px
from tiktok_phone.layout import calibrate
from tiktok_phone.gestures import Swiper
out, secs = sys.argv[1], float(sys.argv[2]); per = float(sys.argv[3]) if len(sys.argv) > 3 else 25
win = mirror.find_window(on_screen=False)
sw = Swiper("trackpad", duration_ms=64, prime=False).arm()
col = WindowStream(win["id"], StreamSpec(*window_size_px(win, 1.0), fps=2, color=True, ring=100000)).start()
time.sleep(1.5)
L = calibrate([f.img for f in list(col.frames)[-3:]], win)
rect = L.bar_rect()
bar = WindowStream(win["id"], StreamSpec(int(rect[2]*2)//2*2, int(rect[3]*2)//2*2, fps=30, ring=100000, source_rect=rect)).start()
swipes = []
t_end = time.monotonic() + secs; t_next = time.monotonic() + per
while time.monotonic() < t_end:
    time.sleep(0.05)
    if time.monotonic() >= t_next:
        if not sw.is_armed(): sw.arm()
        swipes.append(sw.next()); sw.wait_idle(); t_next = time.monotonic() + per
bar.stop(); col.stop()
bf, cf = list(bar.frames), list(col.frames)
np.savez(out, bar=np.stack([f.img for f in bf]), bar_t=np.array([f.display_ms for f in bf]),
         col=np.stack([f.img[..., :3] for f in cf]), col_t=np.array([f.display_ms for f in cf]),
         swipes=np.array(swipes), rect=np.array(rect), layout=np.array([L.bar_x0, L.bar_x1, L.bar_y, L.nav_top]))
print(len(bf), len(cf), len(swipes), rect)
