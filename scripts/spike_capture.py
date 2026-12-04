"""Spike: measure SCStream latency/fps on the iPhone Mirroring window."""
import os, sys, time, statistics as st
os.environ.setdefault("DO_NOT_TRACK", "1")
from phone_harness import mirror
from tiktok_phone.capture import WindowStream, StreamSpec, window_size_px
import numpy as np

secs = float(sys.argv[1]) if len(sys.argv) > 1 else 5
win = mirror.find_window(on_screen=False)
print("window", win)
tiny = WindowStream(win["id"], StreamSpec(*window_size_px(win, 0.25), fps=60), name="tiny")
color = WindowStream(win["id"], StreamSpec(*window_size_px(win, 1.15), fps=10, color=True), name="color")
t0 = time.perf_counter(); cpu0 = time.process_time()
with tiny, color:
    time.sleep(secs)
cpu = (time.process_time() - cpu0) / (time.perf_counter() - t0) * 100
for s in (tiny, color):
    fr = list(s.frames)
    lags = [f.lag_ms for f in fr]
    dur = (fr[-1].display_ms - fr[0].display_ms) / 1000 if len(fr) > 1 else 1
    print(f"{s.name}: frames={s.seq} idle={s.idle_count} fps={len(fr)/max(dur,1e-3):.1f} "
          f"shape={fr[-1].img.shape if fr else None} mean={fr[-1].img.mean() if fr else 0:.1f} "
          f"lag p50={st.median(lags) if lags else 0:.1f} p95={np.percentile(lags,95) if lags else 0:.1f} ms errors={s.errors[:2]}")
print(f"cpu {cpu:.1f}%")
from PIL import Image
if color.frames:
    Image.fromarray(color.latest().img[..., [2,1,0]]).save("/private/tmp/claude-501/s/511911024663/scratchpad/color.png")
if tiny.frames:
    Image.fromarray(tiny.latest().img).save("/private/tmp/claude-501/s/511911024663/scratchpad/tiny.png")
