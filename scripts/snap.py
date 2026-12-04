import os, sys, time
os.environ.setdefault("DO_NOT_TRACK", "1")
from phone_harness import mirror
from tiktok_phone.capture import WindowStream, StreamSpec, window_size_px
from PIL import Image
win = mirror.find_window(on_screen=False)
out = sys.argv[1] if len(sys.argv) > 1 else "/private/tmp/claude-501/s/511911024663/scratchpad/snap.png"
with WindowStream(win["id"], StreamSpec(*window_size_px(win, 1.15), fps=10, color=True)) as s:
    fr = s.wait_frame(0, 2.0); time.sleep(0.3); fr = s.latest()
Image.fromarray(fr.img[..., [2,1,0]]).save(out); print(out, fr.img.shape, win)
