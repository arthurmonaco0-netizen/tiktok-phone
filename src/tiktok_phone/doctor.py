"""Pre-flight checks. Prints one line per check, returns True if all pass."""
from __future__ import annotations

import time


def _line(ok, name, detail=""):
    print(f"{'OK ' if ok else 'FAIL'}  {name}{(' - ' + detail) if detail else ''}")
    return ok


def run() -> bool:
    import Quartz
    import ApplicationServices as AS
    from phone_harness import mirror
    from .models import have_clip
    oks = []
    oks.append(_line(bool(Quartz.CGPreflightScreenCaptureAccess()), "Screen Recording permission",
                     "System Settings > Privacy & Security > Screen Recording (restart the app after)"))
    oks.append(_line(bool(AS.AXIsProcessTrusted()), "Accessibility permission",
                     "System Settings > Privacy & Security > Accessibility"))
    win = mirror.find_window(on_screen=False)
    oks.append(_line(win is not None, "iPhone Mirroring window", str(win) if win else "open iPhone Mirroring"))
    if win is None:
        return False
    texts = [t for r, t in mirror.window_ax_content() if r == "AXStaticText" and t]
    oks.append(_line(not texts, "mirroring session live", "; ".join(texts[:2]) if texts else ""))
    from .capture import WindowStream, StreamSpec, window_size_px
    from .layout import calibrate
    with WindowStream(win["id"], StreamSpec(*window_size_px(win, 1.0), fps=8, color=True)) as s:
        time.sleep(1.0)
        frames = [f.img for f in list(s.frames)[-4:]]
    oks.append(_line(bool(frames) and frames[-1][..., :3].mean() > 3, "frames captured (not black)"))
    L = calibrate(frames, win) if frames else None
    oks.append(_line(L is not None, "TikTok For You screen recognised",
                     "" if L else "open TikTok > Para você in iPhone Mirroring"))
    _line(have_clip("s2"), "MobileCLIP models (optional, visual niche)",
          "" if have_clip("s2") else "run: tiktok-phone models fetch")
    from .gestures import sender_device_id
    _line(sender_device_id() is not None, "HID sender device for swipes")
    return all(oks)
