"""Where things are on the TikTok For You screen inside the mirroring window.

Everything is expressed in *window points* (the coordinate space of
`mirror.find_window()` and of SCStream `sourceRect`) so it does not depend on
the capture scale. Calibrated from color frames at the start of a session.

Facts measured on iPhone Mirroring (window 315x694 pt, macOS 27.2):
- the bottom tab bar is opaque black and starts right under the progress bar;
- the progress bar is a ~3 pt line just above the tab bar, spanning
  x ~17..296 pt; its unplayed track is a semi-transparent white, the played
  part is brighter, and a static white segment (x ~18..73) sits on its left.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


DEFAULT_X0, DEFAULT_X1 = 0.0510, 0.9492   # measured track extents (fraction of width)


@dataclass
class Layout:
    win_w: float
    win_h: float
    nav_top: float          # first row of the black tab bar (pt)
    bar_y: float            # centre row of the progress bar (pt)
    bar_x0: float           # track start (pt)
    bar_x1: float           # track end (pt)
    video_top: float        # below the top tabs ("Para você")
    caption_top: float      # caption/handle block starts here (approx.)
    rail_x: float           # right action rail starts here

    def to_dict(self):
        return asdict(self)

    # ---- regions as fractions (x0, y0, x1, y1) of the window
    def video_box(self):
        return (0.03, self.video_top / self.win_h, self.rail_x / self.win_w,
                self.caption_top / self.win_h)

    def caption_box(self):
        return (0.0, self.caption_top / self.win_h, self.rail_x / self.win_w,
                (self.bar_y - 3) / self.win_h)

    def bar_rect(self, pad_above=5.0, pad_below=3.0):
        """(x, y, w, h) in window points for an SCStream sourceRect.

        Integer points: SCK rounds fractional source rects and then rescales,
        which silently squeezes the strip horizontally.
        """
        import math
        y = math.floor(self.bar_y - pad_above)
        return (0.0, float(y), float(round(self.win_w)), float(round(pad_above + pad_below)))


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return img[..., :3].astype(np.float32).mean(-1)
    return img.astype(np.float32)


def find_nav_top(g: np.ndarray) -> int | None:
    """First row of the opaque tab bar whose top edge carries the progress line."""
    H, W = g.shape
    x0, x1 = int(W * 0.06), int(W * 0.94)
    for y in range(int(H * 0.80), int(H * 0.97)):
        if (g[y:y + 6, x0:x1] < 14).mean() < 0.85:
            continue
        above = g[max(y - 5, 0):y, x0:x1]
        # the progress line: a row right above where (almost) every column is lit
        lit = (above >= 38).mean(axis=1)
        if lit.size and lit.max() > 0.85:
            return y
    # no progress bar on this post (ads, photos, shop): the tab bar is still
    # the opaque black band at the bottom -- walk up from inside it
    y = next((yy for yy in range(int(H * 0.89), int(H * 0.93))
              if (g[yy, x0:x1] < 14).mean() > 0.9), None)
    if y is None:
        return None
    while y > H * 0.82 and (g[y - 1, x0:x1] < 14).mean() > 0.85:
        y -= 1
    return y if y > H * 0.82 else None


def calibrate(frames: list[np.ndarray], win: dict) -> Layout | None:
    """Calibrate from a few color (or gray) frames of the full window."""
    tops, bars, xs0, xs1 = [], [], [], []
    for img in frames:
        g = _gray(img)
        H, W = g.shape
        sy, sx = win["h"] / H, win["w"] / W
        top = find_nav_top(g)
        if top is None:
            continue
        by = top - int(round(3.0 / sy))      # the bar line sits ~2.5 pt above the tab bar
        lit = np.where(g[by] >= 38)[0]
        if lit.size < W * 0.5:
            continue
        # contiguous run containing the centre
        runs = np.split(lit, np.where(np.diff(lit) > 2)[0] + 1)
        run = max(runs, key=len)
        bg = float(np.median(g[by - 4]))
        if bg > 70 or run[0] < W * 0.02 or run[-1] > W * 0.98:
            # bright video behind the bar: extents unreadable on this frame
            run = None
        tops.append(top * sy)
        bars.append((by + 0.5) * sy)
        if run is not None:
            xs0.append(run[0] * sx)
            xs1.append((run[-1] + 1) * sx)
    if not tops:
        return None
    med = lambda v: float(np.median(v))
    w, h = float(win["w"]), float(win["h"])
    return Layout(win_w=w, win_h=h, nav_top=med(tops), bar_y=med(bars),
                  # the track extents are fixed by TikTok's layout; measuring
                  # them per frame is less accurate than the constants
                  bar_x0=w * DEFAULT_X0, bar_x1=w * DEFAULT_X1,
                  video_top=h * 0.17, caption_top=med(tops) - h * 0.19,
                  rail_x=w * 0.82)
