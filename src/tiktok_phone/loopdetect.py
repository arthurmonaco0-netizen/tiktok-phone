"""Visual loop detection: fallback when the progress bar can't be read.

A TikTok video restarts seamlessly, so "the frame looks like the first
frames again" is the signal. We keep a signature (normalized thumbnails of
the video area) of the first ~1.2 s after the video settles, and the typical
distance of mid-video frames to that signature. A loop is declared when a
frame matches the signature far better than any mid-video frame did, right
after a cut from the previous frame.
"""
from __future__ import annotations

import numpy as np

from .signals import thumb, ncc_dist


class LoopDetector:
    def __init__(self, box=(0.05, 0.18, 0.80, 0.70), sig_ms=1200.0, min_ms=2500.0,
                 abs_thresh=0.10, ratio=0.35):
        self.box = box
        self.sig_ms = sig_ms
        self.min_ms = min_ms
        self.abs_thresh = abs_thresh
        self.ratio = ratio
        self.reset(0.0)

    def reset(self, t0_ms: float):
        self.t0 = t0_ms
        self.sig: list[np.ndarray] = []
        self.mid: list[float] = []
        self.prev = None
        self.fired = False
        self.static = True

    def _thumb(self, img):
        H, W = img.shape[:2]
        x0, y0, x1, y1 = self.box
        return thumb(img[int(H * y0):int(H * y1), int(W * x0):int(W * x1)], 16, 24)

    def update(self, img: np.ndarray, t_ms: float) -> bool:
        if self.fired:
            return False
        th = self._thumb(img)
        el = t_ms - self.t0
        prev = self.prev
        self.prev = th
        if el <= self.sig_ms:
            if not self.sig or ncc_dist(th, self.sig[-1]) > 0.002:
                self.sig.append(th)
            return False
        if not self.sig:
            return False
        d = min(ncc_dist(th, s) for s in self.sig[:4])
        cut = prev is not None and ncc_dist(th, prev) > 3 * max(d, 0.01)
        if prev is not None and ncc_dist(th, prev) > 0.01:
            self.static = False
        if el < self.min_ms:
            self.mid.append(d)
            return False
        typical = float(np.median(self.mid)) if self.mid else 1.0
        if (not self.static and d < self.abs_thresh and d < self.ratio * typical and cut):
            self.fired = True
            return True
        self.mid.append(d)
        if len(self.mid) > 600:
            self.mid = self.mid[-600:]
        return False
