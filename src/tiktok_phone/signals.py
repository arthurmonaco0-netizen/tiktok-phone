"""Cheap per-frame signals on small grayscale frames (numpy only).

All functions take uint8 HxW arrays (the luma plane of the tiny stream) and
run in well under a millisecond at ~80x170.
"""
from __future__ import annotations

import numpy as np


def row_profile(img: np.ndarray, x0: float = 0.05, x1: float = 0.80) -> np.ndarray:
    """Mean of each row over the horizontal band [x0, x1) (fractions of width)."""
    w = img.shape[1]
    return img[:, int(w * x0): int(w * x1)].astype(np.float32).mean(axis=1)


def vshift(prev: np.ndarray, cur: np.ndarray, y0: float, y1: float,
           max_shift: int | None = None) -> tuple[int, float, float]:
    """Best vertical translation of `cur` relative to `prev` inside rows [y0,y1).

    Returns (shift, err_at_shift, err_at_zero). shift < 0 means content moved
    UP (next video coming from below). Uses row-mean profiles, so it is robust
    to in-video motion and cheap.
    """
    h = prev.shape[0]
    a0, a1 = int(h * y0), int(h * y1)
    pa = row_profile(prev)[a0:a1]
    pb = row_profile(cur)[a0:a1]
    n = len(pa)
    if max_shift is None:
        max_shift = n // 2
    best, best_err = 0, float("inf")
    err0 = float(np.abs(pa - pb).mean())
    for s in range(-max_shift, max_shift + 1):
        if s >= 0:
            a, b = pa[: n - s], pb[s:]
        else:
            a, b = pa[-s:], pb[: n + s]
        if len(a) < n // 3:
            continue
        e = float(np.abs(a - b).mean())
        if e < best_err:
            best, best_err = s, e
    return best, best_err, err0


def mad(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference."""
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def dhash(img: np.ndarray, size: int = 8) -> int:
    """Difference hash (size*size bits) of a grayscale image."""
    small = resize_area(img, size + 1, size)
    bits = small[:, 1:] > small[:, :-1]
    v = 0
    for b in bits.flatten():
        v = (v << 1) | int(b)
    return v


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def resize_area(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Area-average resize to (h, w) with numpy (no cv2 dependency)."""
    H, W = img.shape[:2]
    ys = np.linspace(0, H, h + 1).astype(int)
    xs = np.linspace(0, W, w + 1).astype(int)
    f = img.astype(np.float32)
    # integral image for O(1) box sums
    ii = np.pad(f, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    y0, y1 = ys[:-1], np.maximum(ys[1:], ys[:-1] + 1)
    x0, x1 = xs[:-1], np.maximum(xs[1:], xs[:-1] + 1)
    s = (ii[y1][:, x1] - ii[y0][:, x1] - ii[y1][:, x0] + ii[y0][:, x0])
    area = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return s / area


def thumb(img: np.ndarray, w: int = 16, h: int = 32) -> np.ndarray:
    """Normalized small thumbnail (zero mean, unit std) for NCC matching."""
    t = resize_area(img, w, h).astype(np.float32)
    t -= t.mean()
    sd = t.std()
    return t / sd if sd > 1e-3 else t


def ncc_dist(a: np.ndarray, b: np.ndarray) -> float:
    """1 - normalized cross-correlation of two normalized thumbs (0 = identical)."""
    return float(1.0 - (a * b).mean())
