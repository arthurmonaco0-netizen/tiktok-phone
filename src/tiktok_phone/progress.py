"""Read TikTok's progress bar and predict the real end of the video.

The bar is a semi-transparent white line over the video. Its played part is
more opaque than the unplayed track, so per column we estimate the opacity
(alpha) of the line against the video row just above it and find the step
from "played" to "track". A static, fully white segment on the left of the
bar hides the first ~20 % of the progress; it is masked out.

`EndPredictor` fits progress vs. time while the video plays and fires when the
predicted end is closer than the gesture latency, so the swipe lands on the
real end instead of after the loop. A wrap (progress jumping from near 1 back
to near 0) is a definitive end if the prediction was missed.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class BarReading:
    t_ms: float
    head: float | None      # fraction 0..1 of the track, None if not visible
    white_end: float        # fraction hidden by the static white segment
    contrast: float         # played-vs-track alpha step (confidence)


class BarReader:
    """Turns a gray strip around the bar into a progress fraction.

    The strip must cover the full window width, `pad_above` points above the
    bar centre line and `pad_below` below, at `scale` px per point.
    """

    def __init__(self, x0_pt: float, x1_pt: float, win_w: float, scale: float,
                 pad_above: float = 5.0, min_step: float = 0.25, pad_below: float = 2.0,
                 hist: int = 9):
        self.x0_pt, self.x1_pt, self.win_w = x0_pt, x1_pt, win_w
        self.scale = scale
        self.pad_above = pad_above
        self.pad_below = pad_below
        self.min_step = min_step
        from collections import deque as _dq
        self._ends = _dq(maxlen=300)
        self._hist = _dq(maxlen=hist)

    def reset(self):
        """New video: forget the alpha history."""
        self._hist.clear()

    def _rows(self, g: np.ndarray, x0: int, x1: int):
        """(band_top, line_top, line_end) rows of the bar inside the strip.

        At 2 px/pt the bar has two parts sharing the same background: a
        semi-transparent band on top and a thin line under it. The line is
        much brighter than the band where the video has played and only a
        little brighter where it hasn't -- a contrast that does not depend on
        what the video shows behind the bar.
        """
        med = np.median(g[:, x0:x1], axis=1)
        d = np.diff(med)
        order = list(np.argsort(d)[::-1])
        r1 = order[0] + 1
        r2 = next((o + 1 for o in order[1:] if abs(o + 1 - r1) >= 2), None)
        if r2 is None:
            return None
        band_top, line_top = sorted((int(r1), int(r2)))
        line_end = min(line_top + max(1, int(round(self.scale))), g.shape[0])
        if line_top - band_top < 1:
            return None
        return band_top, line_top, line_end

    def read(self, strip: np.ndarray, t_ms: float) -> BarReading:
        g = strip.astype(np.float32)
        H, W = g.shape
        sx = W / self.win_w
        x0, x1 = int(round(self.x0_pt * sx)), int(round(self.x1_pt * sx))
        rows = self._rows(g, x0, x1) if self.scale >= 1.5 else None
        if rows is not None:
            b0, l0, l1 = rows
            band = g[b0:l0, x0:x1].mean(axis=0)
            line = g[l0:l1, x0:x1].mean(axis=0)
            alpha = np.clip((line - band) / (255.0 - band + 1.0), 0, 1)
            # played ~0.3-0.5, unplayed ~0.05-0.15: rescale so played ~1
            alpha = np.clip(alpha / 0.4, 0, 1)
            white_cols = (band >= 222) & (line >= 222)
            bar = np.maximum(band, line)
            # the track ends where the band stops being lighter than the video
            above = g[max(b0 - 2, 0):b0, x0:x1].mean(axis=0)
            lit = (band - above) > 6
            if lit.any():
                k = 8
                tail = np.convolve(lit.astype(np.float32), np.ones(k) / k, mode="same")
                ends = np.where(tail > 0.5)[0]
                if ends.size:
                    track_end = int(ends.max())
                    self._ends.append(track_end)
                    alpha[track_end + 1:] = alpha[max(track_end - 4, 0):track_end + 1].mean()
        else:
            # 1 px/pt fallback: opacity of the line against the row above it
            yc = int(round(self.pad_above * H / (self.pad_above + self.pad_below)))
            lo, hi = max(yc - 3, 1), min(yc + 3, H)
            r = lo + int(np.argmax(np.median(g[lo:hi, x0:x1], axis=1)))
            bar = g[max(r - 1, 0):r + 1, x0:x1].max(axis=0)
            bg_row = max(r - int(round(3.2 * H / (self.pad_above + self.pad_below))), 0)
            bg = np.minimum(g[bg_row, x0:x1], 250.0)
            alpha = np.clip((bar - bg) / (255.0 - bg + 1e-3), 0, 1)
            white_cols = (alpha > 0.9) | (bar >= 228)
        # the bar barely moves between frames while the video behind it does:
        # a median over the last few frames removes most background texture
        if self._hist and self._hist[-1].shape != alpha.shape:
            self._hist.clear()
        self._hist.append(alpha)
        if len(self._hist) >= 3:
            alpha = np.median(np.stack(self._hist), axis=0)
        n = alpha.size
        if rows is not None:
            # played part = the prefix that best separates "lit" from "unlit":
            # maximize sum(alpha - tau) over prefixes. Robust to texture inside
            # either part, unlike looking for a single sharp edge.
            span = int(self._span(n))
            a = alpha[:span]
            # Otsu-style split of the bar into a lit prefix and an unlit
            # suffix: maximize (mean_left - mean_right)^2 * h * (span - h).
            # Adapts to how bright the video behind the bar is.
            cs = np.cumsum(a)
            hs = np.arange(1, span)
            ml = cs[:-1] / hs
            mr = (cs[-1] - cs[:-1]) / (span - hs)
            score = (ml - mr) * np.abs(ml - mr) * hs * (span - hs)
            score[ml < mr] = -1
            h = int(hs[int(np.argmax(score))])
            lo = a[:h].mean()
            hi = a[h:].mean()
            conf = lo - hi
            if h <= 3 or span - h <= 3:
                # nothing played yet / no bar, or the whole strip is lit (a
                # bright video behind the bar): unreadable, not "finished"
                return BarReading(t_ms, None, 0.0, conf)
            if conf < 0.25:
                return BarReading(t_ms, None, 0.0, conf)
            return BarReading(t_ms, min(h / span, 1.0), 0.0, conf)
        # ---- 1 px/pt fallback: sharp-edge search
        white = white_cols
        we = 0
        if white[: n // 3].any():
            we = int(np.where(white[: n // 3])[0].max()) + 1
        k = max(3, int(round(3 * sx)))
        a = np.convolve(alpha, np.ones(k) / k, mode="same")
        best, best_step = None, 0.0
        w = max(6, int(round(8 * sx)))
        start = max(we + 3, w)
        if start < n - 3:
            cs = np.concatenate([[0.0], np.cumsum(a)])
            xs = np.arange(start, n - 2)
            lft0 = np.maximum(xs - w, we)
            left = (cs[xs] - cs[lft0]) / np.maximum(xs - lft0, 1)
            rgt1 = np.minimum(xs + w, n)
            right = (cs[rgt1] - cs[xs]) / np.maximum(rgt1 - xs, 1)
            steps = left - right
            i = int(np.argmax(steps))
            if steps[i] > 0:
                best, best_step = int(xs[i]), float(steps[i])
        if best is None or best_step < 0.1:
            return BarReading(t_ms, None, we / n, best_step)
        return BarReading(t_ms, best / n, we / n, best_step)

    def _span(self, n: int) -> float:
        """Track length in strip px: measured end of the band when known."""
        return float(n)


@dataclass
class EndEvent:
    kind: str           # "predicted" | "wrap" | "full"
    t_ms: float
    eta_ms: float       # predicted time left when fired (<=lead)
    duration_ms: float | None
    progress: float | None


class EndPredictor:
    """Robust line fit of progress(t) over the whole video.

    Readings between 2 % and 95 % are reliable; near the very end the unlit
    remainder is too thin to read, so the end is *extrapolated* from the fit
    instead of waiting for the bar to fill. Outliers (misreads over busy
    backgrounds) are dropped by iterative refitting. Fires `predicted` when the
    extrapolated end is closer than `lead_ms`, or `wrap` when the bar is seen
    restarting while the fit says it should be near the end.
    """

    MAX_RATE = 1 / 1500.0       # no video is shorter than 1.5 s
    MIN_RATE = 1 / 600_000.0    # nor longer than 10 min

    def __init__(self, lead_ms: float = 120.0, min_points: int = 12,
                 min_span_ms: float = 1500.0, max_resid: float = 0.03,
                 end_at: float = 1.0, lo: float = 0.02, hi: float = 0.95):
        self.lead_ms = lead_ms
        self.min_points = min_points
        self.min_span_ms = min_span_ms
        self.max_resid = max_resid
        self.end_at = end_at        # the fitted line reaches 1.0 exactly at the restart
        self.lo, self.hi = lo, hi
        self.reset()

    def reset(self):
        self.ts: list[float] = []
        self.ps: list[float] = []
        self.fit = None             # (slope per ms, intercept at t=0 of t_ref)
        self.t_ref = None
        self.rate = None
        self.fired = False
        self.last_eta = None
        self.low_run: list[float] = []
        self._n = 0

    def duration_ms(self):
        return self.end_at / self.rate if self.rate else None

    def _refit(self):
        ts = np.asarray(self.ts) - self.t_ref
        ps = np.asarray(self.ps)
        keep = np.ones(len(ts), bool)
        m = b = None
        for _ in range(3):
            if keep.sum() < self.min_points:
                return
            A = np.vstack([ts[keep], np.ones(keep.sum())]).T
            (m, b), *_ = np.linalg.lstsq(A, ps[keep], rcond=None)
            r = np.abs(m * ts + b - ps)
            keep = r < max(self.max_resid, 2.5 * float(np.median(r[keep])))
        tk = ts[keep]
        if keep.sum() < self.min_points or tk.max() - tk.min() < self.min_span_ms:
            return
        if not (self.MIN_RATE <= m <= self.MAX_RATE):
            return
        if np.median(np.abs(m * tk + b - ps[keep])) > 0.012:
            return
        self.fit = (float(m), float(b))
        self.rate = float(m)

    def predicted_p(self, t: float) -> float | None:
        if self.fit is None:
            return None
        m, b = self.fit
        return m * (t - self.t_ref) + b

    def update(self, rd: BarReading) -> EndEvent | None:
        if self.fired:
            return None
        t = rd.t_ms
        if self.t_ref is None:
            self.t_ref = t
        # end check runs on every frame, even without a reading
        if self.fit is not None:
            m, b = self.fit
            t_end = self.t_ref + (self.end_at - b) / m
            eta = t_end - t
            self.last_eta = eta
            if eta <= self.lead_ms:
                self.fired = True
                return EndEvent("predicted", t, eta, self.duration_ms(), self.predicted_p(t))
        if rd.head is None:
            return None
        p = rd.head
        # restart seen: the bar reads low while the fit says we're near the end
        pp = self.predicted_p(t)
        if pp is not None and pp > 0.80 and p < 0.25:
            self.low_run.append(t)
            if len(self.low_run) >= 3:
                self.fired = True
                return EndEvent("wrap", self.low_run[0], 0.0, self.duration_ms(), p)
            return None
        self.low_run = []
        if self.lo <= p <= self.hi:
            self.ts.append(t)
            self.ps.append(p)
            self._n += 1
            if self._n % 3 == 0:
                self._refit()
        return None

    def eta_ms(self, now_ms: float) -> float | None:
        if self.fit is None:
            return None
        m, b = self.fit
        return self.t_ref + (self.end_at - b) / m - now_ms
