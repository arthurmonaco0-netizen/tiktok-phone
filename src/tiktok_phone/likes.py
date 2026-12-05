"""Like counts (read from the right rail) and the like planner."""
from __future__ import annotations

import random
import re

_NUM = re.compile(r"^\s*(\d{1,3}(?:[.,\s]\d{3})*|\d+(?:[.,]\d+)?)\s*(mil|mi|bi|k|m|b)?\s*$", re.I)
_MULT = {None: 1, "k": 1e3, "mil": 1e3, "m": 1e6, "mi": 1e6, "b": 1e9, "bi": 1e9}


def parse_count(text: str) -> int | None:
    """'4.443' -> 4443, '79,1 mil' -> 79100, '1,2 mi' -> 1200000, '12.3K' -> 12300."""
    m = _NUM.match(text.replace(" ", " "))
    if not m:
        return None
    num, suf = m.group(1), (m.group(2) or "").lower() or None
    if suf is None:
        if re.fullmatch(r"\d{1,3}(?:[.,\s]\d{3})+", num):
            return int(re.sub(r"[.,\s]", "", num))
        try:
            return int(float(num.replace(",", ".")))
        except ValueError:
            return None
    return int(round(float(num.replace(".", "").replace(",", ".") if "," in num
                           else num) * _MULT[suf]))


def like_count(ocr: list[dict]) -> int | None:
    """Topmost number in the right action rail = likes (comments, saves, shares below)."""
    rail = [o for o in ocr if o["box"][0] > 0.80 and 0.40 < o["box"][1] < 0.85]
    for o in sorted(rail, key=lambda o: o["box"][1]):
        n = parse_count(o["text"])
        if n is not None:
            return n
    return None


RAIL_SCALE = 2.0
# heart + like count, in window fractions (x0, y0, x1, y1); the comment count
# below starts at ~0.64 and is left out
RAIL_BOX = (0.78, 0.50, 1.0, 0.625)


def rail_rect(win: dict) -> tuple[int, int, int, int]:
    """Integer window-point rect (x, y, w, h) for the like-counter stream."""
    x0, y0, x1, y1 = RAIL_BOX
    W, H = win["w"], win["h"]
    return (int(W * x0), int(H * y0), int(W * (x1 - x0)) // 2 * 2, int(H * (y1 - y0)) // 2 * 2)


def rail_likes(ocr: list[dict]) -> int | None:
    """Like count from an OCR of the like-counter crop: the lowest number in it
    (the heart sits above, nothing else numeric in the crop)."""
    nums = [(o["box"][1], parse_count(o["text"].replace("S", "5").replace("O", "0")))
            for o in ocr]
    nums = [(y, n) for y, n in nums if n is not None]
    return max(nums)[1] if nums else None


class LikePlanner:
    """Spaced, random likes: after each like the next one becomes possible only
    after a random number of videos around `every`; then the first eligible
    video (in niche, popular enough) gets it."""

    def __init__(self, cfg, rng: random.Random | None = None):
        self.cfg = cfg
        self.rng = rng or random.Random()
        self.next_at = self._gap(first=True)

    def _gap(self, first=False) -> int:
        e, j = self.cfg.every, self.cfg.jitter
        g = self.rng.uniform(e * (1 - j), e * (1 + j))
        return max(1, round(g * (self.rng.uniform(0.3, 1.0) if first else 1.0)))

    def want(self, video_no: int, watching: bool, likes: int | None) -> bool:
        c = self.cfg
        return (c.enabled and watching and likes is not None and likes >= c.min_likes
                and video_no >= self.next_at)

    def delay_s(self) -> float:
        lo, hi = self.cfg.after_s
        return self.rng.uniform(lo, hi)

    def done(self, video_no: int):
        self.next_at = video_no + self._gap()
