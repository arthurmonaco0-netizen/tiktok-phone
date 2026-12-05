"""Low-latency gestures for "next video" in iPhone Mirroring.

phone-harness' `mirror.scroll_wheel` re-activates the window, checks z-order,
sleeps 100 ms and posts 6 events 30 ms apart (~300 ms+), and its vertical
`drag` is dropped by TikTok on macOS 26+. Here the window is kept frontmost
and the cursor parked over the video once (`arm`), so a swipe is a single
burst of events. Three methods, picked by calibration:

- ``phased``: trackpad-style continuous scroll with began/changed/ended
  phases (the approach of phone-harness PR #52).
- ``wheel``: plain pixel scroll-wheel events.
- ``flick``: very fast press-drag-release (>2000 pt/s).
"""
from __future__ import annotations

import time

import Quartz
from phone_harness import mirror

from .capture import now_ms, mach_now

# CGEventField numbers (CGEventTypes.h)
F_SCROLL_DELTA1 = Quartz.kCGScrollWheelEventDeltaAxis1               # 11
F_SCROLL_POINT1 = Quartz.kCGScrollWheelEventPointDeltaAxis1          # 96
F_SCROLL_FIXED1 = Quartz.kCGScrollWheelEventFixedPtDeltaAxis1        # 93
F_SCROLL_CONT = Quartz.kCGScrollWheelEventIsContinuous               # 88
F_SCROLL_PHASE = 99      # kCGScrollWheelEventScrollPhase
F_MOMENTUM_PHASE = Quartz.kCGScrollWheelEventMomentumPhase           # 123

PHASE_BEGAN, PHASE_CHANGED, PHASE_ENDED = 1, 2, 4
MOMENTUM_BEGIN, MOMENTUM_CONTINUE, MOMENTUM_END = 1, 2, 3

METHODS = ("trackpad", "phased", "wheel", "flick", "key")


def _post(ev):
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def _mouse(etype, x, y, clicks: int = 1):
    ev = Quartz.CGEventCreateMouseEvent(
        None, etype, Quartz.CGPointMake(x, y), Quartz.kCGMouseButtonLeft)
    if clicks != 1:
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGMouseEventClickState, clicks)
    _post(ev)


def _scroll_event(x, y, phase, pt):
    """One event of a phased trackpad-style scroll (recipe of phone-harness PR #52).

    IsContinuous + ScrollPhase began/changed/ended, a nonzero delta on began
    and changed, a live mach timestamp. MomentumPhase and fields 137/45/101/87
    must NOT be set or iPhone Mirroring ignores the event.
    """
    ev = Quartz.CGEventCreateScrollWheelEvent(
        None, Quartz.kCGScrollEventUnitPixel, 2, 0, 0)
    sf = Quartz.CGEventSetIntegerValueField
    sf(ev, 88, 1)                                       # IsContinuous
    sf(ev, 99, phase)                                   # ScrollPhase
    sf(ev, 96, pt)                                      # PointDeltaAxis1
    sf(ev, 93, int(pt * 65536 / 10))                    # FixedPtDeltaAxis1
    sf(ev, 11, -1 if pt < 0 else (1 if pt > 0 else 0))  # DeltaAxis1
    sf(ev, 97, -1 if pt else 0)                         # PointDeltaAxis2
    Quartz.CGEventSetLocation(ev, Quartz.CGPointMake(x, y))
    Quartz.CGEventSetTimestamp(ev, mach_now())
    return ev


# ---------------------------------------------------------------- trackpad flick
# Recipe measured by mirroir-mcp (Apache-2.0, Sources/mirroir-mcp/
# TrackpadScrollFields.swift + SwipeGestureProfile.swift): iOS paging surfaces
# (the TikTok feed) only *release and snap* a flick when its scroll events name
# a real HID device as sender and carry velocity fields. Without the sender the
# feed parks between pages -- exactly what the plain phased scroll does.
_POINTS_PER_LINE = 10.2
_SCROLL_AMPLIFICATION = 3.0
_DRAG_VELOCITY_PER_POINT = 1.75
_MOMENTUM_DECAY = 0.94
_MOMENTUM_MAX = 12
_FRAME_MS = 16
_sender_id: int | None | bool = False


def sender_device_id() -> int | None:
    """IORegistry ID of a real pointer HID device (trackpad) or keyboard driver."""
    global _sender_id
    if _sender_id is not False:
        return _sender_id  # type: ignore[return-value]
    import re, subprocess
    _sender_id = None
    for cls in ("AppleMultitouchDevice", "AppleHIDKeyboardEventDriverV2", "IOHIDEventService"):
        out = subprocess.run(["ioreg", "-r", "-c", cls, "-d", "1"], capture_output=True,
                             text=True).stdout
        for blk in out.split("+-o ")[1:]:
            m = re.search(r"id (0x[0-9a-f]+)", blk)
            if not m:
                continue
            if cls == "AppleMultitouchDevice":
                pairs = re.findall(r'"DeviceUsagePage"=(\d+),"DeviceUsage"=(\d+)', blk)
                if not any(p == "1" and u in ("1", "2") for p, u in pairs):
                    continue  # e.g. a Touch Bar: iPhone Mirroring drops those
            _sender_id = int(m.group(1), 16)
            return _sender_id
    return None


def _line_delta(points: int) -> int:
    whole = int(points / _POINTS_PER_LINE)
    if whole == 0 and abs(points) >= 5:
        return -1 if points < 0 else 1
    return whole


def _apportion(total: int, weights: list[float]) -> list[int]:
    ws = sum(weights)
    out, cum, alloc = [], 0.0, 0
    for w in weights:
        cum += w
        t = int(round(total * cum / ws))
        out.append(t - alloc)
        alloc = t
    return out


def flick_plan(delta_pt: float, duration_ms: int) -> tuple[list[int], list[int]]:
    """(drag deltas, momentum deltas) in wheel units for a vertical flick."""
    n_drag = max(5, duration_ms // _FRAME_MS)
    total = int(delta_pt * _SCROLL_AMPLIFICATION)
    weights = [float(i) for i in range(1, n_drag + 1)]
    m = n_drag * _MOMENTUM_DECAY
    for _ in range(_MOMENTUM_MAX):
        weights.append(m)
        m *= _MOMENTUM_DECAY
    steps = _apportion(total, weights)
    drag, mom = steps[:n_drag], steps[n_drag:]
    while mom and mom[-1] == 0:
        mom.pop()
    return drag, mom


def _trackpad_event(x, y, wheel1: int, velocity: float, phase: int, momentum: int,
                    sender: int | None):
    ev = Quartz.CGEventCreateScrollWheelEvent(
        None, Quartz.kCGScrollEventUnitPixel, 2, int(wheel1), 0)
    Quartz.CGEventSetLocation(ev, Quartz.CGPointMake(x, y))
    si = Quartz.CGEventSetIntegerValueField
    sd = Quartz.CGEventSetDoubleValueField
    si(ev, 88, 1)                                   # IsContinuous
    Quartz.CGEventSetFlags(ev, 0)
    si(ev, 45, 1)                                   # continuous gesture
    si(ev, 137, 1)                                  # trackpad origin
    if sender is not None:
        si(ev, 87, sender if sender < 2**63 else sender - 2**64)  # sender registry id
    si(ev, 169, mach_now())                         # device timestamp
    si(ev, 173, momentum)                           # momentum stage
    si(ev, 11, _line_delta(wheel1))
    si(ev, 12, 0)
    si(ev, 93, int(wheel1 / _POINTS_PER_LINE * 65536))
    si(ev, 94, 0)
    sd(ev, 176, -wheel1 / _POINTS_PER_LINE)         # line velocity axis1
    sd(ev, 175, 0.0)
    sd(ev, 178, -velocity)                          # point velocity axis1
    sd(ev, 177, 0.0)
    si(ev, 96, int(wheel1))                         # point deltas last
    si(ev, 97, 0)
    si(ev, 99, phase)                               # scroll phase
    si(ev, 123, momentum)                           # momentum phase
    return ev



class Swiper:
    """Pre-armed "next video" gesture on the mirroring window."""

    def __init__(self, method: str = "trackpad", sign: int = -1,
                 distance: float = 0.5, steps: int = 20, step_ms: float = 16.0,
                 duration_ms: float = 120.0, prime: bool = True, prime_ms: float = 30.0):
        if method not in METHODS:
            raise ValueError(f"unknown method {method}")
        self.method = method
        self.sign = sign            # direction that reveals the NEXT video
        self.distance = distance    # fraction of window height
        self.steps = steps
        self.step_ms = step_ms
        self.duration_ms = duration_ms
        self.prime = bool(prime)
        self.prime_ms = prime_ms
        self.win = None
        self.anchor = None

    # ------------------------------------------------------------ arming
    def arm(self, force_activate: bool = False):
        """Make sure the window is frontmost and the cursor rests on the video.

        Cheap when already armed: one z-order query.
        """
        win = mirror.find_window()
        if win is None:
            raise RuntimeError("iPhone Mirroring window not found")
        self.win = win
        # centre-left of the video, away from the right action rail and caption
        self.anchor = (win["x"] + win["w"] * 0.42, win["y"] + win["h"] * 0.45)
        if force_activate or not mirror.window_owns_point(*self.anchor) or not mirror.is_frontmost():
            mirror.activate()
        Quartz.CGWarpMouseCursorPosition(Quartz.CGPointMake(*self.anchor))
        Quartz.CGAssociateMouseAndMouseCursorPosition(True)
        return self

    def is_armed(self) -> bool:
        return self.anchor is not None and mirror.window_owns_point(*self.anchor)

    # ------------------------------------------------------------ swipes
    def next(self) -> float:
        """Fire the gesture. Returns now_ms() when the first event left."""
        if self.anchor is None:
            self.arm()
        fn = getattr(self, f"_{self.method}")
        return fn(self.sign)

    def prev(self) -> float:
        if self.anchor is None:
            self.arm()
        return getattr(self, f"_{self.method}")(-self.sign)

    def _trackpad(self, sign):
        """Trackpad flick that pages the feed. Blocks only for the drag part;
        the momentum tail is posted from a background thread."""
        import threading
        if getattr(self, "_tail", None) is not None:
            self._tail.join()
        x, y = self.anchor
        sender = sender_device_id()
        delta = sign * self.win["h"] * self.distance       # content-down positive
        drag, mom = flick_plan(delta, int(self.duration_ms))
        dt_drag = self.duration_ms / 1000 / len(drag)
        if self.prime:
            _post(_trackpad_event(x, y, 0, 0.0, 128, 0, sender))   # MayBegin
            time.sleep(self.prime_ms / 1000)
        t0 = now_ms()
        vel = 0.0
        for i, d in enumerate(drag):
            vel = d * _DRAG_VELOCITY_PER_POINT
            _post(_trackpad_event(x, y, d, vel, PHASE_BEGAN if i == 0 else PHASE_CHANGED, 0, sender))
            time.sleep(dt_drag)
        _post(_trackpad_event(x, y, 0, 0.0, PHASE_ENDED, 0, sender))  # finger lift

        def tail(vel=vel):
            for i, d in enumerate(mom):
                time.sleep(_FRAME_MS / 1000)
                vel *= _MOMENTUM_DECAY
                _post(_trackpad_event(x, y, d, vel, 0, 1 if i == 0 else 2, sender))
            time.sleep(_FRAME_MS / 1000)
            _post(_trackpad_event(x, y, 0, 0.0, 0, 3, sender))     # momentum end

        self._tail = threading.Thread(target=tail, daemon=True)
        self._tail.start()
        return t0

    def wait_idle(self):
        t = getattr(self, "_tail", None)
        if t is not None:
            t.join()

    def _phased(self, sign):
        # sign < 0 -> content moves up -> next video. Distance is set by the
        # COUNT of `changed` events (~7 pt each), not by the delta size.
        x, y = self.anchor
        pt = 9 if sign > 0 else -9
        n = max(1, int(self.steps))
        dt = self.step_ms / 1000
        t0 = now_ms()
        _post(_scroll_event(x, y, PHASE_BEGAN, pt))
        for _ in range(n):
            time.sleep(dt)
            _post(_scroll_event(x, y, PHASE_CHANGED, pt))
        time.sleep(dt)
        _post(_scroll_event(x, y, PHASE_ENDED, 0))
        return t0

    def _wheel(self, sign):
        x, y = self.anchor
        total = self.win["h"] * self.distance
        n = max(self.steps // 2, 2)
        t0 = now_ms()
        for i in range(n):
            ev = Quartz.CGEventCreateScrollWheelEvent(
                None, Quartz.kCGScrollEventUnitPixel, 1, int(sign * total / n))
            Quartz.CGEventSetLocation(ev, Quartz.CGPointMake(x, y))
            _post(ev)
            if i < n - 1:
                time.sleep(self.step_ms / 1000)
        return t0

    def _flick(self, sign):
        # finger moves UP (content moves up) to reveal the next video
        x, y = self.anchor
        h = self.win["h"]
        y1 = self.win["y"] + h * 0.70
        y2 = y1 - h * self.distance * (1 if sign < 0 else -1)
        n = 6
        t0 = now_ms()
        _mouse(Quartz.kCGEventLeftMouseDown, x, y1)
        for i in range(1, n + 1):
            time.sleep(0.008)
            _mouse(Quartz.kCGEventLeftMouseDragged, x, y1 + (y2 - y1) * i / n)
        _mouse(Quartz.kCGEventLeftMouseUp, x, y2)
        Quartz.CGWarpMouseCursorPosition(Quartz.CGPointMake(x, y))
        return t0

    def _key(self, sign):
        code = 125 if sign < 0 else 126   # down / up arrow
        t0 = now_ms()
        for down in (True, False):
            ev = Quartz.CGEventCreateKeyboardEvent(None, code, down)
            _post(ev)
        return t0

    # ------------------------------------------------------------ taps
    def double_tap(self, fx: float, fy: float, gap_s: float = 0.09):
        """Two quick taps (TikTok: like the video). Slightly jittered like a finger."""
        import random
        if self.win is None:
            self.arm()
        x = self.win["x"] + self.win["w"] * fx
        y = self.win["y"] + self.win["h"] * fy
        _mouse(Quartz.kCGEventMouseMoved, x, y)
        for n in (1, 2):
            dx, dy = random.uniform(-2, 2), random.uniform(-2, 2)
            _mouse(Quartz.kCGEventLeftMouseDown, x + dx, y + dy, n)
            time.sleep(random.uniform(0.035, 0.06))
            _mouse(Quartz.kCGEventLeftMouseUp, x + dx, y + dy, n)
            if n == 1:
                time.sleep(gap_s * random.uniform(0.8, 1.2))
        if self.anchor:
            Quartz.CGWarpMouseCursorPosition(Quartz.CGPointMake(*self.anchor))

    def tap(self, fx: float, fy: float):
        """Tap at a fraction of the window (no re-activation)."""
        if self.win is None:
            self.arm()
        x = self.win["x"] + self.win["w"] * fx
        y = self.win["y"] + self.win["h"] * fy
        _mouse(Quartz.kCGEventMouseMoved, x, y)
        _mouse(Quartz.kCGEventLeftMouseDown, x, y)
        time.sleep(0.05)
        _mouse(Quartz.kCGEventLeftMouseUp, x, y)
        if self.anchor:
            Quartz.CGWarpMouseCursorPosition(Quartz.CGPointMake(*self.anchor))
