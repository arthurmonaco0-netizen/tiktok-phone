"""Continuous capture of the iPhone Mirroring window with ScreenCaptureKit.

phone-harness captures by one-shot screenshot (CGWindowListCreateImage or the
`screencapture` CLI), which costs ~100 ms per frame and returns gray frames on
macOS 27. Here an SCStream delivers frames continuously, scaled in hardware to
the size we ask for, even while the window is covered by another window.

Frames are requested as 420v (bi-planar YCbCr): plane 0 is luma, which is the
grayscale image the end/transition detectors want, for free. When `color=True`
the stream is BGRA instead (for OCR / CLIP).
"""
from __future__ import annotations

import ctypes
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import objc
import Quartz
import ScreenCaptureKit as SCK
import CoreMedia as CM
from Foundation import NSObject

try:  # pyobjc-framework-libdispatch
    from dispatch import dispatch_queue_create, DISPATCH_QUEUE_SERIAL
except Exception:  # pragma: no cover
    from libdispatch import dispatch_queue_create, DISPATCH_QUEUE_SERIAL  # type: ignore


# ---------------------------------------------------------------- mach time
class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.mach_absolute_time.restype = ctypes.c_uint64
_tb = _Timebase()
_libc.mach_timebase_info(ctypes.byref(_tb))
_TICK_NS = _tb.numer / _tb.denom


def mach_now() -> int:
    return _libc.mach_absolute_time()


def mach_to_ms(ticks: int) -> float:
    return ticks * _TICK_NS / 1e6


def now_ms() -> float:
    """Monotonic clock in ms on the same base as SCK display times."""
    return mach_to_ms(mach_now())


# ---------------------------------------------------------------- frames
@dataclass(slots=True)
class Frame:
    seq: int
    display_ms: float      # when the window server composed this frame
    arrival_ms: float      # when our callback got it
    img: np.ndarray        # HxW uint8 (gray) or HxWx4 uint8 (BGRA)

    @property
    def lag_ms(self) -> float:
        return self.arrival_ms - self.display_ms


_PF_420V = 875704438  # '420v'
_PF_BGRA = 1111970369  # 'BGRA'
_STATUS_COMPLETE = 0  # SCFrameStatusComplete


def _plane_to_numpy(pb, plane: int | None, channels: int) -> np.ndarray:
    if plane is None:
        h = Quartz.CVPixelBufferGetHeight(pb)
        w = Quartz.CVPixelBufferGetWidth(pb)
        bpr = Quartz.CVPixelBufferGetBytesPerRow(pb)
        base = Quartz.CVPixelBufferGetBaseAddress(pb)
    else:
        h = Quartz.CVPixelBufferGetHeightOfPlane(pb, plane)
        w = Quartz.CVPixelBufferGetWidthOfPlane(pb, plane)
        bpr = Quartz.CVPixelBufferGetBytesPerRowOfPlane(pb, plane)
        base = Quartz.CVPixelBufferGetBaseAddressOfPlane(pb, plane)
    buf = base.as_buffer(bpr * h)
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, bpr)
    arr = arr[:, : w * channels]
    if channels > 1:
        arr = arr.reshape(h, w, channels)
    return arr.copy()


class _Output(NSObject):
    """SCStreamOutput + SCStreamDelegate."""

    def initWithOwner_(self, owner):
        self = objc.super(_Output, self).init()
        if self is None:
            return None
        self._owner = owner
        return self

    def stream_didOutputSampleBuffer_ofType_(self, stream, sbuf, otype):
        try:
            self._owner._on_sample(sbuf, otype)
        except Exception as e:  # never let an exception escape into ObjC
            self._owner.errors.append(repr(e))

    def stream_didStopWithError_(self, stream, error):
        self._owner.stopped_error = str(error)
        self._owner._stopped.set()


@dataclass
class StreamSpec:
    width: int
    height: int
    fps: int = 30
    color: bool = False      # BGRA if True, luma only otherwise
    queue_depth: int = 4
    ring: int = 120
    source_rect: tuple[float, float, float, float] | None = None  # window points


class WindowStream:
    """One SCStream on a window id. Latest frames kept in a ring buffer.

    Subscribers get each complete frame via `on_frame(frame)` on the capture
    queue's thread — keep it cheap.
    """

    def __init__(self, window_id: int, spec: StreamSpec, on_frame=None, name="stream"):
        self.window_id = window_id
        self.spec = spec
        self.on_frame = on_frame
        self.name = name
        self.frames: deque[Frame] = deque(maxlen=spec.ring)
        self.errors: list[str] = []
        self.stopped_error: str | None = None
        self.idle_count = 0
        self.seq = 0
        self._stopped = threading.Event()
        self._new = threading.Condition()
        self._stream = None
        self._output = None
        self._queue = None

    # -- lifecycle
    def start(self, timeout=5.0):
        scwin = find_sc_window(self.window_id, timeout=timeout)
        filt = SCK.SCContentFilter.alloc().initWithDesktopIndependentWindow_(scwin)
        cfg = SCK.SCStreamConfiguration.alloc().init()
        cfg.setWidth_(self.spec.width)
        cfg.setHeight_(self.spec.height)
        cfg.setMinimumFrameInterval_(CM.CMTimeMake(1, self.spec.fps))
        cfg.setPixelFormat_(_PF_BGRA if self.spec.color else _PF_420V)
        cfg.setQueueDepth_(self.spec.queue_depth)
        cfg.setShowsCursor_(False)
        if self.spec.source_rect is not None:
            x, y, w, h = self.spec.source_rect
            cfg.setSourceRect_(Quartz.CGRectMake(x, y, w, h))
        try:
            cfg.setScalesToFit_(self.spec.source_rect is None)
        except Exception:
            pass
        self._output = _Output.alloc().initWithOwner_(self)
        self._stream = SCK.SCStream.alloc().initWithFilter_configuration_delegate_(
            filt, cfg, self._output)
        self._queue = dispatch_queue_create(f"tiktok-phone.{self.name}".encode(),
                                            DISPATCH_QUEUE_SERIAL)
        ok, err = self._stream.addStreamOutput_type_sampleHandlerQueue_error_(
            self._output, SCK.SCStreamOutputTypeScreen, self._queue, None)
        if not ok:
            raise RuntimeError(f"addStreamOutput failed: {err}")
        done = threading.Event()
        box = {}

        def _cb(error):
            box["err"] = error
            done.set()

        self._stream.startCaptureWithCompletionHandler_(_cb)
        if not done.wait(timeout):
            raise TimeoutError("SCStream start timed out")
        if box.get("err") is not None:
            raise RuntimeError(f"SCStream start failed: {box['err']}")
        return self

    def stop(self, timeout=3.0):
        if self._stream is None:
            return
        done = threading.Event()
        self._stream.stopCaptureWithCompletionHandler_(lambda e: done.set())
        done.wait(timeout)
        self._stream = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()

    # -- frames
    def _on_sample(self, sbuf, otype):
        arrival = now_ms()
        if otype != SCK.SCStreamOutputTypeScreen:
            return
        atts = CM.CMSampleBufferGetSampleAttachmentsArray(sbuf, False)
        if not atts:
            return
        info = atts[0]
        status = info.get(SCK.SCStreamFrameInfoStatus)
        if status is not None and int(status) != _STATUS_COMPLETE:
            self.idle_count += 1
            return
        disp = info.get(SCK.SCStreamFrameInfoDisplayTime)
        display_ms = mach_to_ms(int(disp)) if disp is not None else arrival
        pb = CM.CMSampleBufferGetImageBuffer(sbuf)
        if pb is None:
            return
        Quartz.CVPixelBufferLockBaseAddress(pb, 1)
        try:
            if self.spec.color:
                img = _plane_to_numpy(pb, None, 4)
            else:
                img = _plane_to_numpy(pb, 0, 1)
        finally:
            Quartz.CVPixelBufferUnlockBaseAddress(pb, 1)
        self.seq += 1
        fr = Frame(self.seq, display_ms, arrival, img)
        self.frames.append(fr)
        with self._new:
            self._new.notify_all()
        if self.on_frame is not None:
            self.on_frame(fr)

    def latest(self) -> Frame | None:
        return self.frames[-1] if self.frames else None

    def wait_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Frame | None:
        deadline = time.monotonic() + timeout
        with self._new:
            while True:
                fr = self.latest()
                if fr is not None and fr.seq > after_seq:
                    return fr
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._new.wait(left)


def find_sc_window(window_id: int, timeout=5.0):
    done = threading.Event()
    box = {}

    def _cb(content, error):
        box["content"], box["err"] = content, error
        done.set()

    SCK.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
        True, False, _cb)
    if not done.wait(timeout):
        raise TimeoutError("SCShareableContent timed out")
    if box.get("err") is not None:
        raise RuntimeError(f"SCShareableContent failed: {box['err']} "
                           "(grant Screen Recording to the host app)")
    for w in box["content"].windows():
        if int(w.windowID()) == int(window_id):
            return w
    raise LookupError(f"window {window_id} not in shareable content")


def window_size_px(win: dict, scale: float) -> tuple[int, int]:
    """Even pixel size for a stream of the window at `scale` points->px."""
    w = int(round(win["w"] * scale)) // 2 * 2
    h = int(round(win["h"] * scale)) // 2 * 2
    return max(w, 16), max(h, 16)
