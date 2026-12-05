"""The autonomous navigation engine.

Three ScreenCaptureKit streams feed cheap detectors; a small state machine
decides, per video, whether to skip at once or watch until the real end:

    SETTLING --settled--> CLASSIFYING --skip--> (swipe) SETTLING
                               |--watch--> WATCHING --end--> (swipe) SETTLING

Nothing here calls an LLM. Claude Code only starts/stops the engine and reads
its events.
"""
from __future__ import annotations

import math
import os
import random
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("PHONE_HARNESS_TELEMETRY", "0")

import numpy as np
from phone_harness import mirror

from .capture import WindowStream, StreamSpec, window_size_px, now_ms
from .classify import NicheClassifier, Decision
from .config import Profile
from .events import EventBus
from .gestures import Swiper
from .layout import calibrate, Layout
from .likes import LikePlanner, rail_rect, rail_likes, RAIL_SCALE
from .loopdetect import LoopDetector
from .models import HOME, have_clip
from .progress import BarReader, EndPredictor
from .signals import vshift, mad
from .vision import OCR, Hung, crop

SESSIONS = HOME / "sessions"

BAR_SCALE = 2.0


@dataclass
class Video:
    idx: int
    t_settle: float
    t_gesture: float | None = None
    decision: Decision | None = None
    t_decision: float | None = None
    end: dict | None = None
    head_seen: float = -1e9      # last time the bar head was readable
    last_head: float | None = None
    last_head_change: float = 0.0
    ocr_text: str = ""
    resumed: bool = False
    likes: int | None = None         # like count read from the right rail
    like_reads: list = field(default_factory=list)
    t_like: float | None = None      # scheduled like time (mono ms)


class Engine:
    def __init__(self, profile: Profile, duration_min: float | None = None,
                 session_dir: Path | None = None, observe: bool | None = None):
        self.p = profile
        if duration_min is not None:
            self.p.session.duration_min = duration_min
        if observe is not None:
            self.p.engine.observe_ends = observe
        self.id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        self.dir = session_dir or (SESSIONS / self.id)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "keyframes").mkdir(exist_ok=True)
        self.bus = EventBus(self.id, self.dir / "events.jsonl")
        self.q: queue.Queue = queue.Queue()
        self.stop_flag = threading.Event()
        self.state = "INIT"
        self.video: Video | None = None
        self.vcount = 0
        self.lock = threading.RLock()
        self.stats = {"videos": 0, "watched": 0, "skipped": 0, "ended": 0,
                      "gesture_retries": 0, "gesture_failed": 0, "liked": 0}
        self.liker = LikePlanner(self.p.likes)
        self._trace: list = []
        self.lat = {"classify": [], "skip_to_motion": [], "end_to_motion": [],
                    "gesture_motion": [], "frame_lag": [], "bar_ms": []}

    # ================================================================ setup
    def _setup(self):
        p = self.p
        st = mirror.ax_session_hint()
        texts = [t for r, t in mirror.window_ax_content() if r == "AXStaticText" and t]
        if st != "ready" and texts:
            raise RuntimeError(f"iPhone Mirroring says {texts[:2]} -- unlock it / lock the iPhone "
                               f"and keep the iPhone locked, then retry")
        self.win = mirror.find_window(on_screen=False)
        self.swiper = Swiper(p.engine.gesture, duration_ms=p.engine.gesture_duration_ms,
                             prime=False).arm()
        self.win = self.swiper.win
        w = self.win
        self.tiny = WindowStream(w["id"], StreamSpec(*window_size_px(w, 0.25), fps=60, ring=240),
                                 on_frame=self._on_tiny, name="tiny").start()
        self.color = WindowStream(w["id"], StreamSpec(*window_size_px(w, 1.0), fps=8, color=True,
                                                      ring=24), name="color").start()
        # calibrate the layout from a few frames
        self.layout: Layout | None = None
        t_end = time.monotonic() + 8.0
        last = 0
        while self.layout is None and time.monotonic() < t_end:
            frames = []
            while len(frames) < 4 and time.monotonic() < t_end:
                fr = self.color.wait_frame(last, 1.0)
                if fr is not None:
                    last = fr.seq
                    frames.append(fr.img)
                time.sleep(0.15)
            self.layout = calibrate(frames, w)
        if self.layout is None:
            raise RuntimeError("could not find TikTok's progress bar / tab bar -- is the "
                               "For You feed open in iPhone Mirroring?")
        L = self.layout
        rect = L.bar_rect()
        pa = L.bar_y - rect[1]
        self.bar_reader = BarReader(L.bar_x0, L.bar_x1, w["w"], BAR_SCALE, pad_above=pa,
                                    pad_below=rect[3] - pa)
        self.pred = EndPredictor(lead_ms=p.engine.lead_ms)
        self.wrapdet = EndPredictor(lead_ms=-1e12)       # observe mode: true end
        self.loopdet = LoopDetector()
        self.bar = WindowStream(w["id"], StreamSpec(int(rect[2] * BAR_SCALE) // 2 * 2,
                                                    max(int(rect[3] * BAR_SCALE) // 2 * 2, 8),
                                                    fps=60, ring=120, source_rect=rect),
                                on_frame=self._on_bar, name="bar").start()
        # like counter (heart + number in the right rail) at high resolution:
        # at 1x the OCR drops digits ("1.738" -> "295")
        rr = rail_rect(w)
        self.rail = WindowStream(w["id"], StreamSpec(int(rr[2] * RAIL_SCALE) // 2 * 2,
                                                     int(rr[3] * RAIL_SCALE) // 2 * 2,
                                                     fps=4, color=True, ring=8, source_rect=rr),
                                 name="rail").start()
        # models
        from .ocrproc import OCRProcess
        self.ocr = OCRProcess(fast=False)
        clip = None
        if have_clip(p.engine.clip_variant):
            from .vision import load_clip
            clip = load_clip(p.engine.clip_variant)
        self.clf = NicheClassifier(p, clip)
        self.fm = None
        if p.engine.foundation_models:
            from .fm import FoundationTieBreaker
            self.fm = FoundationTieBreaker.try_create(p)
        self.bus.emit("session.started", profile=p.account, duration_min=p.session.duration_min,
                      layout=L.to_dict(), window=w, clip=clip is not None,
                      gesture=p.engine.gesture, observe_ends=p.engine.observe_ends,
                      dir=str(self.dir))

    # ================================================================ capture callbacks
    _prev_tiny = None
    _last_change = 0.0

    def _on_tiny(self, fr):
        prev = self._prev_tiny
        self._prev_tiny = fr
        if prev is None:
            return
        self.lat["frame_lag"].append(fr.lag_ms)
        if len(self.lat["frame_lag"]) > 5000:
            del self.lat["frame_lag"][:2500]
        if mad(prev.img[20:-30:2, 4:-12:2], fr.img[20:-30:2, 4:-12:2]) > 1.2:
            self._last_change = fr.display_ms
        sh, e, e0 = vshift(prev.img, fr.img, 0.12, 0.86, max_shift=60)
        if sh != 0 and e < 0.6 * e0 and e0 > 2.0:
            self.q.put(("motion", fr.display_ms, sh))
        v = self.video
        if v is not None and self.state in ("CLASSIFYING", "WATCHING") and self.p.engine.visual_loop:
            if self.loopdet.update(fr.img, fr.display_ms):
                self.q.put(("loop", fr.display_ms))

    def _on_bar(self, fr):
        if self.state not in ("CLASSIFYING", "WATCHING"):
            return
        t0 = time.perf_counter()
        rd = self.bar_reader.read(fr.img, fr.display_ms)
        v = self.video
        if v is not None and rd.head is not None:
            v.head_seen = fr.display_ms
            if v.last_head is None or abs(rd.head - v.last_head) > 0.004:
                v.last_head = rd.head
                v.last_head_change = fr.display_ms
        if v is not None:
            self._trace.append((v.idx, fr.display_ms, -1.0 if rd.head is None else rd.head,
                                rd.contrast))
        ev = self.pred.update(rd)
        if ev is not None:
            self.q.put(("end", ev))
        if self.p.engine.observe_ends:
            ev2 = self.wrapdet.update(rd)
            if ev2 is not None:
                self.q.put(("truth", ev2))
        self.lat["bar_ms"].append((time.perf_counter() - t0) * 1000)
        if len(self.lat["bar_ms"]) > 5000:
            del self.lat["bar_ms"][:2500]

    # ================================================================ actions
    def _human_ms(self, reason: str) -> float:
        e = self.p.engine
        if not e.human_delay or reason not in ("skip", "end", "loop", "cap"):
            return 0.0
        med, lo, hi = (e.skip_ms if reason == "skip" else e.end_ms)
        x = min(hi, max(lo, med * math.exp(random.gauss(0.0, 0.35))))
        if reason == "skip" and self.video is not None:
            x -= now_ms() - self.video.t_settle      # time already spent looking
        return max(0.0, x)

    def _swipe(self, reason: str, immediate: bool = False):
        if not immediate:
            d = self._human_ms(reason)
            if d > 0:
                self.state = "HUMAN_WAIT"
                self._pending = (now_ms() + d, reason)
                self.bus.emit("human.delay", video=self.video.idx if self.video else None,
                              reason=reason, delay_ms=round(d))
                return None
        if self.video is not None:
            self.video.t_action = now_ms()
        if not self.swiper.is_armed():
            self.swiper.arm(force_activate=True)
        t = self.swiper.next()
        v = self.video
        self.bus.emit("gesture.sent", method=self.p.engine.gesture, reason=reason,
                      video=v.idx if v else None)
        self.state = "SETTLING"
        self._gesture_t = t
        self._gesture_reason = reason
        self._first_motion = None
        self._last_motion = None
        self._retries = getattr(self, "_retries", 0)
        return t

    def _new_video(self, t_settle: float):
        self.vcount += 1
        v = Video(self.vcount, t_settle)
        v.t_gesture = getattr(self, "_gesture_t", None)
        self.video = v
        self.pred.reset()
        self.wrapdet.reset()
        self.bar_reader.reset()
        self.loopdet.reset(t_settle)
        self.state = "CLASSIFYING"
        self.stats["videos"] += 1
        self.bus.emit("video.started", video=v.idx)
        threading.Thread(target=self._classify_job, args=(v,), daemon=True).start()

    def _classify_job(self, v: Video):
        p = self.p
        deadline = v.t_settle + p.policy.decide_within_ms
        embs, lines_all = [], []
        seen = set()
        last_seq = 0
        L = self.layout
        n = 0
        try:
            while not self.stop_flag.is_set() and self.video is v and self.state == "CLASSIFYING":
                fr = self.color.wait_frame(last_seq, 0.3)
                if fr is None:
                    continue
                last_seq = fr.seq
                if fr.display_ms < v.t_settle:
                    continue
                img = fr.img
                n += 1
                if v.likes is None or n % 2 == 0:
                    try:
                        self._read_likes(v)       # small crop, ~10 ms
                    except Hung:
                        self._vision_hung(v, "ocr")
                if n == 1 or n % 2 == 0:
                    try:
                        res = self.ocr(img)
                    except Hung:
                        res = []
                        self._vision_hung(v, "ocr")
                    for o in res:
                        t = o["text"].strip()
                        # skip the fixed chrome: status bar + top tabs + tab bar
                        if o["box"][1] < 0.16 or o["box"][1] > (L.nav_top - 2) / L.win_h:
                            continue
                        if t and t not in seen:
                            seen.add(t)
                            lines_all.append(t)
                if self.clf.clip and not getattr(v, "_clip_off", False):
                    try:
                        embs.append(self.clf.clip.embed_image(crop(img, L.video_box())))
                    except Hung:
                        v._clip_off = True       # text-only for the rest of this video
                        self._vision_hung(v, "clip")
                embs = [e for e in embs if e is not None]
                low = " ".join(lines_all).lower()
                if n == 1 and any(w in low for w in self.PAUSE_WORDS):
                    self.swiper.tap(0.42, 0.62)
                    self.bus.emit("alert", kind="resumed_paused_video", video=v.idx)
                    lines_all = [l for l in lines_all
                                 if not any(w in l.lower() for w in self.PAUSE_WORDS)]
                tev = self.clf.text_evidence(lines_all)
                final = now_ms() >= deadline
                d = self.clf.decide(tev, embs, final)
                if d is not None and d.label == "watch" and v.likes is None \
                        and p.policy.min_likes and not final:
                    d = None      # keep going until the like counter is read (or deadline)
                if d is not None and final and self.fm is not None and d.kind == "niche" \
                        and abs(d.p - 0.5) < 0.15:
                    d = self.fm.refine(d, tev) or d
                if d is not None:
                    v.ocr_text = tev.text
                    if p.engine.save_keyframes:
                        self._save_keyframe(v, img)
                    self.q.put(("decision", v.idx, d, now_ms()))
                    return
        except Exception as e:  # never kill the engine
            self.bus.emit("alert", kind="classifier_error", error=repr(e))
            self.q.put(("decision", v.idx, Decision("skip", 0.0, "error", [repr(e)], 0, None, 0),
                        now_ms()))

    def _vision_hung(self, v: Video, which: str):
        self.stats["vision_hangs"] = self.stats.get("vision_hangs", 0) + 1
        self.bus.emit("alert", kind=f"{which}_hung", video=v.idx,
                      total=self.stats["vision_hangs"],
                      ocr_restarts=getattr(self.ocr, "restarts", None),
                      clip_hangs=getattr(self.clf.clip, "hangs", None))

    def _read_likes(self, v: Video):
        fr = self.rail.latest()
        if fr is None or fr.display_ms < v.t_settle:
            return
        n = rail_likes(self.ocr(fr.img, min_conf=0.0))
        if n is None:
            # single digits and busy backgrounds: retry upscaled with a margin
            big = np.repeat(np.repeat(fr.img, 2, 0), 2, 1)
            big = np.pad(big, ((48, 48), (48, 48), (0, 0)))
            big[..., 3] = 255
            n = rail_likes(self.ocr(big, min_conf=0.0))
        if not getattr(v, "_rail_saved", False) and self.p.engine.save_keyframes:
            v._rail_saved = True
            try:
                from PIL import Image
                Image.fromarray(np.ascontiguousarray(fr.img[..., [2, 1, 0]])).save(
                    self.dir / "keyframes" / f"{v.idx:04d}_rail.png")
            except Exception:
                pass
        if n is not None:
            v.like_reads.append(n)
            v.likes = max(set(v.like_reads), key=v.like_reads.count)

    def _like(self, v: Video):
        """Double-tap the video, then check the rail heart turned red."""
        self.swiper.double_tap(0.45, 0.45)
        self.liker.done(v.idx)
        self.stats["liked"] += 1
        threading.Thread(target=self._verify_like, args=(v,), daemon=True).start()

    def _verify_like(self, v: Video):
        time.sleep(0.8)
        ok = None
        fr = self.color.latest()
        if fr is not None:
            # the heart sits just above the like count in the right rail
            h = crop(fr.img, (0.85, 0.50, 0.98, 0.575)).reshape(-1, 4).astype(int)
            b, g, r = h[:, 0], h[:, 1], h[:, 2]
            ok = bool(((r > 180) & (g < 110) & (b < 130)).mean() > 0.02)
        self.bus.emit("video.liked", video=v.idx, likes=v.likes, verified=ok,
                      watched_ms=round(now_ms() - v.t_settle))
        if fr is not None and self.p.engine.save_keyframes:
            try:
                from PIL import Image
                Image.fromarray(np.ascontiguousarray(fr.img[..., [2, 1, 0]])).save(
                    self.dir / "keyframes" / f"{v.idx:04d}_like.jpg", quality=80)
            except Exception:
                pass

    PAUSE_WORDS = ("encontrar semelhantes", "pesquisar esta imagem", "find similar",
                   "search this image")

    def _check_paused(self, v: Video) -> bool:
        """TikTok overlays 'Encontrar semelhantes' / 'Pesquisar esta imagem'
        only while a video is paused. If seen, one tap resumes it."""
        fr = self.color.latest()
        if fr is None:
            return False
        try:
            txt = " ".join(o["text"].lower() for o in self.ocr(fr.img))
        except Hung:
            self._vision_hung(v, "ocr")
            return False
        if any(w in txt for w in self.PAUSE_WORDS):
            self.swiper.tap(0.42, 0.62)
            self.bus.emit("alert", kind="resumed_paused_video", video=v.idx)
            return True
        return False

    def _save_keyframe(self, v: Video, img):
        try:
            from PIL import Image
            Image.fromarray(np.ascontiguousarray(img[..., [2, 1, 0]])).save(
                self.dir / "keyframes" / f"{v.idx:04d}.jpg", quality=80)
        except Exception:
            pass

    # ================================================================ main loop
    def run(self):
        try:
            self._setup()
        except Exception as e:
            self.bus.emit("session.error", error=str(e))
            self.bus.close()
            raise
        p = self.p
        t_start = now_ms()
        t_end = t_start + p.session.duration_min * 60_000
        self._t_end = t_end
        last_stats = t_start
        last_health = t_start
        # the current video counts as the first one
        self._gesture_t = None
        self._new_video(now_ms())
        try:
            while not self.stop_flag.is_set():
                now = now_ms()
                if now >= t_end:
                    break
                try:
                    item = self.q.get(timeout=0.01)
                except queue.Empty:
                    item = None
                if item is not None:
                    self._handle(item)
                self._timers(now_ms())
                if now - last_stats > 30_000:
                    last_stats = now
                    self._emit_stats(now - t_start)
                if now - last_health > 5_000 and self.state != "SETTLING":
                    last_health = now
                    self._health()
        finally:
            self._emit_stats(now_ms() - t_start)
            self.bus.emit("session.stopped", reason="stop" if self.stop_flag.is_set() else "duration",
                          stats=self.stats)
            try:
                import json as _j
                (self.dir / "latency.json").write_text(_j.dumps(
                    {k: [round(float(x), 2) for x in v] for k, v in self.lat.items()}))
                np.save(self.dir / "bar_trace.npy", np.array(self._trace, dtype=np.float64))
            except Exception:
                pass
            try:
                self.ocr.close()
            except Exception:
                pass
            for s in ("tiny", "color", "bar", "rail"):
                try:
                    getattr(self, s).stop()
                except Exception:
                    pass
            self.swiper.wait_idle()
            self.bus.close()

    def stop(self):
        self.stop_flag.set()

    # ---------------------------------------------------------------- handlers
    def _handle(self, item):
        kind = item[0]
        v = self.video
        if kind == "motion":
            _, t, sh = item
            if self.state == "SETTLING" and self._gesture_t is not None and t > self._gesture_t:
                if self._first_motion is None:
                    self._first_motion = t
                    lat = t - self._gesture_t
                    self.lat["gesture_motion"].append(lat)
                    self.bus.emit("gesture.verified", latency_ms=round(lat, 1),
                                  reason=self._gesture_reason)
                    if self._gesture_reason == "skip" and v and v.t_decision:
                        self.lat["skip_to_motion"].append(t - getattr(v, "t_action", v.t_decision))
                    if self._gesture_reason in ("end", "loop", "wrap", "full") and v and v.end:
                        self.lat["end_to_motion"].append(t - getattr(v, "t_action", v.end["t_detect"]))
                self._last_motion = t
        elif kind == "decision":
            _, idx, d, t = item
            if v is None or v.idx != idx or self.state != "CLASSIFYING":
                return
            ml = self.p.policy.min_likes
            if d.label == "watch" and ml and v.likes is not None and v.likes < ml:
                d = Decision("skip", d.p, "low_likes", d.reasons + [f"likes<{ml}"],
                             d.text_score, d.visual_margin, d.frames)
            if d.kind != "timeout":
                self._cls_timeouts = 0
            v.decision, v.t_decision = d, t
            lat = t - v.t_settle
            self.lat["classify"].append(lat)
            self.bus.emit("video.classified", video=idx, label=d.label, kind=d.kind,
                          p=round(d.p, 3), reasons=d.reasons, text_score=round(d.text_score, 2),
                          visual_margin=None if d.visual_margin is None else round(d.visual_margin, 3),
                          frames=d.frames, latency_ms=round(lat, 1), text=v.ocr_text[:300], likes=v.likes)
            if d.label == "skip":
                self.stats["skipped"] += 1
                self._swipe("skip")
            else:
                self.stats["watched"] += 1
                self.state = "WATCHING"
                # likes need niche evidence in the caption, not just the image
                if d.text_score > 0 and self.liker.want(idx, True, v.likes):
                    v.t_like = now_ms() + self.liker.delay_s() * 1000
                if v.end is not None:          # it already ended while classifying
                    self._on_end(v.end)
        elif kind in ("end", "loop", "truth"):
            if v is None or self.state not in ("CLASSIFYING", "WATCHING"):
                return
            if kind == "truth":
                ev = item[1]
                self._observe_truth(v, ev)
                return
            if kind == "end":
                ev = item[1]
                info = {"method": "bar", "kind": ev.kind, "eta_ms": round(ev.eta_ms, 1),
                        "duration_ms": ev.duration_ms and round(ev.duration_ms),
                        "t_detect": ev.t_ms, "t_end_est": ev.t_ms + ev.eta_ms}
            else:
                # visual loop: only trusted if the bar has been unreadable lately
                if now_ms() - v.head_seen < 3000:
                    self.bus.emit("video.loop_ignored", video=v.idx)
                    return
                info = {"method": "visual", "kind": "loop", "eta_ms": 0.0, "duration_ms": None,
                        "t_detect": item[1], "t_end_est": item[1]}
            if v.end is None:
                v.end = info
            if self.state == "WATCHING":
                self._on_end(info)

    def _on_end(self, info):
        v = self.video
        self.bus.emit("video.ended", video=v.idx, method=info["method"], kind=info["kind"],
                      eta_ms=info["eta_ms"], duration_ms=info["duration_ms"],
                      watched_ms=round(now_ms() - v.t_settle))
        self.stats["ended"] += 1
        if self.p.engine.observe_ends and info["method"] == "bar":
            self.bus.emit("video.end_predicted", video=v.idx, t_end_est=round(info["t_end_est"], 1),
                          method=info["method"])
            return     # wait for the true wrap (see _observe_truth)
        self._swipe("end" if info["method"] == "bar" else "loop")

    def _observe_truth(self, v: Video, ev):
        est = v.end["t_end_est"] if v.end else None
        self.bus.emit("video.end_truth", video=v.idx, t_true=round(ev.t_ms, 1),
                      kind=ev.kind, error_ms=None if est is None else round(est - ev.t_ms, 1),
                      predicted=bool(v.end))
        if self.state == "WATCHING":
            v.end = v.end or {"method": "bar", "kind": ev.kind, "eta_ms": 0.0, "duration_ms": None,
                              "t_detect": ev.t_ms, "t_end_est": ev.t_ms}
            self._swipe("end")

    # ---------------------------------------------------------------- timers
    def _timers(self, now):
        v = self.video
        if self.state == "HUMAN_WAIT":
            t_fire, reason = self._pending
            if now >= t_fire:
                self._swipe(reason, immediate=True)
            return
        if self.state == "SETTLING":
            t_g = self._gesture_t or 0
            if self._first_motion is None and now - t_g > 900:
                # the gesture did nothing
                self._retries += 1
                self.stats["gesture_retries"] += 1
                if self._retries > 2:
                    self.stats["gesture_failed"] += 1
                    self.bus.emit("alert", kind="gesture_failed")
                    self._retries = 0
                    self._new_video(now)
                    return
                self.bus.emit("gesture.failed", retry=self._retries)
                self.swiper.arm(force_activate=True)
                self._swipe(self._gesture_reason, immediate=True)
                return
            if self._first_motion is not None and now - (self._last_motion or 0) > 90 \
                    and now - t_g > 200:
                self._retries = 0
                self._new_video(self._last_motion)
            return
        if v is None:
            return
        if self.state == "CLASSIFYING" and not getattr(v, "_timeout", False) \
                and now - v.t_settle > self.p.policy.decide_within_ms + 3000:
            # a Vision/Core ML call never returned: don't get stuck on this video
            v._timeout = True
            self._cls_timeouts = getattr(self, "_cls_timeouts", 0) + 1
            self.bus.emit("alert", kind="classify_timeout", video=v.idx,
                          consecutive=self._cls_timeouts)
            pol = self.p.policy.unknown
            self.q.put(("decision", v.idx,
                        Decision(pol if pol in ("watch", "skip") else "skip", 0.0, "timeout",
                                 ["classify_timeout"], 0, None, 0), now))
            return
        if self.state == "WATCHING":
            if v.t_like is not None and now >= v.t_like:
                v.t_like = None
                self._like(v)
            nobar = v.head_seen < v.t_settle
            cap_s = self.p.session.max_watch_nobar_s if nobar else self.p.session.max_watch_s
            if now - v.t_settle > cap_s * 1000:
                info = {"method": "cap", "kind": "max_watch", "eta_ms": 0.0, "duration_ms": None,
                        "t_detect": now, "t_end_est": now}
                v.end = info
                self.bus.emit("video.ended", video=v.idx, method="cap",
                              kind="max_watch_nobar" if nobar else "max_watch",
                              eta_ms=0, duration_ms=None, watched_ms=round(now - v.t_settle))
                self._swipe("cap")
                return
            # paused? nothing on screen changed for 3 s -> look for the pause overlay
            if now - self._last_change > 3000 and now - getattr(v, "_pchk", 0) > 4000:
                v._pchk = now
                self._check_paused(v)

    def _session_blocked(self) -> tuple[bool, list]:
        """Is the mirroring session really interrupted?

        phone-harness' ax_session_hint() reads iPhone Mirroring's own toolbar
        (shown while the cursor hovers the window) as an interstitial on
        macOS 27, so require real interstitial text (AXStaticText such as
        "iPhone in Use" / "Bloqueado") AND frozen frames.
        """
        try:
            st = mirror.ax_session_hint()
        except Exception:
            return False, []
        if st == "ready":
            return False, []
        try:
            content = mirror.window_ax_content()
        except Exception:
            content = []
        texts = [t for role, t in content if role == "AXStaticText" and t]
        frozen = now_ms() - (self.tiny.latest().display_ms if self.tiny.latest() else 0) > 2500
        return (bool(texts) or (st == "not-running")) and (frozen or bool(texts)), texts

    def _health(self):
        blocked, said = self._session_blocked()
        if blocked:
            self.bus.emit("session.paused", reason="mirroring_interrupted", screen=said[:4])
            # wait, but never past the session's end nor more than 10 min
            give_up = min(self._t_end, now_ms() + 10 * 60_000)
            while not self.stop_flag.is_set() and now_ms() < give_up:
                time.sleep(2.0)
                if not self._session_blocked()[0]:
                    break
            else:
                if not self.stop_flag.is_set():
                    self.bus.emit("alert", kind="mirroring_lost",
                                  detail="iPhone Mirroring did not come back; stopping")
                    self.stop_flag.set()
                return
            if self.stop_flag.is_set():
                return
            self.bus.emit("session.resumed")
            self.swiper.arm(force_activate=True)
            self._new_video(now_ms())

    def _emit_stats(self, elapsed_ms):
        def pct(a, q):
            return round(float(np.percentile(a, q)), 1) if len(a) else None
        lat = {k: {"n": len(a), "p50": pct(a, 50), "p95": pct(a, 95)} for k, a in self.lat.items()}
        self.bus.emit("stats", elapsed_s=round(elapsed_ms / 1000), **self.stats, latency=lat,
                      fps={"tiny": self.tiny.seq, "bar": self.bar.seq, "color": self.color.seq})
