import numpy as np
from tiktok_phone.loopdetect import LoopDetector


def test_detects_synthetic_loop():
    rng = np.random.default_rng(0)
    scenes = [rng.integers(0, 255, (174, 78)).astype(np.uint8) for _ in range(5)]
    def frame(t):
        k = int((t % 6000) / 1200)                      # 6 s video, 5 shots
        s = scenes[k].astype(np.int16) + int((t % 1200) / 60)
        return np.clip(s, 0, 255).astype(np.uint8)
    ld = LoopDetector()
    ld.reset(0)
    hits = [t for t in np.arange(0, 9000, 33.3) if ld.update(frame(t), t)]
    assert hits and 5990 <= hits[0] <= 6200, hits[:1]


def _tex(w=600, seed=1):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 255, (174, w)).astype(np.float32)
    k = np.ones(9) / 9                                       # smooth -> continuous motion
    return np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, t)


def test_detects_seamless_short_loop_without_cut():
    base = np.random.default_rng(1).integers(0, 255, (174, 520)).astype(np.float32)
    base = sum(np.roll(base, k, axis=1) for k in range(-4, 5)) / 9   # circular blur
    tex = np.tile(base, (1, 2))                              # periodic texture: no cut at the wrap
    def frame(t):                                            # 4 s seamless pan loop
        off = int((t % 4000) / 4000 * 520)
        return tex[:, off:off + 78].astype(np.uint8)
    ld = LoopDetector(ratio=0.0)                             # disable the cut path: periodicity only
    ld.reset(0)
    hits = [t for t in np.arange(0, 12000, 16.7) if ld.update(frame(t), t)]
    assert hits and 4000 <= hits[0] <= 5500, hits[:1]
    assert abs(ld.period_ms - 4000) < 150


def test_no_loop_on_non_repeating_or_still_video():
    tex = _tex(2200, seed=2)
    for frame in (lambda t: tex[:, int(t / 20000 * 2100):int(t / 20000 * 2100) + 78].astype(np.uint8),
                  lambda t: tex[:, :78].astype(np.uint8)):
        ld = LoopDetector()
        ld.reset(0)
        assert not any(ld.update(frame(t), t) for t in np.arange(0, 20000, 16.7))
