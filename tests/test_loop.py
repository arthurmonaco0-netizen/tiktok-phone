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
