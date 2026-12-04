"""Offline tests with synthetic progress-bar strips (no phone needed)."""
import numpy as np

from tiktok_phone.progress import BarReader, EndPredictor

W, H = 630, 16


def strip(p, bg=60, played=180, unplayed_line=80, band=90, noise=0, rng=None):
    """Synthetic 2x strip: rows 0-10 video, 11-13 band, 14-15 line."""
    s = np.full((H, W), bg, np.float32)
    x0, x1 = 32, 598
    s[11:14, x0:x1] = band
    s[14:16, x0:x1] = unplayed_line
    h = x0 + int((x1 - x0) * p)
    s[14:16, x0:h] = played
    if noise:
        s += rng.normal(0, noise, s.shape)
    return np.clip(s, 0, 255).astype(np.uint8)


def reader():
    return BarReader(16.0, 299.0, 315.0, 2.0, pad_above=5.5, pad_below=2.5, hist=3)


def test_reads_progress():
    br = reader()
    for p in (0.1, 0.3, 0.5, 0.8, 0.9):
        br.reset()
        r = None
        for _ in range(3):
            r = br.read(strip(p), 0.0)
        assert r.head is not None and abs(r.head - p) < 0.02, (p, r.head)


def test_bright_background_and_noise():
    rng = np.random.default_rng(0)
    br = reader()
    for _ in range(5):
        r = br.read(strip(0.6, bg=200, band=210, unplayed_line=215, played=245, noise=4, rng=rng), 0)
    assert r.head is not None and abs(r.head - 0.6) < 0.04


def test_no_bar_is_none():
    br = reader()
    s = np.full((H, W), 120, np.uint8)
    assert br.read(s, 0).head is None


def test_predicts_end_before_restart():
    dur, fps = 12_000.0, 30
    br, ep = reader(), EndPredictor(lead_ms=130)
    fired = None
    for i in range(int(dur / 1000 * fps) + fps):
        t = i * 1000 / fps
        p = (t % dur) / dur
        ev = ep.update(br.read(strip(p), t))
        if ev:
            fired = ev
            break
    assert fired is not None and fired.kind == "predicted"
    t_end_est = fired.t_ms + fired.eta_ms
    assert abs(t_end_est - dur) < 150, t_end_est


def test_no_false_end_when_bar_unreadable():
    ep = EndPredictor(lead_ms=130)
    br = reader()
    rng = np.random.default_rng(1)
    for i in range(900):
        s = rng.integers(0, 255, (H, W)).astype(np.uint8)
        assert ep.update(br.read(s, i * 33.3)) is None
