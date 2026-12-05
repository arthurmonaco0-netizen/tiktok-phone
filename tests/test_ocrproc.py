import os
import signal
import time

import numpy as np
import pytest

from tiktok_phone.ocrproc import OCRProcess
from tiktok_phone.vision import Hung


def _img():
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (320, 120), "white")
    ImageDraw.Draw(im).text((10, 40), "TREINO 1234", fill="black")
    a = np.array(im.resize((640, 240)))[..., [2, 1, 0]]
    return np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])


def test_hung_worker_is_replaced():
    o = OCRProcess()
    try:
        img = _img()
        o(img)
        os.kill(o.proc.pid, signal.SIGSTOP)           # simulate Vision hanging for good
        t = time.monotonic()
        with pytest.raises(Hung):
            o(img, timeout_s=1.0)
        assert time.monotonic() - t < 2.0
        t = time.monotonic()
        while not o.ready and time.monotonic() - t < 20:
            time.sleep(0.05)
        assert o.ready and o.restarts == 1
        assert isinstance(o(img), list)                # the new worker answers
    finally:
        o.close()
