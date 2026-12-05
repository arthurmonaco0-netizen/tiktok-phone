import threading
import time

import pytest

from tiktok_phone.vision import Hung, call_with_timeout


def test_call_returns_value():
    assert call_with_timeout(lambda: 42, 1.0) == 42


def test_hung_call_is_abandoned_quickly():
    ev = threading.Event()
    t0 = time.monotonic()
    with pytest.raises(Hung):
        call_with_timeout(lambda: ev.wait(10), 0.2)
    assert time.monotonic() - t0 < 0.5
    ev.set()


def test_errors_propagate():
    with pytest.raises(ZeroDivisionError):
        call_with_timeout(lambda: 1 / 0, 1.0)
