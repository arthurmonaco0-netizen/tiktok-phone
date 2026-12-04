from types import SimpleNamespace
from tiktok_phone.config import Engine as EngCfg
from tiktok_phone.engine import Engine


def _fake(human=True):
    e = Engine.__new__(Engine)
    e.p = SimpleNamespace(engine=EngCfg(human_delay=human))
    e.video = None
    return e


def test_human_delay_bounds():
    e = _fake()
    for _ in range(500):
        assert 800 <= e._human_ms("skip") <= 2000
        assert 300 <= e._human_ms("end") <= 2000
    assert e._human_ms("wrap") == 0.0


def test_human_delay_off():
    assert _fake(False)._human_ms("skip") == 0.0
