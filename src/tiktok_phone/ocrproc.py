"""Vision OCR in a child process that can be killed and replaced.

After some minutes Vision's text recognizer was seen to hang for good inside
the engine process: every later request blocked too. A hung request now costs
one timeout; the worker is killed and a fresh one is started in the background.
"""
from __future__ import annotations

import multiprocessing as mp
import threading
from multiprocessing import shared_memory
import time

import numpy as np

from .vision import Hung


SHM_BYTES = 8 * 1024 * 1024        # largest image we OCR is ~1 MB


def _worker(conn, shm_name, fast, languages):
    import os
    os.environ.setdefault("DO_NOT_TRACK", "1")
    import objc
    from .vision import OCR
    ocr = OCR(fast=fast, languages=languages)
    shm = shared_memory.SharedMemory(name=shm_name)
    conn.send(("ready", None))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        shape, min_conf = msg
        try:
            with objc.autorelease_pool():
                n = int(np.prod(shape))
                img = np.frombuffer(shm.buf, np.uint8, count=n).reshape(shape).copy()
                conn.send(("ok", ocr._run(img, min_conf)))
        except Exception as e:  # noqa: BLE001
            conn.send(("err", repr(e)))


class OCRProcess:
    """Same call signature as vision.OCR; raises Hung on timeout or while restarting."""

    def __init__(self, fast: bool = False, languages=("pt-BR", "en-US", "es-ES"),
                 start_timeout_s: float = 20.0):
        self.fast, self.languages = fast, list(languages)
        self._ctx = mp.get_context("spawn")
        self._lock = threading.Lock()
        self.restarts = 0
        self.calls = 0
        self.proc = self.conn = None
        self.ready = False
        self._start(start_timeout_s)

    # ---------------------------------------------------------------- life
    def _start(self, timeout_s: float):
        # each worker gets its own buffer: a killed worker can't scribble on the next one's
        shm = shared_memory.SharedMemory(create=True, size=SHM_BYTES)
        parent, child = self._ctx.Pipe()
        p = self._ctx.Process(target=_worker, args=(child, shm.name, self.fast, self.languages),
                              daemon=True, name="tiktok-phone-ocr")
        p.start()
        child.close()
        if not parent.poll(timeout_s):
            p.kill()
            shm.close()
            shm.unlink()
            raise RuntimeError("OCR worker did not start")
        parent.recv()
        self.proc, self.conn, self.shm, self.ready = p, parent, shm, True

    def _restart_async(self):
        old_p, old_c, old_s = self.proc, self.conn, self.shm
        self.ready = False
        self.restarts += 1
        try:
            old_p.kill()
        except Exception:
            pass
        try:
            old_c.close()
        except Exception:
            pass
        try:
            old_s.close()
            old_s.unlink()
        except Exception:
            pass

        def go():
            for _ in range(3):
                try:
                    self._start(20.0)
                    return
                except Exception:
                    time.sleep(1.0)
        threading.Thread(target=go, daemon=True, name="ocr-restart").start()

    def close(self):
        for f in (lambda: self.proc.kill(), lambda: self.conn.close(),
                  lambda: self.shm.close(), lambda: self.shm.unlink()):
            try:
                f()
            except Exception:
                pass

    # ---------------------------------------------------------------- call
    def __call__(self, img: np.ndarray, min_conf: float = 0.3, timeout_s: float = 2.5) -> list[dict]:
        if not self.ready:
            raise Hung("OCR worker restarting")
        if not self._lock.acquire(timeout=timeout_s):
            raise Hung("OCR worker busy")
        try:
            img = np.ascontiguousarray(img, dtype=np.uint8)
            if img.nbytes > SHM_BYTES:
                raise ValueError("image too large for the OCR buffer")
            np.frombuffer(self.shm.buf, np.uint8, count=img.nbytes)[:] = img.reshape(-1)
            self.conn.send((img.shape, min_conf))      # tiny message: never blocks
            if not self.conn.poll(timeout_s):
                self._restart_async()
                raise Hung(f"OCR did not answer in {timeout_s:.1f}s; worker restarted")
            kind, val = self.conn.recv()
            self.calls += 1
        except Hung:
            raise
        except (BrokenPipeError, EOFError, OSError):
            self._restart_async()
            raise Hung("OCR worker died; restarting")
        finally:
            self._lock.release()
        if kind == "err":
            raise RuntimeError(val)
        return val
