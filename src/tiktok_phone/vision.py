"""Apple Vision / Core ML on numpy frames: OCR and MobileCLIP embeddings.

Everything runs on-device (CPU/GPU/Neural Engine), no network.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import objc
import Quartz
import Vision
import CoreML
from Foundation import NSURL


# ---------------------------------------------------------------- images
def cgimage_from_bgra(img: np.ndarray):
    """CGImage from an HxWx4 BGRA (or HxW gray) uint8 numpy array (copied)."""
    if img.ndim == 2:
        h, w = img.shape
        data = np.ascontiguousarray(img).tobytes()
        cs = Quartz.CGColorSpaceCreateDeviceGray()
        prov = Quartz.CGDataProviderCreateWithData(None, data, len(data), None)
        return Quartz.CGImageCreate(w, h, 8, 8, w, cs, Quartz.kCGImageAlphaNone,
                                    prov, None, False, Quartz.kCGRenderingIntentDefault)
    h, w = img.shape[:2]
    if img.shape[2] == 3:
        img = np.dstack([img, np.full((h, w), 255, np.uint8)])
    data = np.ascontiguousarray(img).tobytes()
    cs = Quartz.CGColorSpaceCreateDeviceRGB()
    prov = Quartz.CGDataProviderCreateWithData(None, data, len(data), None)
    info = Quartz.kCGBitmapByteOrder32Little | Quartz.kCGImageAlphaNoneSkipFirst
    return Quartz.CGImageCreate(w, h, 8, 32, w * 4, cs, info, prov, None, False,
                                Quartz.kCGRenderingIntentDefault)


def crop(img: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """Crop by fractional box (x0, y0, x1, y1)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box
    return img[int(H * y0):int(H * y1), int(W * x0):int(W * x1)]


# ---------------------------------------------------------------- OCR
class OCR:
    def __init__(self, fast: bool = False, languages=("pt-BR", "en-US", "es-ES")):
        self.fast = fast
        self.languages = list(languages)

    def __call__(self, img: np.ndarray, min_conf: float = 0.3, timeout_s: float = 2.5) -> list[dict]:
        """[{text, conf, box=(x0,y0,x1,y1) fractions of img, top-left origin}]
        Raises Hung if Vision does not answer in timeout_s."""
        return call_with_timeout(lambda: self._run(img, min_conf), timeout_s)

    def _run(self, img: np.ndarray, min_conf: float) -> list[dict]:
        cg = cgimage_from_bgra(img)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast if self.fast
                                 else Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(not self.fast)
        try:
            req.setRecognitionLanguages_(self.languages)
        except Exception:
            pass
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None)
        ok, err = handler.performRequests_error_([req], None)
        if not ok:
            raise RuntimeError(f"OCR failed: {err}")
        out = []
        for obs in req.results() or []:
            cand = obs.topCandidates_(1)
            if not cand:
                continue
            c = cand[0]
            if c.confidence() < min_conf:
                continue
            bb = obs.boundingBox()
            x, y, w, h = bb.origin.x, bb.origin.y, bb.size.width, bb.size.height
            out.append({"text": str(c.string()), "conf": float(c.confidence()),
                        "box": (x, 1 - y - h, x + w, 1 - y)})
        out.sort(key=lambda o: (round(o["box"][1], 2), o["box"][0]))
        return out


# ---------------------------------------------------------------- MobileCLIP
class Hung(TimeoutError):
    """A Vision / Core ML call did not return in time (it is left running)."""


def call_with_timeout(fn, timeout_s: float):
    """Run fn() on a fresh daemon thread inside an autorelease pool. A call that
    never returns is abandoned instead of blocking the caller (Vision/Core ML
    were seen to hang forever on the Neural Engine after long sessions)."""
    box = {}

    def work():
        try:
            with objc.autorelease_pool():
                box["v"] = fn()
        except BaseException as e:  # noqa: BLE001
            box["e"] = e

    t = threading.Thread(target=work, daemon=True, name="vision-call")
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise Hung(f"vision call did not return in {timeout_s:.1f}s")
    if "e" in box:
        raise box["e"]
    return box["v"]


def _compile(path: Path, units=None):
    url = NSURL.fileURLWithPath_(str(path))
    cache = path.with_suffix(".mlmodelc")
    if not cache.exists():
        curl, err = CoreML.MLModel.compileModelAtURL_error_(url, None)
        if curl is None:
            raise RuntimeError(f"compile {path} failed: {err}")
        import shutil
        shutil.move(str(curl.path()), str(cache))
    cfg = CoreML.MLModelConfiguration.alloc().init()
    cfg.setComputeUnits_(CoreML.MLComputeUnitsAll if units is None else units)
    model, err = CoreML.MLModel.modelWithContentsOfURL_configuration_error_(
        NSURL.fileURLWithPath_(str(cache)), cfg, None)
    if model is None:
        raise RuntimeError(f"load {cache} failed: {err}")
    return model


def _multiarray_to_numpy(ma) -> np.ndarray:
    n = int(ma.count())
    shape = [int(s) for s in ma.shape()]
    dtype = ma.dataType()
    out = np.empty(n, np.float32)
    # MLMultiArray subscript access is slow; use the data pointer when available
    try:
        ptr = ma.dataPointer()
        nbytes = n * (2 if dtype == CoreML.MLMultiArrayDataTypeFloat16 else 4)
        buf = ptr.as_buffer(nbytes)
        if dtype == CoreML.MLMultiArrayDataTypeFloat16:
            out = np.frombuffer(buf, np.float16).astype(np.float32)
        else:
            out = np.frombuffer(buf, np.float32).copy()
    except Exception:
        for i in range(n):
            out[i] = ma.objectAtIndexedSubscript_(i).floatValue()
    return out.reshape(shape)


class MobileCLIP:
    """Image + text encoders. Embeddings are L2-normalized 1-D float32 arrays."""

    def __init__(self, image_pkg: Path, text_pkg: Path | None, tokenizer_json: Path | None):
        self.image_pkg = Path(image_pkg)
        self.hangs = 0
        self.image_model = _compile(self.image_pkg)
        self.vn_model = Vision.VNCoreMLModel.modelForMLModel_error_(self.image_model, None)[0]
        desc = self.image_model.modelDescription()
        self.image_input = list(desc.inputDescriptionsByName().keys())[0]
        self.image_output = list(desc.outputDescriptionsByName().keys())[0]
        cons = desc.inputDescriptionsByName()[self.image_input].imageConstraint()
        self.image_size = (int(cons.pixelsWide()), int(cons.pixelsHigh())) if cons else (256, 256)
        self.text_model = _compile(Path(text_pkg)) if text_pkg else None
        self.tok = None
        if tokenizer_json:
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(str(tokenizer_json))
        self._lock = threading.Lock()
        self.ready = True

    def embed_image(self, img: np.ndarray, timeout_s: float = 1.5) -> np.ndarray:
        if not self.ready:
            raise Hung("clip is being rebuilt after a hang")
        vn, lock = self.vn_model, self._lock

        def work():
            cg = cgimage_from_bgra(img)
            req = Vision.VNCoreMLRequest.alloc().initWithModel_(vn)
            req.setImageCropAndScaleOption_(Vision.VNImageCropAndScaleOptionCenterCrop)
            handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None)
            if not lock.acquire(timeout=timeout_s):
                raise Hung("clip lock held by a hung call")
            try:
                ok, err = handler.performRequests_error_([req], None)
            finally:
                lock.release()
            if not ok:
                raise RuntimeError(f"clip image failed: {err}")
            res = req.results()[0]
            v = _multiarray_to_numpy(res.featureValue().multiArrayValue()).reshape(-1)
            return v / (np.linalg.norm(v) + 1e-8)

        try:
            return call_with_timeout(work, timeout_s)
        except Hung:
            self._recover()
            raise

    def _recover(self):
        """After a hang: build a fresh model + lock in the background, off the
        Neural Engine, and warm it up; until then embed_image raises Hung fast."""
        self.hangs += 1
        if not self.ready:
            return
        self.ready = False

        def rebuild():
            try:
                m = _compile(self.image_pkg, CoreML.MLComputeUnitsCPUAndGPU)
                vn = Vision.VNCoreMLModel.modelForMLModel_error_(m, None)[0]
                cg = cgimage_from_bgra(np.zeros((self.image_size[1], self.image_size[0], 4), np.uint8))
                req = Vision.VNCoreMLRequest.alloc().initWithModel_(vn)
                Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(
                    cg, None).performRequests_error_([req], None)       # warm-up
                self.image_model, self.vn_model = m, vn
                self._lock = threading.Lock()
            except Exception:
                pass
            finally:
                self.ready = True

        threading.Thread(target=rebuild, daemon=True, name="clip-rebuild").start()

    def tokenize(self, text: str, ctx: int = 77) -> np.ndarray:
        enc = self.tok.encode(text)
        ids = enc.ids[:ctx]
        # the HF CLIP tokenizer already adds <|startoftext|> / <|endoftext|>
        if ids and ids[-1] != 49407:
            ids[-1] = 49407
        arr = np.zeros(ctx, np.int32)
        arr[:len(ids)] = ids
        return arr

    def embed_text(self, text: str) -> np.ndarray:
        if self.text_model is None or self.tok is None:
            raise RuntimeError("text encoder not loaded")
        ids = self.tokenize(text)
        desc = self.text_model.modelDescription()
        name = list(desc.inputDescriptionsByName().keys())[0]
        ma, err = CoreML.MLMultiArray.alloc().initWithShape_dataType_error_(
            [1, 77], CoreML.MLMultiArrayDataTypeInt32, None)
        for i, v in enumerate(ids):
            ma.setObject_atIndexedSubscript_(int(v), i)
        fv = CoreML.MLFeatureValue.featureValueWithMultiArray_(ma)
        prov, err = CoreML.MLDictionaryFeatureProvider.alloc().initWithDictionary_error_(
            {name: fv}, None)
        with self._lock:
            out, err = self.text_model.predictionFromFeatures_error_(prov, None)
        if out is None:
            raise RuntimeError(f"clip text failed: {err}")
        oname = list(desc.outputDescriptionsByName().keys())[0]
        v = _multiarray_to_numpy(out.featureValueForName_(oname).multiArrayValue()).reshape(-1)
        return v / (np.linalg.norm(v) + 1e-8)


def load_clip(variant: str = "s2", text: bool = True) -> MobileCLIP:
    from . import models
    img, txt = models.clip_paths(variant)
    m = MobileCLIP(img, txt if text else None, models.tokenizer_path() if text else None)
    m.variant = variant
    return m
