"""Is this video in the niche? Local, per-video, no LLM in the loop.

Evidence, cheapest first:
1. On-screen text (Vision OCR of the caption block and of overlay text):
   creators, hashtags and keywords from the profile, plus flags for ads,
   LIVE and photo carousels.
2. Pixels: MobileCLIP-S2 image embeddings (Neural Engine, ~4 ms) compared
   with the profile's visual prompts (zero-shot) and with example images
   (few-shot prototypes).
3. Optional tie-breaker: Apple's on-device Foundation Model on the OCR text.

The scores are fused into P(in niche) with a logistic function.
"""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Profile, Criteria
from .models import HOME

# TikTok's own ads. "Parceria paga" / "paid partnership" is a creator's sponsored
# post (organic content, often in niche) and is classified like any video.
AD_WORDS = ("publicidade", "patrocinado", "sponsored", "promoted", "anuncio")
# community suggestion card inside For You ("Acessar a Comunidade", "Não tenho interesse")
COMMUNITY_WORDS = ("acessar a comunid", "entrar na comunid", "join community", "join the community")
COMMUNITY_HINTS = ("nao tenho interesse", "not interested", "mais em:")
LIVE_WORDS = ("live agora", "toque para assistir", "tap to watch live", "assistir live")
CAROUSEL_RE = re.compile(r"^\s*\d{1,2}\s*/\s*\d{1,2}\s*$")
# photo posts show "creator • Foto" (pt) / "creator · Photo" (en) under the name
PHOTO_RE = re.compile(r"[•·]\s*(foto|fotos|photo|photos)\s*$", re.I)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip()


def _has(text: str, needle: str) -> bool:
    n = norm(needle)
    if not n:
        return False
    return re.search(r"(?<![\w])" + re.escape(n) + r"(?![\w])", text) is not None


@dataclass
class TextEvidence:
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    ad: bool = False
    live: bool = False
    carousel: bool = False
    community: bool = False
    text: str = ""


@dataclass
class Decision:
    label: str                 # "watch" | "skip"
    p: float                   # P(in niche)
    kind: str                  # "niche" | "ad" | "live" | "unknown" ...
    reasons: list[str]
    text_score: float
    visual_margin: float | None
    frames: int


class NicheClassifier:
    def __init__(self, profile: Profile, clip=None):
        self.p = profile
        self.clip = clip
        self.inc_txt = self.exc_txt = None
        self.inc_proto = self.exc_proto = None
        if clip is not None:
            self.inc_txt = self._prompts(profile.niche.include)
            self.exc_txt = self._prompts(profile.niche.exclude)
            self.inc_proto = self._protos(profile.niche.examples_include_dir)
            self.exc_proto = self._protos(profile.niche.examples_exclude_dir)

    # ------------------------------------------------------------ setup
    def _prompts(self, c: Criteria):
        prompts = list(c.clip_prompts) or [f"a video about {t}" for t in c.topics]
        if not prompts:
            return None
        embs = [self._text_emb(t) for t in prompts]
        return np.stack(embs)

    def _text_emb(self, text: str) -> np.ndarray:
        cache = HOME / "cache" / "clip_text"
        cache.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha1(f"{getattr(self.clip, 'variant', 's2')}|{text}".encode()).hexdigest()
        f = cache / f"{key}.npy"
        if f.exists():
            return np.load(f)
        e = self.clip.embed_text(text)
        np.save(f, e)
        return e

    def _protos(self, d):
        if not d:
            return None
        from PIL import Image
        embs = []
        for p in sorted(Path(d).expanduser().glob("*")):
            if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                continue
            img = np.asarray(Image.open(p).convert("RGB"))[..., ::-1]  # BGR
            embs.append(self.clip.embed_image(np.ascontiguousarray(img)))
        return np.stack(embs) if embs else None

    # ------------------------------------------------------------ evidence
    def text_evidence(self, lines: list[str]) -> TextEvidence:
        ev = TextEvidence()
        raw = "\n".join(lines)
        t = norm(raw)
        ev.text = raw
        ev.ad = any(_has(t, w) for w in AD_WORDS)
        ev.live = any(_has(t, w) for w in LIVE_WORDS) or any(norm(l) == "live" for l in lines[1:])
        ev.community = any(w in t for w in COMMUNITY_WORDS) or (
            _has(t, "comunidade") or _has(t, "community")) and any(_has(t, w) for w in COMMUNITY_HINTS)
        ev.carousel = any(CAROUSEL_RE.match(l) or PHOTO_RE.search(l) for l in lines)
        tags = set(re.findall(r"#([\w]+)", t))
        for sign, c in ((1, self.p.niche.include), (-1, self.p.niche.exclude)):
            for cr in c.creators:
                if _has(t, cr.lstrip("@")):
                    ev.score += 3.0 * sign
                    ev.reasons.append(f"{'+' if sign > 0 else '-'}creator:{cr}")
            for h in c.hashtags:
                if norm(h) in tags:
                    ev.score += 2.0 * sign
                    ev.reasons.append(f"{'+' if sign > 0 else '-'}#{h}")
            for k in c.keywords:
                if _has(t, k):
                    ev.score += 1.25 * sign
                    ev.reasons.append(f"{'+' if sign > 0 else '-'}kw:{k}")
        ev.score = max(-5.0, min(5.0, ev.score))
        return ev

    def visual_margin(self, embs: list[np.ndarray]) -> tuple[float | None, list[str]]:
        if not embs or self.clip is None:
            return None, []
        E = np.stack(embs)
        m, reasons = 0.0, []
        have = False
        if self.inc_txt is not None and self.exc_txt is not None:
            si = (E @ self.inc_txt.T).max(axis=1).mean()
            se = (E @ self.exc_txt.T).max(axis=1).mean()
            m += (si - se) * 45.0
            reasons.append(f"clip:{si:.3f}/{se:.3f}")
            have = True
        elif self.inc_txt is not None:
            si = (E @ self.inc_txt.T).max(axis=1).mean()
            m += (si - 0.22) * 45.0
            reasons.append(f"clip:{si:.3f}")
            have = True
        if self.inc_proto is not None:
            pi = np.sort(E @ self.inc_proto.T, axis=1)[:, -3:].mean()
            pe = np.sort(E @ self.exc_proto.T, axis=1)[:, -3:].mean() if self.exc_proto is not None else 0.55
            m += (pi - pe) * 25.0
            reasons.append(f"proto:{pi:.3f}/{pe:.3f}")
            have = True
        return (float(m) if have else None), reasons

    # ------------------------------------------------------------ fusion
    def decide(self, tev: TextEvidence, embs: list[np.ndarray], final: bool) -> Decision | None:
        """Return a Decision, or None if not confident yet and not final."""
        pol = self.p.policy
        if tev.live and pol.live != "classify":
            return Decision("watch" if pol.live == "watch" else "skip", 0.0, "live",
                            ["live"], tev.score, None, len(embs))
        if tev.ad and pol.ads != "classify":
            return Decision("watch" if pol.ads == "watch" else "skip", 0.0, "ad",
                            ["ad"], tev.score, None, len(embs))
        if tev.community:
            return Decision("skip", 0.0, "community", ["community"], tev.score, None, len(embs))
        if tev.carousel and pol.carousel in ("skip", "watch"):
            return Decision(pol.carousel, 0.5, "carousel", ["carousel"], tev.score, None, len(embs))
        vm, vreasons = self.visual_margin(embs)
        z = tev.score + (vm or 0.0)
        p = 1.0 / (1.0 + math.exp(-z))
        reasons = tev.reasons + vreasons
        sure = max(p, 1 - p) >= pol.early_skip_confidence
        if not final and not sure:
            return None
        if vm is None and not tev.reasons:
            kind = "unknown"
            label = pol.unknown if pol.unknown in ("watch", "skip") else "skip"
        else:
            kind = "niche"
            # no caption/hashtag/creator evidence at all: the image alone must be convincing
            thr = pol.threshold if tev.score > 0 else max(pol.threshold, pol.visual_only_threshold)
            label = "watch" if p >= thr else "skip"
            if label == "skip" and tev.score <= 0 and p >= pol.threshold:
                reasons = reasons + ["visual_only_weak"]
        return Decision(label, p, kind, reasons, tev.score, vm, len(embs))
