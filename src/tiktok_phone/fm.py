"""Optional tie-breaker: Apple's on-device Foundation Model (no network).

Only consulted for videos whose fused score is ambiguous at the deadline, and
only on text (OCR of caption + overlay). Requires `pip install apple-fm-sdk`,
which builds against a full Xcode install, plus Apple Intelligence enabled.
If unavailable the engine runs without it.
"""
from __future__ import annotations

import asyncio
import math

from .classify import Decision


class FoundationTieBreaker:
    def __init__(self, profile, fm):
        self.p = profile
        self.fm = fm
        self.loop = asyncio.new_event_loop()

    @classmethod
    def try_create(cls, profile):
        try:
            import apple_fm_sdk as fm  # type: ignore
            ok, reason = fm.SystemLanguageModel().is_available()
            if not ok:
                return None
            return cls(profile, fm)
        except Exception:
            return None

    def refine(self, d: Decision, tev) -> Decision | None:
        n = self.p.niche
        prompt = (
            "You decide if a short video belongs to a niche. Answer only YES or NO.\n"
            f"Niche: {n.description}\nInclude: {', '.join(n.include.topics)}\n"
            f"Exclude: {', '.join(n.exclude.topics)}\n"
            f"On-screen text of the video:\n{tev.text[:800]}\nAnswer:")

        async def ask():
            s = self.fm.LanguageModelSession()
            return str(await s.respond(prompt))
        try:
            ans = self.loop.run_until_complete(asyncio.wait_for(ask(), 1.5)).strip().upper()
        except Exception:
            return None
        yes = ans.startswith("YES") or ans.startswith("SIM")
        p = 0.8 if yes else 0.2
        return Decision("watch" if yes else "skip", p, "niche", d.reasons + [f"fm:{ans[:8]}"],
                        d.text_score, d.visual_margin, d.frames)
