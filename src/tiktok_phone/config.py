"""Session profile: what the niche is and how the engine should behave."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml


@dataclass
class Criteria:
    topics: list[str] = field(default_factory=list)      # free text, any language
    keywords: list[str] = field(default_factory=list)    # matched in on-screen text
    hashtags: list[str] = field(default_factory=list)    # without '#'
    creators: list[str] = field(default_factory=list)    # handles / display names
    clip_prompts: list[str] = field(default_factory=list)  # English visual prompts


@dataclass
class Niche:
    description: str = ""
    include: Criteria = field(default_factory=Criteria)
    exclude: Criteria = field(default_factory=Criteria)
    examples_include_dir: str | None = None
    examples_exclude_dir: str | None = None


@dataclass
class Policy:
    ads: str = "skip"            # skip | classify | watch
    live: str = "skip"
    carousel: str = "skip"       # photo posts/carousels have no duration
    unknown: str = "skip"        # what to do when the deadline passes undecided
    threshold: float = 0.55      # P(in niche) needed to watch
    decide_within_ms: int = 1500
    early_skip_confidence: float = 0.85   # decide before the deadline if this sure
    visual_only_threshold: float = 0.95   # P needed to watch when the text gives no niche signal
    min_likes: int = 500         # skip even in-niche videos with fewer likes (0 = off; unread count = keep)


@dataclass
class Session:
    duration_min: float = 30.0
    max_watch_s: float = 180.0
    max_watch_nobar_s: float = 60.0   # safety cap when no progress bar was ever seen


@dataclass
class Engine:
    gesture: str = "trackpad"
    gesture_duration_ms: float = 64.0
    lead_ms: float = 130.0        # fire this long before the predicted end
    observe_ends: bool = False    # benchmark: let videos loop, measure prediction error
    visual_loop: bool = True      # fallback loop detector when the bar is unreadable
    foundation_models: bool = False
    clip_variant: str = "s2"
    save_keyframes: bool = True
    # human-like pacing: the decision stays instant, the swipe waits a sampled
    # "look, think, act" time. Log-normal around the median, clipped to [min,max].
    human_delay: bool = True
    skip_ms: list = field(default_factory=lambda: [1600, 800, 2000])   # median, min, max since settle
    end_ms: list = field(default_factory=lambda: [700, 300, 2000])     # after the real end


@dataclass
class Likes:
    """Occasional likes on popular in-niche videos (double-tap on the video)."""
    enabled: bool = True
    visual_only_threshold: float = 0.95   # P needed to watch when the text gives no niche signal
    min_likes: int = 5000          # only videos with at least this many likes
    every: float = 15              # about one like per this many videos
    jitter: float = 0.5            # gap between likes is every*(1±jitter) videos
    after_s: list = field(default_factory=lambda: [2.5, 9.0])  # when in the watch to like


@dataclass
class Profile:
    account: str = ""
    niche: Niche = field(default_factory=Niche)
    policy: Policy = field(default_factory=Policy)
    session: Session = field(default_factory=Session)
    engine: Engine = field(default_factory=Engine)
    likes: Likes = field(default_factory=Likes)

    def to_dict(self):
        return asdict(self)


def _build(cls, data):
    if data is None:
        return cls()
    kw = {}
    for name, f in cls.__dataclass_fields__.items():
        if name not in data:
            continue
        v = data[name]
        t = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", "")
        sub = {"Criteria": Criteria, "Niche": Niche, "Policy": Policy,
               "Session": Session, "Engine": Engine, "Likes": Likes}.get(t)
        kw[name] = _build(sub, v) if sub else v
    unknown = set(data) - set(cls.__dataclass_fields__)
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
    return cls(**kw)


def load_profile(path_or_dict) -> Profile:
    if isinstance(path_or_dict, (str, Path)):
        data = yaml.safe_load(Path(path_or_dict).read_text()) or {}
    else:
        data = dict(path_or_dict)
    niche = data.get("niche") or {}
    ex = niche.pop("examples", None) or {}
    if ex:
        niche["examples_include_dir"] = ex.get("include_dir")
        niche["examples_exclude_dir"] = ex.get("exclude_dir")
    data["niche"] = niche
    prof = _build(Profile, data)
    for c in (prof.niche.include, prof.niche.exclude):
        c.hashtags = [h.lstrip("#") for h in c.hashtags]
    return prof
