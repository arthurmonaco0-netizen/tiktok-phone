"""Local model files: download (once) and load.

MobileCLIP Core ML encoders come from Apple's Hugging Face repo
`apple/coreml-mobileclip` (Apple sample-code licence, see their README) and the
CLIP BPE tokenizer from `openai/clip-vit-base-patch32` (MIT). Nothing is
vendored in this repository: `tiktok-phone models fetch` downloads into
~/.tiktok-phone/models.
"""
from __future__ import annotations

import os
from pathlib import Path

HOME = Path(os.environ.get("TIKTOK_PHONE_HOME", Path.home() / ".tiktok-phone"))
MODELS = HOME / "models"

CLIP_REPO = "apple/coreml-mobileclip"
TOKENIZER_REPO = "openai/clip-vit-base-patch32"
VARIANTS = ("s0", "s1", "s2", "blt")


def clip_paths(variant: str = "s2") -> tuple[Path, Path]:
    return (MODELS / f"mobileclip_{variant}_image.mlpackage",
            MODELS / f"mobileclip_{variant}_text.mlpackage")


def tokenizer_path() -> Path:
    return MODELS / "clip_tokenizer.json"


def have_clip(variant: str = "s2") -> bool:
    img, txt = clip_paths(variant)
    return (img / "Manifest.json").exists() and (txt / "Manifest.json").exists() \
        and tokenizer_path().exists()


def fetch(variant: str = "s2", progress=print) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download
    MODELS.mkdir(parents=True, exist_ok=True)
    progress(f"downloading MobileCLIP-{variant.upper()} Core ML encoders from {CLIP_REPO} ...")
    snapshot_download(CLIP_REPO, local_dir=MODELS,
                      allow_patterns=[f"mobileclip_{variant}_image.mlpackage/*",
                                      f"mobileclip_{variant}_text.mlpackage/*"])
    progress(f"downloading CLIP tokenizer from {TOKENIZER_REPO} ...")
    p = hf_hub_download(TOKENIZER_REPO, "tokenizer.json", local_dir=MODELS / "_tok")
    Path(p).replace(tokenizer_path())
    progress(f"models ready in {MODELS}")
