"""Deterministic image evidence extraction.

Everything here is computed from pixel data with PIL, no network calls, no
LLM. This is intentionally conservative: we only claim what can be measured
(orientation, brightness/key, warm/cool tone balance, resolution). We do NOT
claim indoor/outdoor, subject identity, professionalism, or styling -- those
would be unsupported inference from pixels (see decision_note.md).

If an LLM vision provider is configured (see src/media/llm_vision.py), its
captions are treated as *additional*, separately-labelled observations, never
as a replacement for these deterministic ones.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)


@dataclass
class ImageObservation:
    source_file: str
    width: int
    height: int
    orientation: str          # "portrait" | "landscape" | "square"
    brightness_key: str       # "low-key (dark)" | "mid-key" | "high-key (bright)"
    tone_balance: str         # "warm-toned" | "cool-toned" | "neutral-toned"
    readable: bool
    error: str | None = None


def _classify_orientation(w: int, h: int) -> str:
    ratio = w / h if h else 1.0
    if abs(ratio - 1.0) < 0.05:
        return "square"
    return "landscape" if ratio > 1.0 else "portrait"


def _classify_brightness(mean_luma: float) -> str:
    if mean_luma < 85:
        return "low-key (dark)"
    if mean_luma > 170:
        return "high-key (bright)"
    return "mid-key"


def _classify_tone(mean_r: float, mean_b: float) -> str:
    diff = mean_r - mean_b
    if diff > 8:
        return "warm-toned"
    if diff < -8:
        return "cool-toned"
    return "neutral-toned"


def analyze_image(path: Path) -> ImageObservation:
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            # Downsample for fast, stable statistics.
            small = im.resize((64, 64))
            pixels = list(small.getdata())
            n = len(pixels)
            mean_r = sum(p[0] for p in pixels) / n
            mean_g = sum(p[1] for p in pixels) / n
            mean_b = sum(p[2] for p in pixels) / n
            mean_luma = 0.299 * mean_r + 0.587 * mean_g + 0.114 * mean_b

            return ImageObservation(
                source_file=path.name,
                width=w,
                height=h,
                orientation=_classify_orientation(w, h),
                brightness_key=_classify_brightness(mean_luma),
                tone_balance=_classify_tone(mean_r, mean_b),
                readable=True,
            )
    except (UnidentifiedImageError, OSError) as exc:
        logger.warning("Could not read image %s: %s", path, exc)
        return ImageObservation(
            source_file=path.name,
            width=0,
            height=0,
            orientation="unknown",
            brightness_key="unknown",
            tone_balance="unknown",
            readable=False,
            error=str(exc),
        )


def observation_sentence(obs: ImageObservation) -> str:
    if not obs.readable:
        return f"Image file could not be read/decoded ({obs.error})."
    return (
        f"{obs.orientation.capitalize()}-orientation image, {obs.brightness_key}, "
        f"{obs.tone_balance} ({obs.width}x{obs.height})."
    )
