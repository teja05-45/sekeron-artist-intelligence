"""Category-specific capability-dimension vocabularies.

Only dimensions that actually show up in the supplied profile text or
filenames are included per-artist (we do not force every artist into every
possible dimension -- see assessment section 5). These lexicons are the
*candidate* vocabulary; capabilities.py decides, per artist, which of these
are actually present as evidence.
"""
from __future__ import annotations

import re

PHOTOGRAPHER_DIMENSIONS: dict[str, list[str]] = {
    "subject_type": [
        "portrait", "product", "food", "fashion", "event", "lifestyle",
        "architecture", "interior", "travel", "nature", "documentary",
        "community", "team", "workshop", "cafe", "café",
    ],
    "context": ["hospitality", "commercial", "small business", "editorial"],
}

MUSICIAN_DIMENSIONS: dict[str, list[str]] = {
    "genre": [
        "acoustic", "electronic", "folk", "ballad", "downtempo", "chill",
        "live electronic", "vocal", "instrumental",
    ],
    "format": ["duo", "band", "solo", "3-piece", "ensemble", "live act"],
    "instrumentation": ["vocalist", "guitarist", "guitar", "vocals"],
    "engagement_type": ["background", "headline", "performance", "ambient", "live set"],
}

VIDEO_EDITOR_DIMENSIONS: dict[str, list[str]] = {
    "editing_style": [
        "short-form", "social", "reel", "recap", "interview", "explainer",
        "cinematic", "wedding", "hospitality", "vlog", "bts",
        "music-led", "documentary", "promotional",
    ],
    "context": ["food", "travel", "corporate", "company", "creator content"],
}

DIMENSIONS_BY_CATEGORY = {
    "photographer": PHOTOGRAPHER_DIMENSIONS,
    "musician": MUSICIAN_DIMENSIONS,
    "video_editor": VIDEO_EDITOR_DIMENSIONS,
}


def extract_keyword_hits(text: str, vocab: list[str]) -> list[str]:
    """Whole-word/whole-phrase, case-insensitive match of vocab terms in free text.

    Uses \\b word boundaries so short terms like "act" do not match inside
    unrelated words like "contact" -- a real false positive found during
    testing on the supplied hirer conversation text (naive substring
    matching flagged "act" from "Contact name: Rhea").
    """
    if not text:
        return []
    lowered = text.lower()
    hits = []
    for term in vocab:
        # trailing s? tolerates simple English plurals ("event" also matches
        # "events") without opening up substring false positives.
        pattern = r"\b" + re.escape(term.lower()) + r"s?\b"
        if re.search(pattern, lowered):
            hits.append(term)
    return sorted(set(hits))

