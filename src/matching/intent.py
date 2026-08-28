"""Deterministic, rule-based hirer intent extraction.

No LLM is used here by default (an optional LLM enrichment hook exists in
src/media/llm_vision.py's sibling pattern but is not wired into intent
extraction in this version -- regex/keyword extraction proved sufficient and
fully auditable for the 4 supplied briefs). Every extracted field can be
traced back to a specific phrase in the source text.
"""
from __future__ import annotations

import re
from pathlib import Path

from src.intelligence.lexicons import DIMENSIONS_BY_CATEGORY, extract_keyword_hits
from src.intelligence.schemas import Category, HirerIntent

# --- category detection ---------------------------------------------------
_CATEGORY_SIGNALS: dict[Category, list[str]] = {
    Category.MUSICIAN: ["live music", "acoustic", "band", "musician", "performance", "pa/speakers"],
    Category.PHOTOGRAPHER: ["photographer", "photo", "photograph", "headshot", "shoot"],
    Category.VIDEO_EDITOR: ["reel", "editor", "edit", "clips", "video", "cut", "footage"],
}

# --- location gazetteer (NCR + cities appearing in supplied data) ---------
_LOCATIONS = [
    "delhi ncr", "delhi", "gurgaon", "gurugram", "noida", "south delhi",
    "mumbai", "agra", "kolkata", "ghaziabad",
]

# Same city, different names in common use (official rename vs colloquial).
# Used by scoring._context_match so "Gurgaon" (brief) and "Gurugram"
# (artist's declared location) are recognised as the same place.
LOCATION_ALIASES: dict[str, str] = {
    "gurgaon": "gurugram",
    "gurugram": "gurgaon",
}

_BUDGET_RE = re.compile(r"(?:₹|rs\.?\s*)?(\d+(?:[\.,]\d+)?)\s*[kK]\b|budget[^.\n]{0,40}")
_TIME_RANGE_RE = re.compile(r"\b\d{1,2}\s*(?:am|pm|AM|PM)\b[^.\n]{0,20}\b\d{1,2}\s*(?:am|pm|AM|PM)\b")
_URGENCY_TERMS = [
    "by friday", "next friday", "2 days", "same evening", "last minute",
    "moved forward", "asap", "first cut by", "this week",
]
_STRONG_MARKERS = ["need", "needs", "must", "only", "required"]
_NEGATIVE_MARKERS = ["don't", "dont", "do not", "not send", "without", "no ", "won't", "wont"]
_SOFT_MARKERS = ["maybe", "nice", "prefer", "would like", "ideal", "if they can", "not compulsory"]

_CANDID_TERMS = ["candid", "natural", "not.*stiff", "not the usual"]
_POSED_TERMS = ["full-team photograph", "group photo", "posed", "headshot"]

_ASSUMPTION_RULES: list[tuple[str, str]] = [
    (r"no studio", "No studio is available; the artist is expected to handle a simple, "
                    "self-sufficient lighting/location setup."),
    (r"handle a simple setup", "Artist should be comfortable working without a dedicated "
                                "studio or crew support."),
    (r"shot (everything |)on phones?", "Source material is unedited phone footage of "
                                        "inconsistent quality; the editor must find a narrative "
                                        "in raw, non-professional clips rather than reshoot."),
    (r"no stage", "Performance space is informal/small; a large-format band setup is not "
                   "realistic even if not explicitly ruled out for every case."),
    (r"venue is not final|venue.*tbd", "Lighting conditions (indoor/outdoor, flash allowed) "
                                        "are unconfirmed; an adaptable photographer is preferable."),
    (r"model is not locked", "Product-only capability is the safer requirement to match on; "
                              "model/portrait capability is a bonus, not a confirmed need."),
]


def load_brief_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


_WHATSAPP_LINE_RE = re.compile(
    r"^\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*[ap]m\s*-\s*([^:]+):\s*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)
_EMAIL_FROM_RE = re.compile(r"^From:\s*([^<\n]+)", re.IGNORECASE | re.MULTILINE)
_REPLY_MARKER_RE = re.compile(r"-{3,}\s*reply.*?-{3,}", re.IGNORECASE)

# "HH:MM  Name\nmessage text..." chat-export style (brief 02's format), where
# each speaker turn is a timestamp+name line followed by one or more message
# lines, until the next timestamp+name line.
_TIMENAME_BLOCK_RE = re.compile(
    r"^\d{1,2}:\d{2}\s+([A-Za-z][A-Za-z .]{0,30})\s*\n(.*?)(?=\n\d{1,2}:\d{2}\s+[A-Za-z]|\Z)",
    re.MULTILINE | re.DOTALL,
)


def _extract_hirer_text(text: str) -> str:
    """Best-effort isolation of the HIRER's own words, so an agency's
    clarifying question (which often contains the same vocabulary, e.g.
    "or a proper performance slot?") is not mistaken for the hirer's actual
    requirement. Falls back to the full text if no recognisable dialogue
    structure is found (e.g. third-person call notes)."""
    whatsapp_lines = [
        (m.group(1).strip(), m.group(2).strip())
        for m in _WHATSAPP_LINE_RE.finditer(text)
    ]
    if whatsapp_lines:
        hirer_speaker = whatsapp_lines[0][0]  # first speaker initiates the request
        return " ".join(msg for speaker, msg in whatsapp_lines if speaker == hirer_speaker)

    timename_blocks = [
        (m.group(1).strip(), m.group(2).strip())
        for m in _TIMENAME_BLOCK_RE.finditer(text)
    ]
    if timename_blocks:
        hirer_speaker = timename_blocks[0][0]
        return " ".join(msg for speaker, msg in timename_blocks if speaker == hirer_speaker)

    from_match = _EMAIL_FROM_RE.search(text)
    if from_match and _REPLY_MARKER_RE.search(text):
        blocks = _REPLY_MARKER_RE.split(text)
        # block 0 = original email (hirer). Subsequent blocks alternate
        # agency-question, hirer-answer, agency-question, ...
        hirer_blocks = [blocks[0]] + blocks[2::2]
        return " ".join(hirer_blocks)

    return text  # no dialogue structure detected; use full text as-is


def _detect_category(text: str) -> Category:
    lowered = text.lower()
    scores = {cat: sum(1 for kw in kws if kw in lowered) for cat, kws in _CATEGORY_SIGNALS.items()}
    return max(scores, key=scores.get)


def _detect_locations(text: str) -> list[str]:
    lowered = text.lower()
    hits = {
        loc for loc in _LOCATIONS
        if re.search(r"\b" + re.escape(loc) + r"\b", lowered)
    }
    return sorted(hits, key=len, reverse=True)[:2]


def _detect_budget(text: str) -> str | None:
    matches = re.findall(r"(\d+(?:[\.,]\d+)?)\s*[kK]\b", text)
    if matches:
        return ", ".join(f"~{m}k" for m in dict.fromkeys(matches))
    if "no fixed budget" in text.lower() or "budget shared" in text.lower():
        return "not specified"
    return None


def _detect_timing(text: str) -> str | None:
    range_match = _TIME_RANGE_RE.search(text)
    urgency = [u for u in _URGENCY_TERMS if u in text.lower()]
    parts = []
    if range_match:
        parts.append(range_match.group(0))
    if urgency:
        parts.append("urgent: " + ", ".join(urgency))
    return "; ".join(parts) if parts else None


def _split_strength(sentence: str) -> str:
    lowered = sentence.lower()
    if any(m in lowered for m in _NEGATIVE_MARKERS):
        return "negative"
    if any(m in lowered for m in _STRONG_MARKERS):
        return "explicit"
    if any(m in lowered for m in _SOFT_MARKERS):
        return "preference"
    return "preference"


def _is_negative_capability_mention(hirer_text: str, dim_name: str, term: str) -> bool:
    """Return True when a vocab term appears only in a clearly negated context."""
    lowered = hirer_text.lower()
    pattern = r"\b" + re.escape(term.lower()) + r"s?\b"
    for match in re.finditer(pattern, lowered):
        window = lowered[max(0, match.start() - 50): match.end() + 30]
        if any(m in window for m in _NEGATIVE_MARKERS):
            return True
    return False


def _detect_negative_constraints(hirer_text: str, category: Category) -> list[str]:
    negatives: list[str] = []
    vocab = DIMENSIONS_BY_CATEGORY[category.value]
    for dim_name, dim_vocab in vocab.items():
        for term in dim_vocab:
            if _is_negative_capability_mention(hirer_text, dim_name, term):
                negatives.append(f"{dim_name}:{term}")
    return sorted(set(negatives))


def _detect_format_requirements(text: str) -> list[str]:
    lowered = text.lower()
    found = []
    for term in ["vertical", "9:16", "square", "horizontal", "landscape crop", "15 sec", "30 sec"]:
        if term in lowered:
            found.append(term)
    return found


def _detect_contradiction_tension(text: str) -> list[str]:
    lowered = text.lower()
    has_candid = any(re.search(p, lowered) for p in _CANDID_TERMS)
    has_posed = any(p in lowered for p in _POSED_TERMS)
    if has_candid and has_posed:
        return [
            "Hirer asks for predominantly candid/documentary-style coverage but also "
            "explicitly wants at least one formal posed shot (e.g. full-team photo/headshots) "
            "-- not a hard contradiction, but two different photographic modes in one brief."
        ]
    return []


def _detect_assumptions(text: str) -> list[str]:
    lowered = text.lower()
    out = []
    for pattern, assumption in _ASSUMPTION_RULES:
        if re.search(pattern, lowered):
            out.append(assumption)
    return out


def _detect_unknowns(text: str) -> list[str]:
    lowered = text.lower()
    unknowns = []
    unknown_signals = {
        "checking this": "PA/speaker availability at the venue is unconfirmed.",
        "no idea if its usable": "Whether existing venue audio equipment is usable is unconfirmed.",
        "model is not locked": "Whether a model will be involved in the shoot is unconfirmed.",
        "let me confirm with marketing": "Usage-rights scope is pending internal confirmation.",
        "venue is not final": "Exact event venue is not yet finalised.",
        "we don't know the room": "Room layout and whether flash photography is permitted are unknown.",
        "speaker situation still pending": "Speaker/PA availability for the venue is still pending.",
        "could be 110, could be 130": "Exact guest count is a range, not fixed.",
        "don't know if we can legally use that song": "Legal usage rights for the event's music track are unconfirmed.",
    }
    for signal, note in unknown_signals.items():
        if signal in lowered:
            unknowns.append(note)
    return unknowns


_VERTICAL_FORMAT_TERMS = {"vertical", "9:16"}
_SQUARE_FORMAT_TERMS = {"square"}


def _format_terms_to_capabilities(category: Category, format_reqs: list[str]) -> list[str]:
    """Map free-text format requirements to the exact demonstrated-capability
    tags produced by src.intelligence.capabilities (technical/orientation
    evidence), so the brief's most concrete, verifiable ask is directly
    scoreable against real DIRECT evidence rather than left unmatched."""
    caps = []
    reqs = set(format_reqs)
    if category in (Category.VIDEO_EDITOR,) and (reqs & _VERTICAL_FORMAT_TERMS):
        caps.append("format:vertical_video_output")
    if category == Category.PHOTOGRAPHER and (reqs & _VERTICAL_FORMAT_TERMS):
        caps.append("format:portrait_image_output")
    if category == Category.PHOTOGRAPHER and (reqs & _SQUARE_FORMAT_TERMS):
        caps.append("format:square_image_output")
    return caps


def _engagement_to_audio_capability(category: Category, hirer_text: str) -> list[str]:
    """A background/ambient set vs. a headline/performance set genuinely differs
    in the dynamic range of an artist's own reference recordings -- map that
    onto the DIRECT audio_technical evidence tag so this real signal counts."""
    if category != Category.MUSICIAN:
        return []
    lowered = hirer_text.lower()
    caps = []
    if re.search(r"\bbackground\b", lowered) or re.search(r"\bambient\b", lowered):
        caps.append("audio_technical:steady/controlled")
    if re.search(r"\bheadline\b", lowered) or re.search(r"\bperformance\b", lowered) or re.search(r"\blive set\b", lowered):
        caps.append("audio_technical:dynamic/expressive")
    return caps


def merge_intent_with_follow_up(
    original: HirerIntent, follow_up_text: str, follow_up_intent: HirerIntent
) -> tuple[HirerIntent, list[str], list[str]]:
    """Merge follow-up signals onto an existing intent, superseding contradicted requirements.

    Returns (merged_intent, added_requirements, superseded_requirements).
    """
    merged_required = set(original.required_capabilities) | set(follow_up_intent.required_capabilities)
    merged_negative = sorted(set(original.negative_constraints + follow_up_intent.negative_constraints))
    superseded: list[str] = []
    lowered = follow_up_text.lower()

    if re.search(r"\bnot background\b", lowered) or "engagement_type:headline" in follow_up_intent.required_capabilities:
        for cap in ("engagement_type:background", "audio_technical:steady/controlled"):
            if cap in merged_required:
                merged_required.discard(cap)
                superseded.append(cap)

    if "audio_technical:dynamic/expressive" in follow_up_intent.required_capabilities:
        cap = "audio_technical:steady/controlled"
        if cap in merged_required:
            merged_required.discard(cap)
            superseded.append(cap)

    merged_required -= set(merged_negative)

    merged_intent = original.model_copy(update={
        "required_capabilities": sorted(merged_required),
        "explicit_constraints": sorted(set(
            original.explicit_constraints + follow_up_intent.explicit_constraints
        )),
        "preferences": sorted(set(original.preferences + follow_up_intent.preferences)),
        "negative_constraints": merged_negative,
        "format_requirements": sorted(set(
            original.format_requirements + follow_up_intent.format_requirements
        )),
        "budget_signal": follow_up_intent.budget_signal or original.budget_signal,
        "timing_signal": follow_up_intent.timing_signal or original.timing_signal,
        "location_signal": follow_up_intent.location_signal or original.location_signal,
        "unknowns": sorted(set(original.unknowns + follow_up_intent.unknowns)),
        "assumptions": sorted(set(original.assumptions + follow_up_intent.assumptions)),
    })

    added = sorted(set(merged_intent.required_capabilities) - set(original.required_capabilities))
    return merged_intent, added, sorted(set(superseded))


def extract_intent(brief_id: str, text: str) -> HirerIntent:
    category = _detect_category(text)
    hirer_text = _extract_hirer_text(text)
    vocab = DIMENSIONS_BY_CATEGORY[category.value]
    negative_constraints = _detect_negative_constraints(hirer_text, category)

    explicit: list[str] = []
    preferences: list[str] = []
    required_caps: list[str] = []

    for dim_name, dim_vocab in vocab.items():
        hits = extract_keyword_hits(hirer_text, dim_vocab)
        for term in hits:
            cap = f"{dim_name}:{term}"
            if cap in negative_constraints:
                continue
            # find a short window of text around the term to classify strength
            idx = hirer_text.lower().find(term.lower())
            window = hirer_text[max(0, idx - 60): idx + 60] if idx >= 0 else term
            strength = _split_strength(window)
            entry = f"{dim_name}: {term}"
            if strength == "explicit":
                explicit.append(entry)
            elif strength == "negative":
                negative_constraints.append(cap)
                continue
            else:
                preferences.append(entry)
            required_caps.append(cap)

    negative_constraints = sorted(set(negative_constraints))
    required_caps = [cap for cap in required_caps if cap not in negative_constraints]

    format_reqs = _detect_format_requirements(hirer_text)
    for fr in format_reqs:
        explicit.append(f"format: {fr}")
    required_caps.extend(_format_terms_to_capabilities(category, format_reqs))
    required_caps.extend(_engagement_to_audio_capability(category, hirer_text))

    # Budget/timing/location are detected on hirer_text: full text (WhatsApp
    # style) still contains raw "DD/MM/YY, H:MM pm - Name:" timestamp prefixes
    # that can bleed into a naive time-range regex; hirer_text is already
    # cleaned of that dialogue scaffolding.
    locations = _detect_locations(hirer_text)
    budget = _detect_budget(hirer_text)
    timing = _detect_timing(hirer_text)
    assumptions = _detect_assumptions(text)
    contradictions = _detect_contradiction_tension(text)
    unknowns = _detect_unknowns(text)

    if not budget:
        unknowns.append("Budget not clearly specified.")
    if not locations:
        unknowns.append("Location not clearly specified.")

    context_bits = []
    if locations:
        context_bits.append(f"Location: {', '.join(locations)}")
    if timing:
        context_bits.append(f"Timing: {timing}")
    context = "; ".join(context_bits) if context_bits else None

    return HirerIntent(
        brief_id=brief_id,
        category=category,
        explicit_constraints=sorted(set(explicit)),
        preferences=sorted(set(preferences)),
        assumptions=assumptions,
        unknowns=sorted(set(unknowns)),
        contradictions=contradictions,
        negative_constraints=negative_constraints,
        required_capabilities=sorted(set(required_caps)),
        context=context,
        format_requirements=format_reqs,
        budget_signal=budget,
        timing_signal=timing,
        location_signal=", ".join(locations) if locations else None,
    )
