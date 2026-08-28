"""Evidence-aware scoring and ranking.

final_score = 0.30*capability_match + 0.25*requirement_match
            + 0.15*format_fit + 0.15*evidence_strength
            + 0.10*context_match + 0.05*confidence

Weight rationale (documented in README, summarised here). Required
capabilities are split into two kinds before scoring:
  - CORE capabilities: subject_type / genre / instrumentation / editing_style
    / context / engagement_type dimensions -- i.e. "what do they actually
    shoot/play/edit". This is the primary determinant of fit.
  - FORMAT capabilities: format:*/audio_technical:* -- purely technical,
    deterministically-observed signals (orientation, loudness dynamics).

This split exists because an early version of the scorer blended both into
one pool and let generic technical evidence (e.g. "some of this
architecture photographer's images happen to be portrait-oriented")
outrank a photographer whose profile explicitly claims the exact subject
matter the brief needs (e.g. product photography) but who had less
by-chance-matching format evidence. That is evidence-*aware* ranking
behaving incorrectly -- technical format confirmation should be a bonus on
top of subject-matter fit, not a substitute for it.

- capability_match (0.30): fraction of CORE required capabilities that are
  *demonstrated* (DIRECT/SUPPORTED), not merely claimed.
- requirement_match (0.25): fraction of CORE required capabilities present at
  all (claimed OR demonstrated). Catches plausible-but-under-evidenced fits.
- format_fit (0.15): fraction of FORMAT/technical required capabilities that
  are demonstrated. Deliberately smaller than capability_match+requirement_match
  combined, so "vertical video" alone can't outrank real subject-matter fit.
- evidence_strength (0.15): how directly-observed (vs merely claimed) the
  specific evidence backing the *matched core* requirements is.
- context_match (0.10): location compatibility signal. Low weight because
  location was frequently unconfirmed/unknown in the supplied briefs.
- confidence (0.05): the artist's overall deterministic confidence score, a
  small general reliability discount on the whole record.

All components and the final score are stored per-recommendation so the
system can always answer "why did A rank above B" with numbers, not vibes.
"""
from __future__ import annotations

from src.intelligence.schemas import (
    ArtistIntelligence,
    BriefRecommendation,
    EvidenceStatus,
    HirerIntent,
    RecommendationEntry,
    ScoreComponents,
)
from src.matching.intent import LOCATION_ALIASES

_WEIGHTS = {
    "capability_match": 0.30,
    "requirement_match": 0.25,
    "format_fit": 0.15,
    "evidence_strength": 0.15,
    "context_match": 0.10,
    "confidence": 0.05,
}

_FORMAT_DIM_PREFIXES = ("format:", "audio_technical:", "video_technical:", "image_technical:")


def _is_format_cap(cap: str) -> bool:
    return cap.startswith(_FORMAT_DIM_PREFIXES)


def _split_caps(required: list[str]) -> tuple[list[str], list[str]]:
    core = [c for c in required if not _is_format_cap(c)]
    fmt = [c for c in required if _is_format_cap(c)]
    return core, fmt


def _artist_capability_set(artist: ArtistIntelligence) -> set[str]:
    caps = set(artist.demonstrated_capabilities)
    for dim, terms in artist.category_dimensions.dimensions.items():
        for term in terms:
            caps.add(f"{dim}:{term}")
    return caps


def _negative_constraint_penalty(intent: HirerIntent, artist: ArtistIntelligence) -> float:
    if not intent.negative_constraints:
        return 0.0
    artist_caps = _artist_capability_set(artist)
    hits = sum(1 for neg in intent.negative_constraints if neg in artist_caps)
    if not hits:
        return 0.0
    return round(0.12 * hits, 3)


def _capability_match(intent: HirerIntent, artist: ArtistIntelligence) -> float:
    core, _ = _split_caps(intent.required_capabilities)
    if not core:
        return 0.5
    demonstrated = set(artist.demonstrated_capabilities)
    hits = sum(1 for cap in core if cap in demonstrated)
    return hits / len(core)


def _requirement_match(intent: HirerIntent, artist: ArtistIntelligence) -> float:
    core, _ = _split_caps(intent.required_capabilities)
    if not core:
        return 0.5
    all_claimed_or_demonstrated = set(artist.demonstrated_capabilities)
    for dim, terms in artist.category_dimensions.dimensions.items():
        for term in terms:
            all_claimed_or_demonstrated.add(f"{dim}:{term}")
    hits = sum(1 for cap in core if cap in all_claimed_or_demonstrated)
    return hits / len(core)


def _format_fit(intent: HirerIntent, artist: ArtistIntelligence) -> float:
    _, fmt = _split_caps(intent.required_capabilities)
    if not fmt:
        return 0.5
    demonstrated = set(artist.demonstrated_capabilities)
    hits = sum(1 for cap in fmt if cap in demonstrated)
    return hits / len(fmt)


def _relevant_evidence(intent: HirerIntent, artist: ArtistIntelligence) -> list:
    # Restricted to CORE (non-format) capabilities: format/technical directness
    # is already fully captured by format_fit (which only counts DIRECT
    # demonstrated format capabilities), so including it here would double-count.
    core, _ = _split_caps(intent.required_capabilities)
    required = set(core)
    return [e for e in artist.evidence if e.capability_supported in required]


def _evidence_strength(intent: HirerIntent, artist: ArtistIntelligence) -> float:
    relevant = _relevant_evidence(intent, artist)
    if not relevant:
        return artist.confidence.evidence_strength * 0.5  # fallback, discounted
    strong = sum(1 for e in relevant if e.evidence_status in (EvidenceStatus.DIRECT, EvidenceStatus.SUPPORTED))
    return strong / len(relevant)


def _context_match(intent: HirerIntent, artist: ArtistIntelligence) -> float:
    if not intent.location_signal:
        return 0.5  # unknown on both sides -> neutral
    if not artist.location:
        return 0.4
    loc_lower = artist.location.lower()
    for loc in intent.location_signal.split(", "):
        loc = loc.lower()
        candidates = {loc, LOCATION_ALIASES.get(loc, loc)}
        if any(c in loc_lower or loc_lower in c for c in candidates):
            return 1.0
    return 0.3


def score_artist(intent: HirerIntent, artist: ArtistIntelligence) -> ScoreComponents:
    cap = round(_capability_match(intent, artist), 3)
    req = round(_requirement_match(intent, artist), 3)
    fmt = round(_format_fit(intent, artist), 3)
    ev = round(_evidence_strength(intent, artist), 3)
    ctx = round(_context_match(intent, artist), 3)
    conf = round(artist.confidence.overall, 3)
    final = round(
        _WEIGHTS["capability_match"] * cap
        + _WEIGHTS["requirement_match"] * req
        + _WEIGHTS["format_fit"] * fmt
        + _WEIGHTS["evidence_strength"] * ev
        + _WEIGHTS["context_match"] * ctx
        + _WEIGHTS["confidence"] * conf
        - _negative_constraint_penalty(intent, artist),
        3,
    )
    final = max(0.0, final)
    return ScoreComponents(
        capability_match=cap, requirement_match=req, format_fit=fmt, evidence_strength=ev,
        context_match=ctx, confidence=conf, final_score=final,
    )


def _build_explanation(
    intent: HirerIntent, artist: ArtistIntelligence, components: ScoreComponents
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    required = set(intent.required_capabilities)
    demonstrated = set(artist.demonstrated_capabilities)
    matched_demonstrated = sorted(required & demonstrated)

    why: list[str] = []
    if matched_demonstrated:
        why.append(
            f"Demonstrated (not just claimed) capabilities matching this brief: "
            f"{', '.join(matched_demonstrated)}."
        )
    if components.evidence_strength >= 0.6:
        why.append("Evidence backing these matches is predominantly direct/supported, not claim-only.")
    if components.context_match >= 1.0:
        why.append(f"Declared location ({artist.location}) matches the brief's location signal.")

    relevant_evidence = _relevant_evidence(intent, artist)
    evidence_refs = sorted({e.source_file for e in relevant_evidence})

    all_claimed = set()
    for dim, terms in artist.category_dimensions.dimensions.items():
        for term in terms:
            all_claimed.add(f"{dim}:{term}")
    # "any info at all" = claimed/tagged OR technically demonstrated (the latter
    # includes format/technical capabilities that never went through the
    # profile-claim dimension path, e.g. format:vertical_video_output).
    any_info = all_claimed | demonstrated
    claim_only_gaps = sorted((required & all_claimed) - demonstrated)
    missing_entirely = sorted(required - any_info)

    trade_offs: list[str] = []
    if claim_only_gaps:
        trade_offs.append(
            f"Profile claims {', '.join(claim_only_gaps)} but no supplied media independently "
            f"demonstrates this."
        )
    if missing_entirely:
        trade_offs.append(
            f"No claim or evidence at all for: {', '.join(missing_entirely)}."
        )
    if intent.negative_constraints:
        artist_caps = _artist_capability_set(artist)
        violated = sorted(set(intent.negative_constraints) & artist_caps)
        if violated:
            trade_offs.append(
                f"Hirer explicitly ruled out: {', '.join(intent.negative_constraints)}; "
                f"this artist's profile/tags include {', '.join(violated)}."
            )
    if artist.data_quality_flag:
        trade_offs.append(f"Data quality flag: {artist.data_quality_flag}.")

    uncertainty = list(artist.unknowns) + list(intent.unknowns)

    if not why:
        why.append(
            "Best available match in this category, though direct evidence for the brief's "
            "specific requirements is limited (see trade-offs/uncertainty)."
        )

    assumptions_used = list(intent.assumptions)
    return why, matched_demonstrated, evidence_refs, trade_offs, uncertainty[:6]


def rank_artists(
    intent: HirerIntent, all_artists: list[ArtistIntelligence], top_n: int = 2
) -> BriefRecommendation:
    candidates = [a for a in all_artists if a.category == intent.category]
    scored = []
    for artist in candidates:
        components = score_artist(intent, artist)
        scored.append((artist, components))
    scored.sort(key=lambda pair: pair[1].final_score, reverse=True)

    entries: list[RecommendationEntry] = []
    for rank, (artist, components) in enumerate(scored[:top_n], start=1):
        why, matched, evidence_refs, trade_offs, uncertainty = _build_explanation(
            intent, artist, components
        )
        entries.append(RecommendationEntry(
            rank=rank,
            artist_id=artist.artist_id,
            canonical_name=artist.canonical_name,
            score=components.final_score,
            score_components=components,
            why_it_matches=why,
            relevant_capabilities=matched,
            evidence_references=evidence_refs,
            trade_offs=trade_offs,
            uncertainty=uncertainty,
            assumptions_used=list(intent.assumptions),
        ))

    notes = None
    if not candidates:
        notes = (
            f"No artists in the dataset belong to category '{intent.category.value}' -- "
            f"cannot produce a recommendation for this brief."
        )
    elif len(candidates) < top_n:
        notes = f"Only {len(candidates)} artist(s) available in this category."

    return BriefRecommendation(
        brief_id=intent.brief_id,
        category=intent.category,
        intent=intent,
        recommendations=entries,
        notes=notes,
    )
