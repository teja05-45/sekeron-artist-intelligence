"""Deterministic confidence model.

confidence.overall = 0.30*evidence_strength + 0.30*directness
                    + 0.15*consistency + 0.25*category_coverage

Where:
- evidence_strength: count of independent supporting evidence items, capped
  and normalised (diminishing returns after 4 items -> 1.0). Rationale: a
  single photo or clip is weak evidence of a general capability; 4+
  independent items is treated as saturating additional value.
- directness: evidence-status-weighted average across all evidence items for
  this artist (DIRECT=1.0, SUPPORTED=0.8, CLAIM_ONLY=0.3, CONFLICTING=0.1,
  UNKNOWN=0.0). Rewards demonstrated capability over unverified claims.
- consistency: 1.0 minus 0.15 per recorded conflict, floored at 0.0. Penalises
  identity/category conflicts and claim-vs-media contradictions.
- category_coverage: fraction of this artist's category-relevant dimensions
  (see lexicons.py) that have ANY evidence at all (claimed or demonstrated),
  PLUS whether any media of the category's primary type was supplied at all
  (e.g. video files for a video editor). This term exists specifically so a
  case with technically-flawless-but-irrelevant evidence -- e.g. a video
  editor who supplied 5 static images and zero video files -- cannot reach a
  high confidence score just because those 5 images were cleanly readable.
  Directness/evidence_strength measure evidence *quality*; coverage measures
  evidence *relevance to the claimed category*. Both matter and neither
  substitutes for the other.

This formula is intentionally simple and fully reproducible from the evidence
list alone -- no LLM is involved in computing it (see AI_USAGE.md).
"""
from __future__ import annotations

from src.intelligence.schemas import ConfidenceBreakdown, EvidenceStatus

_DIRECTNESS_WEIGHTS = {
    EvidenceStatus.DIRECT: 1.0,
    EvidenceStatus.SUPPORTED: 0.8,
    EvidenceStatus.CLAIM_ONLY: 0.3,
    EvidenceStatus.CONFLICTING: 0.1,
    EvidenceStatus.UNKNOWN: 0.0,
}

_SATURATION_ITEM_COUNT = 4
_CONFLICT_PENALTY = 0.15


def compute_confidence(
    evidence_statuses: list[EvidenceStatus],
    n_conflicts: int,
    category_coverage: float = 1.0,
) -> ConfidenceBreakdown:
    n_items = len(evidence_statuses)
    evidence_strength = min(1.0, n_items / _SATURATION_ITEM_COUNT) if n_items else 0.0

    if n_items:
        directness = sum(_DIRECTNESS_WEIGHTS[s] for s in evidence_statuses) / n_items
    else:
        directness = 0.0

    consistency = max(0.0, 1.0 - _CONFLICT_PENALTY * n_conflicts)
    coverage = max(0.0, min(1.0, category_coverage))

    overall = round(
        0.30 * evidence_strength + 0.30 * directness + 0.15 * consistency + 0.25 * coverage, 3
    )
    overall = min(1.0, max(0.0, overall))

    explanation = (
        f"{n_items} evidence item(s) -> evidence_strength={evidence_strength:.2f} "
        f"(capped at {_SATURATION_ITEM_COUNT} items); mean directness weight="
        f"{directness:.2f}; {n_conflicts} conflict(s) -> consistency={consistency:.2f}; "
        f"category-relevant coverage={coverage:.2f}; "
        f"overall = 0.30*{evidence_strength:.2f} + 0.30*{directness:.2f} + "
        f"0.15*{consistency:.2f} + 0.25*{coverage:.2f} = {overall:.3f}"
    )

    return ConfidenceBreakdown(
        evidence_strength=round(evidence_strength, 3),
        directness=round(directness, 3),
        consistency=round(consistency, 3),
        overall=overall,
        explanation=explanation,
    )
