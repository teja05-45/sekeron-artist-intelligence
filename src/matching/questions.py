"""Select up to 2 refinement questions using a lightweight expected-impact simulation.

Method
------
For every category dimension actually present across the candidate artist
pool (but NOT already locked in by the brief's required_capabilities), we
treat each term within that dimension as a plausible answer branch. We
simulate adding that term to `required_capabilities`, recompute scores for
the current candidate pool, and measure:
  (a) whether the #1 ranked artist would change, and
  (b) how much the score gap between #1 and #2 shifts.

Dimensions/questions are ranked by this simulated impact and the top 2 are
kept. If no dimension produces a rank change or a non-trivial score-gap
shift, fewer than 2 questions are returned -- we do not pad with generic
questions that wouldn't move the ranking (per the assessment's explicit
instruction).
"""
from __future__ import annotations

from src.intelligence.schemas import (
    ArtistIntelligence,
    BriefRecommendation,
    HirerIntent,
    RefinementQuestion,
)
from src.matching.scoring import score_artist

_QUESTION_TEMPLATES = {
    "genre": "Should the {category} lean more {a}, or more {b}?",
    "format": "Do you need a {a}-style setup, or would {b} work?",
    "instrumentation": "Is {a} specifically required, or is {b} acceptable too?",
    "subject_type": "Will the work need to cover {a}, or is it {b}-only?",
    "editing_style": "Should the edit lean {a}, or more {b}?",
    "context": "Is the {a} context important here, or is {b} closer to what you need?",
}

_MIN_IMPACT_SCORE_DELTA = 0.03


def _candidate_pool(intent: HirerIntent, all_artists: list[ArtistIntelligence]) -> list[ArtistIntelligence]:
    return [a for a in all_artists if a.category == intent.category]


def _current_ranking(intent: HirerIntent, pool: list[ArtistIntelligence]) -> list[tuple[str, float]]:
    scored = [(a.artist_id, score_artist(intent, a).final_score) for a in pool]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def _simulate_with_extra_capability(
    intent: HirerIntent, pool: list[ArtistIntelligence], extra_cap: str
) -> list[tuple[str, float]]:
    simulated = intent.model_copy(update={
        "required_capabilities": list(set(intent.required_capabilities + [extra_cap]))
    })
    scored = [(a.artist_id, score_artist(simulated, a).final_score) for a in pool]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def select_refinement_questions(
    intent: HirerIntent,
    all_artists: list[ArtistIntelligence],
    recommendation: BriefRecommendation,
) -> list[RefinementQuestion]:
    pool = _candidate_pool(intent, all_artists)
    if len(pool) < 2:
        return []

    baseline = _current_ranking(intent, pool)
    baseline_top = baseline[0][0]
    baseline_gap = round(baseline[0][1] - baseline[1][1], 3) if len(baseline) > 1 else 0.0

    # Collect dimension -> terms present across the pool, excluding dims already
    # fully pinned down by explicit required_capabilities.
    already_required_dims = {cap.split(":")[0] for cap in intent.required_capabilities}
    dim_terms: dict[str, set[str]] = {}
    for artist in pool:
        for dim, terms in artist.category_dimensions.dimensions.items():
            if dim in already_required_dims:
                continue
            dim_terms.setdefault(dim, set()).update(terms)

    candidates: list[tuple[float, RefinementQuestion]] = []

    for dim, terms in dim_terms.items():
        term_list = sorted(terms)
        if len(term_list) < 2:
            continue
        term_a, term_b = term_list[0], term_list[1]
        cap_a = f"{dim}:{term_a}"
        cap_b = f"{dim}:{term_b}"

        rank_a = _simulate_with_extra_capability(intent, pool, cap_a)
        rank_b = _simulate_with_extra_capability(intent, pool, cap_b)

        top_a = rank_a[0][0]
        top_b = rank_b[0][0]
        gap_a = round(rank_a[0][1] - rank_a[1][1], 3) if len(rank_a) > 1 else 0.0
        gap_b = round(rank_b[0][1] - rank_b[1][1], 3) if len(rank_b) > 1 else 0.0

        rank_flips = int(top_a != baseline_top) + int(top_b != baseline_top) + int(top_a != top_b)
        gap_shift = max(abs(gap_a - baseline_gap), abs(gap_b - baseline_gap))

        impact_score = rank_flips * 1.0 + gap_shift
        if rank_flips == 0 and gap_shift < _MIN_IMPACT_SCORE_DELTA:
            continue  # this dimension would not meaningfully move the ranking

        template = _QUESTION_TEMPLATES.get(dim, "Do you need {a} or {b} specifically?")
        question_text = template.format(category=intent.category.value.replace("_", " "), a=term_a, b=term_b)

        if top_a != baseline_top or top_b != baseline_top:
            mover = top_a if top_a != baseline_top else top_b
            impact_text = (
                f"Confirming '{term_a}' vs '{term_b}' could move {mover} into the #1 spot "
                f"(currently {baseline_top})."
            )
        else:
            impact_text = (
                f"Confirming '{term_a}' vs '{term_b}' shifts the score gap between #1 and #2 "
                f"by up to {gap_shift:.2f}, without changing the #1 pick."
            )

        why = (
            f"'{dim}' is not explicitly confirmed in the brief, and the candidate pool splits "
            f"on this dimension ({term_a} vs {term_b}), so the answer is decision-relevant."
        )

        candidates.append((impact_score, RefinementQuestion(
            question=question_text, why_it_matters=why, expected_impact=impact_text,
        )))

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return [q for _, q in candidates[:2]]
