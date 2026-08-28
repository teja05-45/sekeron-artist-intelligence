"""Process a follow-up update against an existing recommendation and re-rank.

Flow: previous ranking -> parse new information -> merge into intent ->
recompute scores -> new ranking -> per-artist explanation of what changed.
"""
from __future__ import annotations

from pathlib import Path

from src.intelligence.schemas import (
    ArtistIntelligence,
    BriefRecommendation,
    RankingChange,
    ScoreComponents,
    UpdatedRecommendation,
)
from src.matching.intent import extract_intent, load_brief_text, merge_intent_with_follow_up
from src.matching.scoring import rank_artists, score_artist


def build_updated_recommendation(
    follow_up_path: Path,
    original: BriefRecommendation,
    all_artists: list[ArtistIntelligence],
) -> UpdatedRecommendation:
    follow_up_text = load_brief_text(follow_up_path)

    # Parse the follow-up with the same deterministic extractor, then merge
    # onto the original intent: new signals augment/override, nothing is lost.
    follow_up_intent = extract_intent(f"{original.brief_id}__followup", follow_up_text)

    merged_intent, added_requirements, superseded_requirements = merge_intent_with_follow_up(
        original.intent, follow_up_text, follow_up_intent
    )

    new_recommendation = rank_artists(merged_intent, all_artists, top_n=2)

    # ---- before/after comparison across the full candidate pool ----
    pool = [a for a in all_artists if a.category == original.category]
    previous_scores = {
        entry.artist_id: (entry.rank, entry.score) for entry in original.recommendations
    }
    # also compute previous scores for artists outside the original top-2, for completeness
    full_previous = {a.artist_id: score_artist(original.intent, a) for a in pool}
    full_new = {a.artist_id: score_artist(merged_intent, a) for a in pool}

    previous_ranking_full = sorted(
        full_previous.items(), key=lambda kv: kv[1].final_score, reverse=True
    )
    new_ranking_full = sorted(
        full_new.items(), key=lambda kv: kv[1].final_score, reverse=True
    )
    previous_ranking = [aid for aid, _ in previous_ranking_full]
    new_ranking = [aid for aid, _ in new_ranking_full]

    prev_rank_map = {aid: i + 1 for i, (aid, _) in enumerate(previous_ranking_full)}
    new_rank_map = {aid: i + 1 for i, (aid, _) in enumerate(new_ranking_full)}

    changes: list[RankingChange] = []
    for artist_id in previous_ranking:
        prev_components: ScoreComponents = full_previous[artist_id]
        new_components: ScoreComponents = full_new[artist_id]
        prev_rank = prev_rank_map.get(artist_id)
        new_rank = new_rank_map.get(artist_id)
        if prev_rank == new_rank and abs(prev_components.final_score - new_components.final_score) < 0.005:
            continue  # no meaningful change for this artist

        changed_components = {}
        for field_name in ("capability_match", "requirement_match", "format_fit", "evidence_strength", "context_match", "confidence"):
            delta = round(getattr(new_components, field_name) - getattr(prev_components, field_name), 3)
            if abs(delta) >= 0.005:
                changed_components[field_name] = delta

        score_delta = new_components.final_score - prev_components.final_score
        if abs(score_delta) < 0.005:
            direction = "stayed effectively unchanged"
            score_clause = (
                f"Score {direction} ({prev_components.final_score:.3f} -> "
                f"{new_components.final_score:.3f})."
            )
        else:
            direction = "improved" if score_delta > 0 else "declined"
            score_clause = (
                f"Score {direction} from {prev_components.final_score:.3f} to "
                f"{new_components.final_score:.3f} "
                f"(component changes: {changed_components or 'rounding only'})."
            )
        rank_note = ""
        if prev_rank != new_rank:
            if abs(score_delta) < 0.005:
                rank_note = (
                    f" Rank moved from #{prev_rank} to #{new_rank} purely because other "
                    f"candidates' scores changed, not because this artist's own score did."
                )
            else:
                rank_note = f" Rank moved from #{prev_rank} to #{new_rank}."
        reason = score_clause + rank_note
        changes.append(RankingChange(
            artist_id=artist_id,
            previous_rank=prev_rank,
            new_rank=new_rank,
            previous_score=prev_components.final_score,
            new_score=new_components.final_score,
            changed_components=changed_components,
            reason=reason,
        ))

    affected_requirements = added_requirements

    explanation_parts = [
        f"New information from the follow-up added/clarified requirement(s): "
        f"{', '.join(affected_requirements) if affected_requirements else '(none directly mapped to a scored dimension)'}.",
    ]
    if superseded_requirements:
        explanation_parts.append(
            "Superseded/removed requirement(s) no longer applicable after the update: "
            f"{', '.join(superseded_requirements)}."
        )
    top_before = previous_ranking[0] if previous_ranking else None
    top_after = new_ranking[0] if new_ranking else None
    if top_before != top_after:
        explanation_parts.append(
            f"Top recommendation changed from {top_before} to {top_after}."
        )
    else:
        explanation_parts.append(f"Top recommendation remains {top_after}.")
    for change in changes:
        explanation_parts.append(change.reason)

    return UpdatedRecommendation(
        brief_id=f"{original.brief_id}__update",
        based_on_recommendation=original.brief_id,
        new_information=follow_up_text.strip(),
        affected_requirements=affected_requirements,
        superseded_requirements=superseded_requirements,
        previous_ranking=previous_ranking,
        new_ranking=new_ranking,
        changes=changes,
        updated_recommendations=new_recommendation.recommendations,
        explanation=" ".join(explanation_parts),
    )
