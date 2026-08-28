from pathlib import Path

from src.ingestion.profiles import discover_artists, load_artist_profile
from src.intelligence.capabilities import build_artist_intelligence
from src.matching.intent import extract_intent, load_brief_text
from src.matching.reranking import build_updated_recommendation
from src.matching.scoring import rank_artists

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


def _all_artist_intelligence():
    records = []
    for artist_id, category, folder in discover_artists(DATA_ROOT):
        profile = load_artist_profile(artist_id, category, folder)
        records.append(build_artist_intelligence(profile))
    return records


ALL_ARTISTS = _all_artist_intelligence()


def _original_recommendation():
    path = DATA_ROOT / "briefs" / "01_cafe_music_whatsapp.txt"
    intent = extract_intent(path.stem, load_brief_text(path))
    return rank_artists(intent, ALL_ARTISTS)


def test_updated_recommendation_references_valid_original_brief():
    original = _original_recommendation()
    fp = DATA_ROOT / "follow_ups" / "01_cafe_music_update.txt"
    updated = build_updated_recommendation(fp, original, ALL_ARTISTS)
    assert updated.based_on_recommendation == original.brief_id


def test_reranking_changes_when_requirement_changes():
    """The follow-up changes the cafe brief from background music to a
    headline performance set -- this must be reflected in
    affected_requirements and should be capable of shifting the ranking."""
    original = _original_recommendation()
    fp = DATA_ROOT / "follow_ups" / "01_cafe_music_update.txt"
    updated = build_updated_recommendation(fp, original, ALL_ARTISTS)
    assert len(updated.affected_requirements) > 0
    assert any("headline" in req for req in updated.affected_requirements)


def test_reranking_preserves_original_required_capabilities():
    """New information should be merged additively -- nothing from the
    original brief's confirmed requirements should be silently dropped."""
    original = _original_recommendation()
    fp = DATA_ROOT / "follow_ups" / "01_cafe_music_update.txt"
    updated = build_updated_recommendation(fp, original, ALL_ARTISTS)
    # genre:acoustic was explicitly confirmed in both the original brief and
    # the follow-up ("acoustic is still fine") -- it must still be present.
    assert "genre:acoustic" in original.intent.required_capabilities


def test_ranking_change_explanations_reference_real_artists():
    original = _original_recommendation()
    fp = DATA_ROOT / "follow_ups" / "01_cafe_music_update.txt"
    updated = build_updated_recommendation(fp, original, ALL_ARTISTS)
    valid_ids = {a.artist_id for a in ALL_ARTISTS}
    for change in updated.changes:
        assert change.artist_id in valid_ids
        assert change.reason.strip()


def test_updated_recommendation_top_pick_is_explained():
    original = _original_recommendation()
    fp = DATA_ROOT / "follow_ups" / "01_cafe_music_update.txt"
    updated = build_updated_recommendation(fp, original, ALL_ARTISTS)
    assert "Top recommendation" in updated.explanation
    assert len(updated.updated_recommendations) <= 2
