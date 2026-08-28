from pathlib import Path

from src.ingestion.profiles import discover_artists, load_artist_profile
from src.intelligence.capabilities import build_artist_intelligence
from src.matching.intent import extract_intent, load_brief_text
from src.matching.questions import select_refinement_questions
from src.matching.scoring import rank_artists
from src.intelligence.schemas import Category

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


def _all_artist_intelligence():
    records = []
    for artist_id, category, folder in discover_artists(DATA_ROOT):
        profile = load_artist_profile(artist_id, category, folder)
        records.append(build_artist_intelligence(profile))
    return records


ALL_ARTISTS = _all_artist_intelligence()


def _intent_for(brief_filename: str):
    path = DATA_ROOT / "briefs" / brief_filename
    return extract_intent(path.stem, load_brief_text(path))


def test_agency_clarifying_question_not_mistaken_for_hirer_requirement():
    """Regression test: brief 01's agency asks 'or a proper performance
    slot?' -- the hirer (Rhea) answers 'mostly background'. 'performance'
    must not leak into required_capabilities as if the hirer asked for it."""
    intent = _intent_for("01_cafe_music_whatsapp.txt")
    assert "engagement_type:performance" not in intent.required_capabilities
    assert "engagement_type:background" in intent.required_capabilities


def test_substring_false_positive_not_matched():
    """Regression test: 'act' must not match inside 'Contact name: Rhea'."""
    intent = _intent_for("01_cafe_music_whatsapp.txt")
    assert "format:act" not in intent.required_capabilities
    assert not any("act" == c.split(":")[-1] for c in intent.required_capabilities if "format" in c)


def test_category_detected_correctly_for_all_briefs():
    assert _intent_for("01_cafe_music_whatsapp.txt").category == Category.MUSICIAN
    assert _intent_for("02_skincare_photography_chat.txt").category == Category.PHOTOGRAPHER
    assert _intent_for("03_vertical_video_email.txt").category == Category.VIDEO_EDITOR
    assert _intent_for("04_leadership_event_photos.txt").category == Category.PHOTOGRAPHER


def test_gurgaon_gurugram_alias_matches():
    intent = _intent_for("02_skincare_photography_chat.txt")
    from src.matching.scoring import score_artist
    kabir = next(a for a in ALL_ARTISTS if a.artist_id == "P02_Kabir_Mehta")  # location: Gurugram
    components = score_artist(intent, kabir)
    assert components.context_match == 1.0


def test_recommendation_returns_at_most_two():
    intent = _intent_for("02_skincare_photography_chat.txt")
    rec = rank_artists(intent, ALL_ARTISTS)
    assert len(rec.recommendations) <= 2
    ranks = [r.rank for r in rec.recommendations]
    assert ranks == sorted(ranks)


def test_recommendation_score_components_sum_correctly():
    intent = _intent_for("04_leadership_event_photos.txt")
    rec = rank_artists(intent, ALL_ARTISTS)
    for entry in rec.recommendations:
        c = entry.score_components
        expected = round(
            0.30 * c.capability_match + 0.25 * c.requirement_match + 0.15 * c.format_fit
            + 0.15 * c.evidence_strength + 0.10 * c.context_match + 0.05 * c.confidence,
            3,
        )
        assert abs(expected - c.final_score) < 0.01


def test_no_artists_in_category_produces_empty_recommendation_not_crash():
    from src.intelligence.schemas import HirerIntent
    fake_intent = HirerIntent(brief_id="fake", category=Category.MUSICIAN)
    rec = rank_artists(fake_intent, [a for a in ALL_ARTISTS if a.category != Category.MUSICIAN])
    assert rec.recommendations == []
    assert rec.notes is not None


def test_refinement_questions_max_two():
    for brief_file in ["01_cafe_music_whatsapp.txt", "02_skincare_photography_chat.txt",
                        "03_vertical_video_email.txt", "04_leadership_event_photos.txt"]:
        intent = _intent_for(brief_file)
        rec = rank_artists(intent, ALL_ARTISTS)
        questions = select_refinement_questions(intent, ALL_ARTISTS, rec)
        assert len(questions) <= 2


def test_refinement_questions_have_nonempty_impact_text():
    intent = _intent_for("01_cafe_music_whatsapp.txt")
    rec = rank_artists(intent, ALL_ARTISTS)
    questions = select_refinement_questions(intent, ALL_ARTISTS, rec)
    for q in questions:
        assert q.question.strip()
        assert q.why_it_matters.strip()
        assert q.expected_impact.strip()
