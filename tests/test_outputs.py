import json

import pytest

from src.validation.outputs import (
    validate_artist_intelligence,
    validate_recommendations,
    validate_updated_recommendation,
)

OUTPUTS_DIR = None  # set by fixture-like module-level lookup below

from pathlib import Path
OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


def test_artist_intelligence_file_valid():
    records = validate_artist_intelligence(OUTPUTS_DIR / "artist_intelligence.jsonl", expected_count=15)
    assert len(records) == 15


def test_artist_intelligence_unique_ids():
    records = validate_artist_intelligence(OUTPUTS_DIR / "artist_intelligence.jsonl")
    ids = [r.artist_id for r in records]
    assert len(ids) == len(set(ids))


def test_recommendations_file_valid_and_all_briefs_present():
    briefs = validate_recommendations(OUTPUTS_DIR / "recommendations.json")
    assert len(briefs) == 4
    brief_ids = {b.brief_id for b in briefs}
    assert brief_ids == {
        "01_cafe_music_whatsapp", "02_skincare_photography_chat",
        "03_vertical_video_email", "04_leadership_event_photos",
    }


def test_recommendations_respect_max_two_questions_and_picks():
    briefs = validate_recommendations(OUTPUTS_DIR / "recommendations.json")
    for b in briefs:
        assert len(b.refinement_questions) <= 2
        assert len(b.recommendations) <= 2


def test_updated_recommendation_valid():
    briefs = validate_recommendations(OUTPUTS_DIR / "recommendations.json")
    valid_ids = {b.brief_id for b in briefs}
    updates = validate_updated_recommendation(OUTPUTS_DIR / "updated_recommendation.json", valid_ids)
    assert len(updates) == 1


def test_updated_recommendation_rejects_unknown_brief_reference(tmp_path):
    bad_payload = [{
        "brief_id": "fake__update",
        "based_on_recommendation": "does_not_exist",
        "new_information": "x",
        "affected_requirements": [],
        "previous_ranking": [],
        "new_ranking": [],
        "changes": [],
        "updated_recommendations": [],
        "explanation": "x",
    }]
    bad_path = tmp_path / "bad_updated.json"
    bad_path.write_text(json.dumps(bad_payload))
    with pytest.raises(ValueError):
        validate_updated_recommendation(bad_path, valid_brief_ids={"01_cafe_music_whatsapp"})


def test_invalid_jsonl_raises_clear_error(tmp_path):
    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text('{"not": "valid artist record"}\n')
    with pytest.raises(Exception):
        validate_artist_intelligence(bad_path)


def test_malformed_json_line_raises(tmp_path):
    bad_path = tmp_path / "bad2.jsonl"
    bad_path.write_text('{"artist_id": "X", invalid json here\n')
    with pytest.raises(ValueError):
        validate_artist_intelligence(bad_path)
