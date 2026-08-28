from pathlib import Path

from src.ingestion.profiles import discover_artists, load_artist_profile

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


def test_discovers_exactly_15_artists():
    artists = discover_artists(DATA_ROOT)
    assert len(artists) == 15
    ids = [a[0] for a in artists]
    assert len(set(ids)) == 15  # all unique


def test_discovers_correct_category_counts():
    artists = discover_artists(DATA_ROOT)
    from collections import Counter
    counts = Counter(cat.value for _id, cat, _folder in artists)
    assert counts["photographer"] == 5
    assert counts["musician"] == 5
    assert counts["video_editor"] == 5


def test_profile_parses_multiline_docx_paragraphs():
    """Regression test for the soft-line-break bug: some profiles store
    'Category: X\\n Location: Y\\n Work preference: Z' as a single python-docx
    paragraph. Location must still be extracted correctly."""
    artists = discover_artists(DATA_ROOT)
    folder = next(f for aid, _c, f in artists if aid == "P02_Kabir_Mehta")
    from src.intelligence.schemas import Category
    profile = load_artist_profile("P02_Kabir_Mehta", Category.PHOTOGRAPHER, folder)
    assert profile.declared_location is not None
    assert "gurugram" in profile.declared_location.lower()
    assert profile.declared_category_text is not None
    assert profile.bio is not None
    assert "product" in profile.bio.lower()


def test_missing_media_handled_gracefully(tmp_path):
    """An artist folder with no media/ subdirectory must not crash ingestion."""
    from src.intelligence.capabilities import build_artist_intelligence
    from src.ingestion.profiles import ArtistProfile
    from src.intelligence.schemas import Category

    empty_folder = tmp_path / "X99_Nobody"
    empty_folder.mkdir()
    profile = ArtistProfile(
        artist_id="X99_Nobody", category=Category.PHOTOGRAPHER, folder_path=empty_folder,
        profile_docx_found=False,
    )
    intel = build_artist_intelligence(profile)
    assert intel.data_quality_flag in ("no_media_supplied", "missing_profile")
    assert intel.evidence == [] or all(e.evidence_status.value == "UNKNOWN" for e in intel.evidence)


def test_damaged_video_editor_case_identified():
    """V04_Shivam is the designated damaged/incomplete case: a video editor
    with zero supplied video files."""
    artists = discover_artists(DATA_ROOT)
    folder = next(f for aid, _c, f in artists if aid == "V04_Shivam")
    media_dir = folder / "media"
    video_files = [f for f in media_dir.iterdir() if f.suffix.lower() in (".mp4", ".mov")] if media_dir.exists() else []
    assert len(video_files) == 0, "V04_Shivam is expected to have zero video files (the damaged case)"
