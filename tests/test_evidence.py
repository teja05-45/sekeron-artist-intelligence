from pathlib import Path

from src.ingestion.profiles import discover_artists, load_artist_profile
from src.intelligence.capabilities import build_artist_intelligence
from src.intelligence.confidence import compute_confidence
from src.intelligence.schemas import EvidenceStatus

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


def _build(artist_id: str):
    artists = discover_artists(DATA_ROOT)
    artist_id_, category, folder = next(a for a in artists if a[0] == artist_id)
    profile = load_artist_profile(artist_id_, category, folder)
    return build_artist_intelligence(profile)


def test_evidence_items_reference_real_files():
    intel = _build("P02_Kabir_Mehta")
    media_dir = DATA_ROOT / "artists" / "photographers" / "P02_Kabir_Mehta" / "media"
    real_names = {f.name for f in media_dir.iterdir()}
    for ev in intel.evidence:
        if ev.source_file == "profile.docx":
            continue
        for name in ev.source_file.split(", "):
            if name.startswith("(+"):
                continue
            assert name in real_names, f"evidence references non-existent file {name}"


def test_unsupported_profile_claim_stays_claim_only():
    """A capability that exists only in profile text, with no corroborating
    media filename, must never silently become DIRECT/SUPPORTED."""
    intel = _build("P03_Leena_Thomas")  # architecture/interiors/hospitality/travel photographer
    claim_statuses = {
        e.capability_supported: e.evidence_status
        for e in intel.evidence if e.media_type.value == "profile_text"
    }
    # "architecture" is a claim with no descriptive filename evidence in this dataset
    assert claim_statuses.get("subject_type:architecture") == EvidenceStatus.CLAIM_ONLY


def test_damaged_video_editor_flagged_and_low_coverage_confidence():
    intel = _build("V04_Shivam")
    assert intel.data_quality_flag == "incomplete_evidence"
    assert any("zero video files" in u for u in intel.unknowns)
    # Confidence must be measurably lower than a fully-evidenced artist in the
    # same category (regression test for the "perfect confidence despite zero
    # relevant evidence" bug).
    other = _build("V01_Nisha_Kapoor")
    assert intel.confidence.overall < other.confidence.overall


def test_confidence_is_deterministic_and_bounded():
    breakdown = compute_confidence(
        [EvidenceStatus.DIRECT, EvidenceStatus.CLAIM_ONLY, EvidenceStatus.SUPPORTED],
        n_conflicts=1,
        category_coverage=0.5,
    )
    assert 0.0 <= breakdown.overall <= 1.0
    # Re-running with identical inputs must give an identical result (determinism).
    breakdown2 = compute_confidence(
        [EvidenceStatus.DIRECT, EvidenceStatus.CLAIM_ONLY, EvidenceStatus.SUPPORTED],
        n_conflicts=1,
        category_coverage=0.5,
    )
    assert breakdown.overall == breakdown2.overall


def test_confidence_zero_coverage_caps_score_even_with_perfect_evidence():
    """Regression test: technically-flawless evidence for the WRONG category
    should not be able to reach a near-perfect confidence score."""
    breakdown = compute_confidence(
        [EvidenceStatus.DIRECT] * 6, n_conflicts=0, category_coverage=0.0,
    )
    assert breakdown.overall <= 0.80


def test_conflict_recorded_for_mismatched_declared_id():
    """P04_Drift's profile document internally claims a different ID than the
    canonical folder ID -- this must be recorded as a conflict, not silently
    corrected or ignored."""
    intel = _build("P04_Drift")
    assert len(intel.conflicts) >= 1
    assert any("V05" in c.description for c in intel.conflicts)


def test_stock_audio_filename_pattern_flagged_as_conflicting():
    intel = _build("M03_Raghav_Sen")
    audio_evidence = [e for e in intel.evidence if e.media_type.value == "audio"]
    assert any(e.evidence_status == EvidenceStatus.CONFLICTING for e in audio_evidence)
