"""Builds an ArtistIntelligence record from a profile + its media folder.

Pipeline for one artist:
  profile claims (docx)              -> ProfileClaim[]
  media files                        -> selective, bounded processing
  deterministic media observations   -> DIRECT evidence
  claim/media keyword cross-check    -> CLAIM_ONLY -> SUPPORTED upgrades
  filename provenance heuristics     -> CONFLICTING flags where relevant
  evidence list + conflicts          -> confidence.py
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from src.ingestion.profiles import ArtistProfile
from src.intelligence.confidence import compute_confidence
from src.intelligence.lexicons import DIMENSIONS_BY_CATEGORY, extract_keyword_hits
from src.intelligence.schemas import (
    ArtistIntelligence,
    CategoryDimensions,
    ConflictRecord,
    EvidenceItem,
    EvidenceStatus,
    MediaSelectionNote,
    MediaType,
)
from src.media.audio import analyze_audio, observation_sentence as audio_sentence
from src.media.image import analyze_image, observation_sentence as image_sentence
from src.media.llm_vision import caption_image_with_llm
from src.media.video import analyze_video, observation_sentence as video_sentence

logger = logging.getLogger(__name__)

_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
_VIDEO_EXT = {".mp4", ".mov"}
_AUDIO_EXT = {".wav", ".mp3"}
_SKIP_NAMES = {".ds_store"}

_MAX_IMAGES_PROCESSED = 8
_MAX_VIDEOS_PROCESSED = 6
_MAX_AUDIO_PROCESSED = 6

# Filenames matching "username-title-numericid.ext" with no ID3 tags are a
# pattern strongly associated with royalty-free stock-audio libraries
# (verified against the supplied M02/M03 files: no embedded ID3 tags at all).
_STOCK_AUDIO_FILENAME_RE = re.compile(r"^[a-z0-9_]+-[\w\-]+-\d{5,7}\.mp3$", re.IGNORECASE)


def _discover_media(folder: Path) -> dict[str, list[Path]]:
    media_dir = folder / "media"
    result: dict[str, list[Path]] = {"image": [], "video": [], "audio": []}
    if not media_dir.exists():
        return result
    for f in sorted(media_dir.iterdir()):
        if not f.is_file() or f.name.lower() in _SKIP_NAMES or f.name.startswith("."):
            continue
        ext = f.suffix.lower()
        if ext in _IMAGE_EXT:
            result["image"].append(f)
        elif ext in _VIDEO_EXT:
            result["video"].append(f)
        elif ext in _AUDIO_EXT:
            result["audio"].append(f)
    return result


def _select(files: list[Path], cap: int) -> tuple[list[Path], int]:
    """Evenly-spaced deterministic sample if over cap; returns (selected, n_skipped)."""
    if len(files) <= cap:
        return files, 0
    step = len(files) / cap
    idxs = sorted({int(i * step) for i in range(cap)})
    selected = [files[i] for i in idxs]
    return selected, len(files) - len(selected)


def build_artist_intelligence(profile: ArtistProfile) -> ArtistIntelligence:
    category_key = profile.category.value
    vocab = DIMENSIONS_BY_CATEGORY[category_key]

    media = _discover_media(profile.folder_path)
    evidence: list[EvidenceItem] = []
    media_selection: list[MediaSelectionNote] = []
    conflicts: list[ConflictRecord] = list(profile.conflicts)
    unknowns: list[str] = []

    # ---------- profile-claim keyword extraction (CLAIM_ONLY baseline) ----------
    claim_text = " ".join(
        filter(None, [profile.declared_category_text, profile.bio, *profile.portfolio_items])
    )
    dimension_matches: dict[str, dict[str, EvidenceStatus]] = {dim: {} for dim in vocab}
    for dim_name, dim_vocab in vocab.items():
        hits = extract_keyword_hits(claim_text, dim_vocab)
        for term in hits:
            dimension_matches[dim_name][term] = EvidenceStatus.CLAIM_ONLY
            evidence.append(EvidenceItem(
                source_file="profile.docx",
                media_type=MediaType.PROFILE_TEXT,
                observation=f"Profile text claims '{term}' capability (dimension: {dim_name}).",
                evidence_status=EvidenceStatus.CLAIM_ONLY,
                capability_supported=f"{dim_name}:{term}",
            ))

    # ---------- images ----------
    all_images = media["image"]
    selected_images, skipped_images = _select(all_images, _MAX_IMAGES_PROCESSED)
    orientations: list[str] = []
    for img_path in selected_images:
        obs = analyze_image(img_path)
        orientations.append(obs.orientation)
        media_selection.append(MediaSelectionNote(
            source_file=img_path.name, media_type=MediaType.IMAGE,
            reason="Deterministically sampled for technical (orientation/tone) analysis.",
        ))
        evidence.append(EvidenceItem(
            source_file=img_path.name, media_type=MediaType.IMAGE,
            observation=image_sentence(obs),
            evidence_status=EvidenceStatus.DIRECT if obs.readable else EvidenceStatus.UNKNOWN,
            capability_supported=f"image_technical:{obs.orientation}",
        ))
        # filename cross-check against claimed dimensions -> SUPPORTED upgrade
        _upgrade_via_filename(img_path.name, dimension_matches, evidence, "image")

        # Optional LLM enrichment (off by default; see src/media/llm_vision.py).
        # Additive only -- never replaces the deterministic observation above.
        llm_caption = caption_image_with_llm(img_path)
        if llm_caption is not None:
            evidence.append(EvidenceItem(
                source_file=img_path.name, media_type=MediaType.IMAGE,
                observation=(
                    f"[LLM-assisted, schema-validated] {llm_caption.subject_description}"
                    + (f" Setting: {llm_caption.setting_guess}." if llm_caption.setting_guess else "")
                ),
                evidence_status=EvidenceStatus.DIRECT,
                capability_supported="image_llm_caption",
            ))

    if skipped_images:
        media_selection.append(MediaSelectionNote(
            source_file=f"(+{skipped_images} more images)", media_type=MediaType.IMAGE,
            reason=f"{len(all_images)} images supplied; {_MAX_IMAGES_PROCESSED} representative, "
                   f"evenly-spaced images processed to bound compute. Remaining images exist on "
                   f"disk but were not individually analysed in this run.",
        ))
    if orientations:
        portrait_n = orientations.count("portrait")
        landscape_n = orientations.count("landscape")
        square_n = orientations.count("square")
        evidence.append(EvidenceItem(
            source_file=", ".join(p.name for p in selected_images),
            media_type=MediaType.IMAGE,
            observation=(
                f"Across {len(orientations)} sampled images: {portrait_n} portrait-orientation, "
                f"{landscape_n} landscape-orientation, {square_n} square-format."
            ),
            evidence_status=EvidenceStatus.DIRECT,
            capability_supported="image_format_versatility",
        ))

    # ---------- videos ----------
    all_videos = media["video"]
    selected_videos, skipped_videos = _select(all_videos, _MAX_VIDEOS_PROCESSED)
    video_orientations: list[str] = []
    durations: list[float] = []
    for vid_path in selected_videos:
        obs = analyze_video(vid_path)
        media_selection.append(MediaSelectionNote(
            source_file=vid_path.name, media_type=MediaType.VIDEO,
            reason="ffprobe metadata extraction; sampled timestamps recorded for provenance.",
            sampled_at=", ".join(obs.sampled_timestamps) if obs.sampled_timestamps else None,
        ))
        evidence.append(EvidenceItem(
            source_file=vid_path.name, media_type=MediaType.VIDEO,
            observation=video_sentence(obs),
            evidence_status=EvidenceStatus.DIRECT if obs.readable else EvidenceStatus.UNKNOWN,
            capability_supported=f"video_technical:{obs.orientation}",
            timestamp_start=obs.sampled_timestamps[0] if obs.sampled_timestamps else None,
            timestamp_end=obs.sampled_timestamps[-1] if obs.sampled_timestamps else None,
        ))
        if obs.readable:
            video_orientations.append(obs.orientation)
            if obs.duration_seconds:
                durations.append(obs.duration_seconds)
        _upgrade_via_filename(vid_path.name, dimension_matches, evidence, "video")

    if skipped_videos:
        media_selection.append(MediaSelectionNote(
            source_file=f"(+{skipped_videos} more videos)", media_type=MediaType.VIDEO,
            reason=f"{len(all_videos)} videos supplied; {_MAX_VIDEOS_PROCESSED} processed to "
                   f"bound compute (no frame-by-frame analysis is performed on any video).",
        ))
    if video_orientations:
        vert_n = video_orientations.count("vertical")
        horiz_n = video_orientations.count("horizontal")
        evidence.append(EvidenceItem(
            source_file=", ".join(p.name for p in selected_videos),
            media_type=MediaType.VIDEO,
            observation=(
                f"Across {len(video_orientations)} sampled videos: {vert_n} vertical (9:16-style), "
                f"{horiz_n} horizontal. Duration range "
                f"{min(durations):.0f}-{max(durations):.0f}s." if durations else
                f"Across {len(video_orientations)} sampled videos: {vert_n} vertical, {horiz_n} horizontal."
            ),
            evidence_status=EvidenceStatus.DIRECT,
            capability_supported="video_format_versatility",
        ))

    # ---------- audio ----------
    all_audio = media["audio"]
    selected_audio, skipped_audio = _select(all_audio, _MAX_AUDIO_PROCESSED)
    direct_audio_technical: set[str] = set()
    for aud_path in selected_audio:
        obs = analyze_audio(aud_path)
        is_stock_pattern = bool(_STOCK_AUDIO_FILENAME_RE.match(aud_path.name))
        status = EvidenceStatus.CONFLICTING if is_stock_pattern else (
            EvidenceStatus.DIRECT if obs.readable else EvidenceStatus.UNKNOWN
        )
        note = audio_sentence(obs)
        if is_stock_pattern:
            note += (
                " NOTE: filename pattern (author-title-numericID, no embedded ID3 tags) is "
                "consistent with royalty-free stock-audio library naming, not clearly a "
                "self-performed original recording. Provenance is unverified from filename alone."
            )
            conflicts.append(ConflictRecord(
                description=(
                    f"Audio file '{aud_path.name}' filename pattern suggests possible stock/"
                    f"reference-track origin rather than a confirmed self-performed recording; "
                    f"this reduces confidence in genre/performance claims tied to this file."
                ),
                involved_files=[aud_path.name],
            ))
        media_selection.append(MediaSelectionNote(
            source_file=aud_path.name, media_type=MediaType.AUDIO,
            reason="ffprobe + single-pass loudness (volumedetect) analysis.",
        ))
        evidence.append(EvidenceItem(
            source_file=aud_path.name, media_type=MediaType.AUDIO,
            observation=note,
            evidence_status=status,
            capability_supported=f"audio_technical:{obs.energy_profile}",
        ))
        if status == EvidenceStatus.DIRECT:
            direct_audio_technical.add(f"audio_technical:{obs.energy_profile}")
        if not is_stock_pattern:
            _upgrade_via_filename(aud_path.name, dimension_matches, evidence, "audio")

    if skipped_audio:
        media_selection.append(MediaSelectionNote(
            source_file=f"(+{skipped_audio} more audio files)", media_type=MediaType.AUDIO,
            reason=f"{len(all_audio)} audio files supplied; {_MAX_AUDIO_PROCESSED} processed.",
        ))

    # ---------- data completeness flag ----------
    data_quality_flag = None
    total_media = len(all_images) + len(all_videos) + len(all_audio)
    if not profile.profile_docx_found:
        data_quality_flag = "missing_profile"
        unknowns.append("No profile document was found for this artist.")
    elif category_key == "video_editor" and len(all_videos) == 0:
        data_quality_flag = "incomplete_evidence"
        unknowns.append(
            "This is a video editor, but zero video files were supplied -- only "
            f"{len(all_images)} static image(s). Video-editing capability (pacing, cuts, "
            "captions, transitions, sound sync) cannot be directly evidenced."
        )
    elif category_key == "video_editor" and len(all_videos) > 0 and not dimension_matches.get("editing_style"):
        data_quality_flag = "thin_semantic_evidence"
        unknowns.append(
            "Video files are present, but no editing-style or context dimensions could be "
            "tagged from profile text or filenames -- semantic fit for style-specific briefs "
            "relies on profile claims only."
        )
    elif total_media == 0:
        data_quality_flag = "no_media_supplied"
        unknowns.append("No media files were supplied for this artist.")

    # ---------- assemble dimension outputs + demonstrated capabilities ----------
    dims_out: dict[str, list[str]] = {}
    demonstrated: list[str] = []
    for dim_name, terms in dimension_matches.items():
        matched_terms = list(terms.keys())
        if matched_terms:
            dims_out[dim_name] = matched_terms
        else:
            unknowns.append(f"No evidence (claimed or demonstrated) for dimension '{dim_name}'.")
        for term, status in terms.items():
            if status in (EvidenceStatus.DIRECT, EvidenceStatus.SUPPORTED):
                demonstrated.append(f"{dim_name}:{term}")

    # Technical, media-only demonstrated capabilities (independent of profile claims)
    if video_orientations and video_orientations.count("vertical") > 0:
        demonstrated.append("format:vertical_video_output")
    if orientations and orientations.count("portrait") > 0:
        demonstrated.append("format:portrait_image_output")
    if orientations and orientations.count("square") > 0:
        demonstrated.append("format:square_image_output")
    demonstrated.extend(sorted(direct_audio_technical))

    # ---------- category-relevant coverage (feeds confidence.category_coverage) ----------
    # Two independent checks: (1) how many of this category's dimensions have
    # any evidence at all, and (2) whether the category's primary media type
    # was actually supplied. A video editor with zero video files fails (2)
    # regardless of how clean their unrelated images are -- this is what
    # prevents the damaged-case bug where technically-flawless-but-irrelevant
    # evidence produced a perfect confidence score.
    n_dims_total = len(vocab)
    n_dims_matched = len(dims_out)
    dimension_coverage = (n_dims_matched / n_dims_total) if n_dims_total else 1.0

    if category_key == "video_editor":
        primary_media_present = len(all_videos) > 0
    elif category_key == "musician":
        primary_media_present = (len(all_audio) > 0) or (len(all_videos) > 0)
    else:  # photographer
        primary_media_present = len(all_images) > 0

    category_coverage = 0.5 * dimension_coverage + 0.5 * (1.0 if primary_media_present else 0.0)

    evidence_statuses = [e.evidence_status for e in evidence]
    confidence = compute_confidence(
        evidence_statuses, n_conflicts=len(conflicts), category_coverage=category_coverage
    )

    return ArtistIntelligence(
        artist_id=profile.artist_id,
        canonical_name=profile.canonical_name,
        category=profile.category,
        location=profile.declared_location,
        work_preference=profile.declared_work_preference,
        profile_claims=profile.profile_claims,
        demonstrated_capabilities=sorted(set(demonstrated)),
        category_dimensions=CategoryDimensions(dimensions=dims_out),
        evidence=evidence,
        unknowns=unknowns,
        conflicts=conflicts,
        media_selection=media_selection,
        confidence=confidence,
        data_quality_flag=data_quality_flag,
    )


def _upgrade_via_filename(
    filename: str,
    dimension_matches: dict[str, dict[str, EvidenceStatus]],
    evidence: list[EvidenceItem],
    media_kind: str,
) -> None:
    """If a media filename contains a term already claimed in the profile, upgrade
    that dimension/term from CLAIM_ONLY to SUPPORTED and log the corroborating evidence."""
    lowered = filename.lower()
    for dim_name, terms in dimension_matches.items():
        for term, status in list(terms.items()):
            if status == EvidenceStatus.CLAIM_ONLY and term.lower() in lowered:
                terms[term] = EvidenceStatus.SUPPORTED
                evidence.append(EvidenceItem(
                    source_file=filename,
                    media_type=MediaType(media_kind),
                    observation=(
                        f"Filename contains '{term}', corroborating the profile's "
                        f"'{term}' claim (dimension: {dim_name})."
                    ),
                    evidence_status=EvidenceStatus.SUPPORTED,
                    capability_supported=f"{dim_name}:{term}",
                ))
