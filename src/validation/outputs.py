"""Validates the three required output files against schema + business rules.

Raises ValueError with a clear message on any failure (per assessment section
26: "the pipeline should fail clearly if required output is invalid").
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from src.intelligence.schemas import (
    ArtistIntelligence,
    BriefRecommendation,
    EvidenceStatus,
    UpdatedRecommendation,
)

logger = logging.getLogger(__name__)

EXPECTED_CATEGORIES = {"photographer", "musician", "video_editor"}


def validate_artist_intelligence(path: Path, expected_count: int | None = None) -> list[ArtistIntelligence]:
    if not path.exists():
        raise ValueError(f"Missing required output: {path}")
    records: list[ArtistIntelligence] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} invalid JSON: {exc}") from exc
            record = ArtistIntelligence.model_validate(data)
            if record.artist_id in seen_ids:
                raise ValueError(f"Duplicate artist_id in {path}: {record.artist_id}")
            seen_ids.add(record.artist_id)
            if record.category.value not in EXPECTED_CATEGORIES:
                raise ValueError(f"Invalid category for {record.artist_id}: {record.category}")
            if not (0.0 <= record.confidence.overall <= 1.0):
                raise ValueError(f"Confidence out of range for {record.artist_id}")
            for ev in record.evidence:
                if not ev.source_file:
                    raise ValueError(f"Evidence item with empty source_file for {record.artist_id}")
            records.append(record)

    if expected_count is not None and len(records) != expected_count:
        raise ValueError(
            f"Expected {expected_count} artist records, found {len(records)} in {path}"
        )
    logger.info("artist_intelligence.jsonl: %d valid records", len(records))
    return records


def _validate_evidence_references(records: list[ArtistIntelligence], data_root: Path) -> None:
    """Spot-check that evidence source_file values correspond to real files on disk
    (or are the literal 'profile.docx' / comma-joined aggregate references)."""
    from src.ingestion.profiles import discover_artists

    folder_by_id = {aid: folder for aid, _cat, folder in discover_artists(data_root)}
    for record in records:
        folder = folder_by_id.get(record.artist_id)
        if folder is None:
            continue
        media_dir = folder / "media"
        existing_names = set()
        if media_dir.exists():
            existing_names = {f.name for f in media_dir.iterdir() if f.is_file()}
        for ev in record.evidence:
            if ev.source_file == "profile.docx":
                continue
            # aggregate references are comma-joined lists of real filenames
            for name in ev.source_file.split(", "):
                if name.startswith("(+"):
                    continue  # explicit "skipped N more" marker, not a real file ref
                if name not in existing_names:
                    raise ValueError(
                        f"Fabricated/unmatched evidence reference for {record.artist_id}: "
                        f"'{name}' not found in {media_dir}"
                    )


def _demonstrated_has_valid_evidence(record: ArtistIntelligence, cap: str) -> bool:
    """Return True when a demonstrated capability has DIRECT/SUPPORTED evidence."""
    for ev in record.evidence:
        if ev.capability_supported != cap:
            continue
        if ev.evidence_status in (EvidenceStatus.DIRECT, EvidenceStatus.SUPPORTED):
            return True

    if cap.startswith("format:"):
        prefix = {
            "format:vertical_video_output": "video_technical:vertical",
            "format:portrait_image_output": "image_technical:portrait",
            "format:square_image_output": "image_technical:square",
        }.get(cap)
        if prefix:
            return any(
                ev.capability_supported == prefix
                and ev.evidence_status == EvidenceStatus.DIRECT
                for ev in record.evidence
            )
    if cap.startswith("audio_technical:"):
        return any(
            ev.capability_supported == cap and ev.evidence_status == EvidenceStatus.DIRECT
            for ev in record.evidence
        )
    return False


def validate_semantic_quality(records: list[ArtistIntelligence]) -> None:
    """Validate business rules beyond JSON schema validation."""
    for record in records:
        for cap in record.demonstrated_capabilities:
            if not _demonstrated_has_valid_evidence(record, cap):
                raise ValueError(
                    f"Demonstrated capability '{cap}' for {record.artist_id} lacks "
                    f"DIRECT/SUPPORTED evidence backing."
                )

        for ev in record.evidence:
            if ev.evidence_status in (EvidenceStatus.DIRECT, EvidenceStatus.SUPPORTED):
                if ev.capability_supported.endswith(":expert") or " expert" in ev.observation.lower():
                    raise ValueError(
                        f"Unsupported superlative in evidence for {record.artist_id}: "
                        f"{ev.observation[:80]}"
                    )


def validate_recommendations(path: Path) -> list[BriefRecommendation]:
    if not path.exists():
        raise ValueError(f"Missing required output: {path}")
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array of brief recommendations")

    briefs = [BriefRecommendation.model_validate(item) for item in data]
    for brief in briefs:
        if len(brief.refinement_questions) > 2:
            raise ValueError(f"Brief {brief.brief_id} has more than 2 refinement questions")
        if brief.recommendations and len(brief.recommendations) > 2:
            raise ValueError(f"Brief {brief.brief_id} has more than 2 recommendations")
        ranks = [r.rank for r in brief.recommendations]
        if ranks != sorted(ranks):
            raise ValueError(f"Brief {brief.brief_id} recommendation ranks are not sequential")
    logger.info("recommendations.json: %d briefs validated", len(briefs))
    return briefs


def validate_updated_recommendation(path: Path, valid_brief_ids: set[str]) -> list[UpdatedRecommendation]:
    if not path.exists():
        raise ValueError(f"Missing required output: {path}")
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array of updated recommendations")

    updates = [UpdatedRecommendation.model_validate(item) for item in data]
    for u in updates:
        if u.based_on_recommendation not in valid_brief_ids:
            raise ValueError(
                f"updated_recommendation {u.brief_id} references unknown brief "
                f"'{u.based_on_recommendation}'"
            )
    logger.info("updated_recommendation.json: %d update(s) validated", len(updates))
    return updates


def validate_all(output_dir: Path, expected_artist_count: int | None = None) -> None:
    data_root = output_dir.parent / "data"
    artist_records = validate_artist_intelligence(
        output_dir / "artist_intelligence.jsonl", expected_count=expected_artist_count
    )
    _validate_evidence_references(artist_records, data_root)
    validate_semantic_quality(artist_records)

    briefs = validate_recommendations(output_dir / "recommendations.json")
    valid_brief_ids = {b.brief_id for b in briefs}

    updated_path = output_dir / "updated_recommendation.json"
    if updated_path.exists():
        validate_updated_recommendation(updated_path, valid_brief_ids)
