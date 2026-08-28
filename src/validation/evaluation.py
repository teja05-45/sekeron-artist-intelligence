"""Compute honest evaluation metrics over pipeline outputs.

Metrics are derived from actual records — nothing is fabricated to look good.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.intelligence.schemas import (
    ArtistIntelligence,
    BriefRecommendation,
    UpdatedRecommendation,
)
from src.validation.outputs import (
    _demonstrated_has_valid_evidence,
    validate_all,
    validate_semantic_quality,
)


@dataclass
class EvaluationReport:
    evidence_coverage_rate: float
    unsupported_capability_rate: float
    evidence_provenance_coverage: float
    recommendation_explainability_coverage: float
    output_validation_success: bool
    missing_evidence_rate: float
    artist_count: int
    brief_count: int
    update_count: int
    test_notes: str

    def to_dict(self) -> dict:
        return asdict(self)


def _demonstrated_has_valid_evidence(record: ArtistIntelligence, cap: str) -> bool:
    """Return True when a demonstrated capability is backed by DIRECT/SUPPORTED evidence."""
    for ev in record.evidence:
        if ev.capability_supported != cap:
            continue
        if ev.evidence_status in (EvidenceStatus.DIRECT, EvidenceStatus.SUPPORTED):
            return True
    # Aggregate technical capabilities are backed by orientation/format evidence items.
    if cap.startswith("format:"):
        prefix = {
            "format:vertical_video_output": "video_technical:vertical",
            "format:portrait_image_output": "image_technical:portrait",
            "format:square_image_output": "image_technical:square",
        }.get(cap)
        if prefix:
            return any(
                ev.capability_supported == prefix and ev.evidence_status == EvidenceStatus.DIRECT
                for ev in record.evidence
            )
    if cap.startswith("audio_technical:"):
        return any(
            ev.capability_supported == cap and ev.evidence_status == EvidenceStatus.DIRECT
            for ev in record.evidence
        )
    return False


def compute_evaluation_report(
    artist_records: list[ArtistIntelligence],
    briefs: list[BriefRecommendation],
    updates: list[UpdatedRecommendation],
    validation_ok: bool,
) -> EvaluationReport:
    demonstrated_total = 0
    demonstrated_supported = 0
    for record in artist_records:
        for cap in record.demonstrated_capabilities:
            demonstrated_total += 1
            if _demonstrated_has_valid_evidence(record, cap):
                demonstrated_supported += 1

    evidence_coverage_rate = (
        demonstrated_supported / demonstrated_total if demonstrated_total else 1.0
    )
    unsupported_capability_rate = (
        (demonstrated_total - demonstrated_supported) / demonstrated_total
        if demonstrated_total else 0.0
    )

    claim_total = 0
    claim_with_refs = 0
    explainable = 0
    explainable_total = 0
    missing_evidence = 0
    missing_total = 0

    for brief in briefs:
        for rec in brief.recommendations:
            explainable_total += 1
            has_why = bool(rec.why_it_matches)
            has_tradeoff = bool(rec.trade_offs)
            has_components = rec.score_components.final_score >= 0
            if has_why and has_tradeoff and has_components:
                explainable += 1

            claim_total += len(rec.why_it_matches) + len(rec.relevant_capabilities)
            if rec.evidence_references:
                claim_with_refs += 1
            elif rec.relevant_capabilities:
                missing_evidence += 1
            missing_total += 1

    evidence_provenance_coverage = (
        claim_with_refs / missing_total if missing_total else 1.0
    )
    recommendation_explainability_coverage = (
        explainable / explainable_total if explainable_total else 1.0
    )
    missing_evidence_rate = (
        missing_evidence / missing_total if missing_total else 0.0
    )

    return EvaluationReport(
        evidence_coverage_rate=round(evidence_coverage_rate, 4),
        unsupported_capability_rate=round(unsupported_capability_rate, 4),
        evidence_provenance_coverage=round(evidence_provenance_coverage, 4),
        recommendation_explainability_coverage=round(recommendation_explainability_coverage, 4),
        output_validation_success=validation_ok,
        missing_evidence_rate=round(missing_evidence_rate, 4),
        artist_count=len(artist_records),
        brief_count=len(briefs),
        update_count=len(updates),
        test_notes=(
            "Metrics computed from generated outputs only; see src/validation/evaluation.py."
        ),
    )


def write_evaluation_report(output_dir: Path, report: EvaluationReport) -> Path:
    path = output_dir / "evaluation_report.json"
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return path


def run_evaluation(output_dir: Path) -> EvaluationReport:
    from src.validation.outputs import (
        validate_artist_intelligence,
        validate_recommendations,
        validate_updated_recommendation,
    )

    validation_ok = True
    try:
        artist_records = validate_artist_intelligence(
            output_dir / "artist_intelligence.jsonl", expected_count=15
        )
        briefs = validate_recommendations(output_dir / "recommendations.json")
        valid_ids = {b.brief_id for b in briefs}
        updates = validate_updated_recommendation(
            output_dir / "updated_recommendation.json", valid_ids
        )
        validate_semantic_quality(artist_records)
    except ValueError:
        validation_ok = False
        raise

    report = compute_evaluation_report(artist_records, briefs, updates, validation_ok)
    write_evaluation_report(output_dir, report)
    return report
