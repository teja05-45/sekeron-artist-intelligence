"""Pydantic schemas shared across the pipeline.

These are the contracts every module must honour. Keeping them in one place
makes validation (src/validation/outputs.py) and testing straightforward.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Category(str, Enum):
    PHOTOGRAPHER = "photographer"
    MUSICIAN = "musician"
    VIDEO_EDITOR = "video_editor"


class EvidenceStatus(str, Enum):
    DIRECT = "DIRECT"            # capability directly observable in supplied media
    SUPPORTED = "SUPPORTED"      # profile claim + corroborating media evidence
    CLAIM_ONLY = "CLAIM_ONLY"    # capability exists only as a profile claim
    UNKNOWN = "UNKNOWN"          # insufficient evidence either way
    CONFLICTING = "CONFLICTING"  # claim and evidence disagree


class MediaType(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    PROFILE_TEXT = "profile_text"


class EvidenceItem(BaseModel):
    source_file: str = Field(..., description="Exact filename as it exists on disk")
    media_type: MediaType
    observation: str
    evidence_status: EvidenceStatus
    capability_supported: str
    timestamp_start: Optional[str] = None
    timestamp_end: Optional[str] = None


class ProfileClaim(BaseModel):
    text: str
    field: str  # e.g. "category", "bio", "portfolio"


class ConflictRecord(BaseModel):
    description: str
    involved_files: list[str] = Field(default_factory=list)


class CategoryDimensions(BaseModel):
    """Free-form but validated: dimension name -> list of evidence-backed values."""
    dimensions: dict[str, list[str]] = Field(default_factory=dict)


class ConfidenceBreakdown(BaseModel):
    evidence_strength: float = Field(..., ge=0.0, le=1.0)
    directness: float = Field(..., ge=0.0, le=1.0)
    consistency: float = Field(..., ge=0.0, le=1.0)
    overall: float = Field(..., ge=0.0, le=1.0)
    explanation: str

    @field_validator("overall")
    @classmethod
    def _range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError("overall confidence must be within [0,1]")
        return v


class MediaSelectionNote(BaseModel):
    source_file: str
    media_type: MediaType
    reason: str
    sampled_at: Optional[str] = None


class ArtistIntelligence(BaseModel):
    artist_id: str
    canonical_name: str
    category: Category
    location: Optional[str] = None
    work_preference: Optional[str] = None
    profile_claims: list[ProfileClaim] = Field(default_factory=list)
    demonstrated_capabilities: list[str] = Field(default_factory=list)
    category_dimensions: CategoryDimensions
    evidence: list[EvidenceItem] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    media_selection: list[MediaSelectionNote] = Field(default_factory=list)
    confidence: ConfidenceBreakdown
    data_quality_flag: Optional[str] = None  # e.g. "incomplete_evidence"


class HirerIntent(BaseModel):
    brief_id: str
    category: Category
    explicit_constraints: list[str] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    negative_constraints: list[str] = Field(
        default_factory=list,
        description="Capabilities the hirer explicitly ruled out (e.g. 'don't send a band').",
    )
    required_capabilities: list[str] = Field(default_factory=list)
    context: Optional[str] = None
    format_requirements: list[str] = Field(default_factory=list)
    budget_signal: Optional[str] = None
    timing_signal: Optional[str] = None
    location_signal: Optional[str] = None


class ScoreComponents(BaseModel):
    capability_match: float
    requirement_match: float
    format_fit: float
    evidence_strength: float
    context_match: float
    confidence: float
    final_score: float


class RecommendationEntry(BaseModel):
    rank: int
    artist_id: str
    canonical_name: str
    score: float
    score_components: ScoreComponents
    why_it_matches: list[str]
    relevant_capabilities: list[str]
    evidence_references: list[str]
    trade_offs: list[str]
    uncertainty: list[str]
    assumptions_used: list[str]


class RefinementQuestion(BaseModel):
    question: str
    why_it_matters: str
    expected_impact: str


class BriefRecommendation(BaseModel):
    brief_id: str
    category: Category
    intent: HirerIntent
    recommendations: list[RecommendationEntry]
    refinement_questions: list[RefinementQuestion] = Field(default_factory=list, max_length=2)
    notes: Optional[str] = None


class RankingChange(BaseModel):
    artist_id: str
    previous_rank: Optional[int]
    new_rank: Optional[int]
    previous_score: Optional[float]
    new_score: Optional[float]
    changed_components: dict[str, float]
    reason: str


class UpdatedRecommendation(BaseModel):
    brief_id: str
    based_on_recommendation: str  # brief_id it updates
    new_information: str
    affected_requirements: list[str]
    superseded_requirements: list[str] = Field(
        default_factory=list,
        description="Requirements from the original brief removed because the follow-up superseded them.",
    )
    previous_ranking: list[str]
    new_ranking: list[str]
    changes: list[RankingChange]
    updated_recommendations: list[RecommendationEntry]
    explanation: str
