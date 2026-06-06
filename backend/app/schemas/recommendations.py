from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

InterventionClass = Literal[
    "lifestyle",
    "pharmacotherapy_glp1",
    "pharmacotherapy_metformin",
    "combination",
]


class FeatureContribution(BaseModel):
    feature: str
    value: float | None
    contribution: float = Field(description="Signed contribution to predicted probability")
    direction: Literal["increase", "decrease"]


class InterventionPrediction(BaseModel):
    intervention: InterventionClass
    probability_of_response: float = Field(ge=0, le=1)
    rank: int
    contributions: list[FeatureContribution] = Field(default_factory=list)
    rationale: str | None = None


class SafetyCheck(BaseModel):
    intervention: InterventionClass
    drug_interactions: list[str] = Field(default_factory=list)
    contraindications: list[str] = Field(default_factory=list)
    monitoring: list[str] = Field(default_factory=list)
    severity: Literal["none", "low", "moderate", "high"] = "none"


class EvidenceCitation(BaseModel):
    source: str
    title: str
    snippet: str
    score: float | None = None


class MatchedStudyBrief(BaseModel):
    study_id: int
    title: str
    authors: str | None = None
    year: int | None = None
    journal: str | None = None
    intervention_class: str | None = None
    population_summary: str | None = None
    primary_outcome: str | None = None
    fit_score: float = Field(ge=0, le=1)
    fit_explanation: list[str] = Field(default_factory=list)


class DataCoverage(BaseModel):
    """How much real patient data this recommendation is grounded in."""
    feature_coverage: float = Field(ge=0, le=1)
    n_observations: int
    categories_present: list[str] = Field(default_factory=list)
    categories_missing: list[str] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    patient_id: int
    archetype: str
    archetype_description: str
    predictions: list[InterventionPrediction]
    top_recommendation: InterventionPrediction
    safety: list[SafetyCheck] = Field(default_factory=list)
    citations: list[EvidenceCitation] = Field(default_factory=list)
    matched_studies: list[MatchedStudyBrief] = Field(default_factory=list)
    patient_explanation: str
    clinician_summary: str
    clinician_analysis: str | None = None  # just the LLM analysis, no safety boilerplate
    # Tight 2–3 sentence narrative explaining the SHAP contributions that
    # drove the top recommendation — displayed above the explainability
    # chart. Optional; empty/None when the dedicated LLM call fails.
    top_drivers_narrative: str | None = None
    coverage: DataCoverage | None = None
    generated_at: str
    # Cache metadata
    cached: bool = False
    cache_age_seconds: float | None = None
    generation_seconds: float | None = None
    fingerprint: str | None = None
