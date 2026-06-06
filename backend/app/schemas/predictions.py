"""Pydantic schemas for the Module 2 prediction APIs."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Profile stratification (A-E)

ArchetypeId = Literal["A", "B", "C", "D", "E", "F"]


class ProfileStratification(BaseModel):
    archetype: ArchetypeId
    name: str
    primary_driver: str
    best_intervention_class: str
    clinician_message: str
    scores: dict[str, float] = Field(default_factory=dict)
    drivers: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 2a — Baseline risk + trajectory

class TrajectoryPoint(BaseModel):
    months: int
    value: float
    lower: float
    upper: float


class TrajectoryOut(BaseModel):
    biomarker: Literal["hba1c", "weight_kg", "cv_risk_10yr", "fib4"]
    units: str
    baseline: float | None = None
    baseline_imputed: bool = False
    points: list[TrajectoryPoint]


class RiskAttribution(BaseModel):
    feature: str
    value: float
    shap: float
    direction: Literal["increase", "decrease"]
    imputed: bool = False


class BaselineRiskOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    risk_t2d_5yr: float = Field(ge=0, le=1)
    risk_cv_10yr: float = Field(ge=0, le=1)
    risk_nafld_progression: float = Field(ge=0, le=1)
    risk_ckd_progression: float = Field(ge=0, le=1)
    composite_metabolic_risk: float = Field(ge=0, le=1)
    trajectories: list[TrajectoryOut]
    top_drivers: list[RiskAttribution]
    feature_coverage: float
    coverage_by_block: dict[str, float]


# ---------------------------------------------------------------------------
# 2b — Intervention response

InterventionId = Literal[
    "lifestyle",
    "pharmacotherapy_metformin",
    "pharmacotherapy_glp1",
    "pharmacotherapy_sglt2",
    "mediterranean_diet",
    "behavioural_coaching",
    "combination",
]


class InterventionPlan(BaseModel):
    intervention: InterventionId
    duration_months: int = Field(default=6, ge=1, le=36)
    intensity: Literal["low", "moderate", "high"] = "moderate"
    notes: str | None = None


class BiomarkerDelta(BaseModel):
    biomarker: str
    units: str
    baseline: float | None = None
    baseline_imputed: bool = False
    predicted_delta: float
    predicted_value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    confidence: float = Field(ge=0, le=1)


class InterventionResponseOut(BaseModel):
    intervention: InterventionId
    duration_months: int
    deltas: list[BiomarkerDelta]
    overall_response_score: float
    propensity_score: float = Field(description="Estimated probability this plan would be assigned given the profile")
    cate_uplift_vs_lifestyle: float = Field(description="Estimated average treatment effect vs lifestyle baseline (overall_response_score units)")
    rationale: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 2c — Adherence + dropout

class AdherenceOut(BaseModel):
    intervention: InterventionId
    duration_months: int
    adherence_probability_90d: float = Field(ge=0, le=1)
    dropout_risk_180d: float = Field(ge=0, le=1)
    expected_persistence_months: float
    hazard_ratio: float
    top_risk_factors: list[RiskAttribution] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Combined module-2 response

class Module2Response(BaseModel):
    patient_id: int
    profile_coverage: float
    stratification: ProfileStratification
    baseline_risk: BaselineRiskOut
    intervention_options: list[InterventionResponseOut]
    adherence: list[AdherenceOut]
    generated_at: str
