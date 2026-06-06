"""Pydantic schemas for clinical study RAG."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Cohort metadata (LLM-extracted from each study at ingestion time)

class CohortAttributes(BaseModel):
    """The structured patient-cohort attributes the LLM extracts from a study.

    Used for patient-to-study matching at recommendation time.
    """
    intervention_class: str | None = Field(
        default=None,
        description="One of: lifestyle / pharmacotherapy_glp1 / pharmacotherapy_metformin / "
        "pharmacotherapy_sglt2 / combination / mediterranean_diet / behavioural_coaching / surgery / other",
    )
    population_summary: str | None = None
    cohort_size: int | None = None
    cohort_min_age: int | None = None
    cohort_max_age: int | None = None
    cohort_min_bmi: float | None = None
    cohort_max_bmi: float | None = None
    cohort_min_hba1c: float | None = None
    cohort_max_hba1c: float | None = None
    cohort_sex: str | None = None  # "M" | "F" | "mixed"
    primary_outcome: str | None = None
    duration_months: int | None = None
    eligibility_keywords: list[str] = Field(default_factory=list)


class StudyOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    authors: str | None
    journal: str | None
    year: int | None
    doi: str | None
    pmid: str | None
    intervention_class: str | None
    population_summary: str | None
    cohort_size: int | None
    cohort_min_age: int | None
    cohort_max_age: int | None
    cohort_min_bmi: float | None
    cohort_max_bmi: float | None
    cohort_min_hba1c: float | None
    cohort_max_hba1c: float | None
    cohort_sex: str | None
    primary_outcome: str | None
    duration_months: int | None
    eligibility_keywords: str | None
    status: str
    error_message: str | None
    chunk_count: int
    filename: str
    created_at: datetime


class StudyUploadResponse(BaseModel):
    study_id: int
    status: str
    title: str
    chunks_indexed: int
    cohort: CohortAttributes
    embedding_provider: str


# ---------------------------------------------------------------------------
# Retrieval / matching

class RetrievedChunk(BaseModel):
    """A chunk returned from the Qdrant/Chroma similarity search."""
    study_id: int
    study_title: str
    chunk_idx: int
    chunk_type: str
    page: int | None
    section: str | None
    text: str
    full_content: str | None  # for tables: the HTML
    score: float


class StudyMatch(BaseModel):
    """A study matched to a specific patient with structured fit score."""
    study_id: int
    title: str
    authors: str | None
    year: int | None
    journal: str | None
    intervention_class: str | None
    population_summary: str | None
    primary_outcome: str | None
    fit_score: float = Field(ge=0, le=1)
    fit_components: dict[str, float] = Field(default_factory=dict)
    fit_explanation: list[str] = Field(default_factory=list)
    top_chunks: list[RetrievedChunk] = Field(default_factory=list)


class PatientMatchedStudies(BaseModel):
    patient_id: int
    intervention_focus: str | None
    matches: list[StudyMatch]
    embedding_provider: str
    generated_at: str
