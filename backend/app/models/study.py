"""Clinical study corpus — papers ingested via the RAG pipeline.

This is separate from the legacy guideline corpus (seeded once into the
Chroma collection ``metnav_guidelines``). Studies live in their own
Chroma collection ``metnav_studies``, indexed by BioBERT embeddings of
either chunked text or LLM-generated table summaries (the "two-
representation" design from the RAG architecture spec).
"""
from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


class Study(Base):
    __tablename__ = "studies"

    id: Mapped[int] = mapped_column(primary_key=True)

    # Bibliographic
    title: Mapped[str] = mapped_column(String(512))
    authors: Mapped[str | None] = mapped_column(String(512), nullable=True)
    journal: Mapped[str | None] = mapped_column(String(255), nullable=True)
    year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    doi: Mapped[str | None] = mapped_column(String(255), nullable=True)
    pmid: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # LLM-extracted cohort + outcome attributes (used for patient matching)
    intervention_class: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # lifestyle / pharmacotherapy_glp1 / metformin / sglt2 / combination / surgery
    population_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    cohort_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cohort_min_age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cohort_max_age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cohort_min_bmi: Mapped[float | None] = mapped_column(nullable=True)
    cohort_max_bmi: Mapped[float | None] = mapped_column(nullable=True)
    cohort_min_hba1c: Mapped[float | None] = mapped_column(nullable=True)
    cohort_max_hba1c: Mapped[float | None] = mapped_column(nullable=True)
    cohort_sex: Mapped[str | None] = mapped_column(String(16), nullable=True)  # mixed / M / F
    primary_outcome: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_months: Mapped[int | None] = mapped_column(Integer, nullable=True)
    eligibility_keywords: Mapped[str | None] = mapped_column(Text, nullable=True)  # comma-sep
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)

    # Storage / status
    filename: Mapped[str] = mapped_column(String(255))
    storage_path: Mapped[str] = mapped_column(String(1024))
    status: Mapped[str] = mapped_column(String(32), default="uploaded")
    # uploaded / parsing / chunking / embedding / ready / failed
    error_message: Mapped[str | None] = mapped_column(String(2000), nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)

    uploaded_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    chunks: Mapped[list["StudyChunk"]] = relationship(
        back_populates="study", cascade="all, delete-orphan"
    )


class StudyChunk(Base):
    __tablename__ = "study_chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    study_id: Mapped[int] = mapped_column(ForeignKey("studies.id"), index=True)

    chunk_idx: Mapped[int] = mapped_column(Integer)
    chunk_type: Mapped[str] = mapped_column(String(32), default="text")
    # "text" | "table_summary" | "title" | "abstract"
    text: Mapped[str] = mapped_column(Text)  # what gets embedded
    full_content: Mapped[str | None] = mapped_column(Text, nullable=True)
    # For table_summary chunks: the original HTML table sent to LLM at query time
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section: Mapped[str | None] = mapped_column(String(255), nullable=True)
    embedding_id: Mapped[str] = mapped_column(String(64), index=True)
    # The ID used in the vector store

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    study: Mapped["Study"] = relationship(back_populates="chunks")
