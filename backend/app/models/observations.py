"""Observation model — one row per category snapshot per patient.

We keep the 10 metabolic categories as an enum, and stash the metric
payload in a JSON column so the schema can evolve without migrations
during prototyping. Each schema in :mod:`app.schemas.observations`
validates the shape of ``metrics`` for its category.
"""
from __future__ import annotations

import enum
from datetime import date, datetime
from typing import TYPE_CHECKING

from sqlalchemy import JSON, Date, DateTime, Enum, Float, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base

if TYPE_CHECKING:
    from app.models.documents import Document
    from app.models.patient import Patient


class ObservationCategory(str, enum.Enum):
    glycemic = "glycemic"
    nutrition = "nutrition"
    activity = "activity"
    sleep = "sleep"
    stress_mh = "stress_mh"
    vitals = "vitals"
    body_composition = "body_composition"
    adherence = "adherence"
    gut = "gut"
    environmental = "environmental"
    # Module 2 extensions: organ/lab panels + NGS
    lipids = "lipids"
    liver = "liver"
    renal = "renal"
    genomic = "genomic"
    microbiome = "microbiome"
    pharmacogenomics = "pharmacogenomics"


class Observation(Base):
    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    category: Mapped[ObservationCategory] = mapped_column(Enum(ObservationCategory), index=True)

    observed_on: Mapped[date] = mapped_column(Date, index=True)
    source: Mapped[str] = mapped_column(String(64), default="manual")  # cgm, wearable, food-app, document, manual
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)

    document_id: Mapped[int | None] = mapped_column(ForeignKey("documents.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    patient: Mapped["Patient"] = relationship(back_populates="observations")
    document: Mapped["Document | None"] = relationship(back_populates="observations")
