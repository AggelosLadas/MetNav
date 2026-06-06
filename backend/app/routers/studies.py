"""Clinical study RAG endpoints."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.deps import get_current_user, get_patient_for_user, require_clinician
from app.ml.profile import build_profile
from app.models.observations import Observation
from app.models.study import Study, StudyChunk
from app.models.user import User
from app.schemas.study import (
    PatientMatchedStudies,
    StudyMatch,
    StudyOut,
    StudyUploadResponse,
)
from app.services import rag as rag_lib
from app.services import study_rag

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/studies", tags=["studies"])


@router.get("", response_model=list[StudyOut])
def list_studies(
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    stmt = select(Study).order_by(Study.created_at.desc())
    return list(db.scalars(stmt).all())


@router.post("/upload", response_model=StudyUploadResponse, status_code=status.HTTP_201_CREATED)
def upload_study(
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(require_clinician)],
    file: UploadFile = File(...),
):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Studies must be uploaded as .pdf",
        )

    settings = get_settings()
    upload_dir = settings.upload_path() / "studies"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid4().hex}_{Path(file.filename).name}"
    dest = upload_dir / safe_name
    data = file.file.read()
    dest.write_bytes(data)

    study = Study(
        title=(file.filename or safe_name)[:512],
        filename=file.filename or safe_name,
        storage_path=str(dest),
        status="uploaded",
        uploaded_by_id=user.id,
    )
    db.add(study)
    db.commit()
    db.refresh(study)

    try:
        result = study_rag.ingest_study(db, study)
        db.refresh(study)
    except Exception as e:
        study.status = "failed"
        study.error_message = str(e)[:2000]
        db.commit()
        logger.exception("Study ingest failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {e}",
        ) from e

    return StudyUploadResponse(
        study_id=study.id,
        status=study.status,
        title=study.title,
        chunks_indexed=result.chunks_indexed,
        cohort={
            "intervention_class": study.intervention_class,
            "population_summary": study.population_summary,
            "cohort_size": study.cohort_size,
            "cohort_min_age": study.cohort_min_age,
            "cohort_max_age": study.cohort_max_age,
            "cohort_min_bmi": study.cohort_min_bmi,
            "cohort_max_bmi": study.cohort_max_bmi,
            "cohort_min_hba1c": study.cohort_min_hba1c,
            "cohort_max_hba1c": study.cohort_max_hba1c,
            "cohort_sex": study.cohort_sex,
            "primary_outcome": study.primary_outcome,
            "duration_months": study.duration_months,
            "eligibility_keywords": (study.eligibility_keywords or "").split(", ") if study.eligibility_keywords else [],
        },
        embedding_provider=settings.embedding_provider,
    )


@router.get("/{study_id}", response_model=StudyOut)
def get_study(
    study_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    study = db.get(Study, study_id)
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")
    return study


@router.delete("/{study_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_study(
    study_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(require_clinician)],
):
    study = db.get(Study, study_id)
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")
    # Remove vectors
    try:
        coll = rag_lib.get_studies_collection()
        chunk_ids = [c.embedding_id for c in study.chunks]
        if chunk_ids:
            coll.delete(ids=chunk_ids)
    except Exception:
        logger.exception("Failed removing study chunks from vector store")
    try:
        Path(study.storage_path).unlink(missing_ok=True)
    except OSError:
        pass
    db.delete(study)
    db.commit()


@router.post("/{study_id}/reingest", response_model=StudyUploadResponse)
def reingest_study(
    study_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(require_clinician)],
):
    study = db.get(Study, study_id)
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")
    # Remove existing chunks + vectors
    try:
        coll = rag_lib.get_studies_collection()
        ids = [c.embedding_id for c in study.chunks]
        if ids:
            coll.delete(ids=ids)
    except Exception:
        pass
    db.query(StudyChunk).filter(StudyChunk.study_id == study.id).delete()
    db.commit()

    result = study_rag.ingest_study(db, study)
    db.refresh(study)
    settings = get_settings()
    return StudyUploadResponse(
        study_id=study.id,
        status=study.status,
        title=study.title,
        chunks_indexed=result.chunks_indexed,
        cohort={
            "intervention_class": study.intervention_class,
            "population_summary": study.population_summary,
            "cohort_size": study.cohort_size,
            "cohort_min_age": study.cohort_min_age,
            "cohort_max_age": study.cohort_max_age,
            "cohort_min_bmi": study.cohort_min_bmi,
            "cohort_max_bmi": study.cohort_max_bmi,
            "cohort_min_hba1c": study.cohort_min_hba1c,
            "cohort_max_hba1c": study.cohort_max_hba1c,
            "cohort_sex": study.cohort_sex,
            "primary_outcome": study.primary_outcome,
            "duration_months": study.duration_months,
            "eligibility_keywords": (study.eligibility_keywords or "").split(", ") if study.eligibility_keywords else [],
        },
        embedding_provider=settings.embedding_provider,
    )


# ---------------------------------------------------------------------------
# Per-patient matching
# ---------------------------------------------------------------------------

matching_router = APIRouter(prefix="/api/patients/{patient_id}", tags=["studies-matching"])


@matching_router.get("/matched-studies", response_model=PatientMatchedStudies)
def matched_studies(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
    intervention: str | None = None,
    k: int = 5,
):
    patient = get_patient_for_user(user, patient_id, db)
    obs = list(db.scalars(select(Observation).where(Observation.patient_id == patient_id)).all())
    profile = build_profile(patient, obs)

    matches = study_rag.match_studies_for_patient(
        db, patient, profile, intervention_class=intervention, k=k
    )
    settings = get_settings()
    return PatientMatchedStudies(
        patient_id=patient_id,
        intervention_focus=intervention,
        matches=[StudyMatch.model_validate(m) for m in matches],
        embedding_provider=settings.embedding_provider,
        generated_at=datetime.now(tz=timezone.utc).isoformat(),
    )
