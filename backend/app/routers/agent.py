"""Agent recommendation endpoint with per-patient input-fingerprint cache.

The agent flow takes 1-2+ minutes because it invokes multiple LLM roles
plus Module 2 inference + RAG + study matching. We cache its full
response per patient and re-run only when something the agent actually
reads changes:

* patient demographics (id, sex, DOB, height, updated_at)
* every observation row (id, category, observed_on, source, confidence,
  metrics)
* the ready-study corpus signature (so newly uploaded studies bust the
  cache for everyone)

Cache invalidation is automatic — there's no TTL. Clients can force a
fresh run with ``?force=true``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import date as _date, datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user, get_patient_for_user
from app.models.observations import Observation
from app.models.patient import Patient
from app.models.recommendation_cache import RecommendationCache
from app.models.study import Study
from app.models.user import User
from app.schemas.recommendations import RecommendationResponse
from app.services.agent_graph import run_recommendation

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/patients/{patient_id}/agent", tags=["agent"])


def _to_utc(dt: datetime | None) -> datetime | None:
    """Treat a naive datetime as UTC so subtraction with ``datetime.now(tz=utc)``
    works regardless of whether the backing store kept tzinfo.
    SQLite drops tzinfo on read in some drivers; this normalises both
    sides to UTC-aware.
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _study_signature(db: Session) -> str:
    """Digest of the ready-study corpus. Bumps when studies are
    uploaded, re-ingested, or deleted."""
    rows = db.execute(
        select(Study.id, Study.chunk_count, Study.status).order_by(Study.id)
    ).all()
    payload = [
        {"id": r[0], "chunks": int(r[1] or 0), "status": str(r[2] or "")}
        for r in rows
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _fingerprint(patient: Patient, observations: list[Observation], study_sig: str) -> str:
    """Stable hash of every input the agent reads."""
    payload = {
        "patient": {
            "id": patient.id,
            "sex": patient.sex,
            "dob": patient.date_of_birth.isoformat() if patient.date_of_birth else None,
            "height_cm": patient.height_cm,
            # updated_at catches notes/demographic edits that don't
            # change the other fields directly.
            "updated_at": patient.updated_at.isoformat() if patient.updated_at else None,
        },
        "observations": sorted(
            (
                {
                    "id": o.id,
                    "category": o.category.value,
                    "observed_on": o.observed_on.isoformat() if o.observed_on else None,
                    "source": o.source,
                    "confidence": round(float(o.confidence or 0), 4),
                    "metrics": o.metrics or {},
                }
                for o in observations
            ),
            key=lambda r: r["id"],
        ),
        "study_signature": study_sig,
    }
    canon = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canon.encode()).hexdigest()


@router.post("/recommendation", response_model=RecommendationResponse)
def recommendation(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
    force: bool = False,
) -> RecommendationResponse:
    patient = get_patient_for_user(user, patient_id, db)
    obs = list(
        db.scalars(select(Observation).where(Observation.patient_id == patient_id)).all()
    )
    if not obs:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No observations for this patient — upload data first.",
        )

    fingerprint = _fingerprint(patient, obs, _study_signature(db))

    # --- Cache hit? ---
    if not force:
        cached = (
            db.query(RecommendationCache)
            .filter(
                RecommendationCache.patient_id == patient_id,
                RecommendationCache.fingerprint == fingerprint,
            )
            .first()
        )
        if cached:
            try:
                resp_data = json.loads(cached.response_json)
            except Exception:
                resp_data = None
            if resp_data:
                cached.used_at = datetime.now(tz=timezone.utc)
                db.commit()
                created_utc = _to_utc(cached.created_at) or datetime.now(tz=timezone.utc)
                age = (datetime.now(tz=timezone.utc) - created_utc).total_seconds()
                resp_data.update(
                    {
                        "cached": True,
                        "cache_age_seconds": round(age, 1),
                        "generation_seconds": cached.generation_seconds,
                        "fingerprint": cached.fingerprint,
                    }
                )
                return RecommendationResponse.model_validate(resp_data)

    # --- Cache miss: run the full agent ---
    age_years = None
    if patient.date_of_birth:
        age_years = int((_date.today() - patient.date_of_birth).days / 365.25)

    t0 = time.time()
    resp = run_recommendation(
        patient_id,
        patient.full_name,
        obs,
        patient_age=age_years,
        patient_sex=patient.sex,
    )
    elapsed = round(time.time() - t0, 2)
    resp.cached = False
    resp.cache_age_seconds = None
    resp.generation_seconds = elapsed
    resp.fingerprint = fingerprint

    # Persist (one row per patient — drop older fingerprints)
    try:
        db.query(RecommendationCache).filter(
            RecommendationCache.patient_id == patient_id
        ).delete()
        db.add(
            RecommendationCache(
                patient_id=patient_id,
                fingerprint=fingerprint,
                response_json=json.dumps(resp.model_dump(mode="json")),
                generation_seconds=elapsed,
            )
        )
        db.commit()
    except Exception as e:
        logger.warning("Failed to persist recommendation cache for patient %d: %s", patient_id, e)
        db.rollback()

    return resp


@router.delete("/recommendation/cache", status_code=status.HTTP_204_NO_CONTENT)
def clear_cache(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    """Manually drop the cached recommendation for this patient."""
    get_patient_for_user(user, patient_id, db)
    db.query(RecommendationCache).filter(
        RecommendationCache.patient_id == patient_id
    ).delete()
    db.commit()


@router.get("/recommendation/cache")
def cache_status(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    """Tell the client whether a fresh recommendation is available
    without running the agent."""
    patient = get_patient_for_user(user, patient_id, db)
    obs = list(
        db.scalars(select(Observation).where(Observation.patient_id == patient_id)).all()
    )
    current_fp = _fingerprint(patient, obs, _study_signature(db))
    row = (
        db.query(RecommendationCache)
        .filter(RecommendationCache.patient_id == patient_id)
        .first()
    )
    if not row:
        return {"cached": False, "current_fingerprint": current_fp}
    created_utc = _to_utc(row.created_at) or datetime.now(tz=timezone.utc)
    age = (datetime.now(tz=timezone.utc) - created_utc).total_seconds()
    return {
        "cached": True,
        "fingerprint_match": row.fingerprint == current_fp,
        "current_fingerprint": current_fp,
        "cached_fingerprint": row.fingerprint,
        "cache_age_seconds": round(age, 1),
        "generation_seconds": row.generation_seconds,
        "created_at": created_utc.isoformat() if created_utc else None,
    }
