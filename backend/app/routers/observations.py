from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user, get_patient_for_user
from app.models.observations import Observation, ObservationCategory
from app.models.user import User
from app.schemas.observations import ObservationCreate, ObservationOut

router = APIRouter(prefix="/api/patients/{patient_id}/observations", tags=["observations"])


@router.get("", response_model=list[ObservationOut])
def list_observations(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
    category: ObservationCategory | None = None,
    since: date | None = Query(default=None),
    until: date | None = Query(default=None),
    limit: int = Query(default=200, le=2000),
) -> list[Observation]:
    get_patient_for_user(user, patient_id, db)
    stmt = select(Observation).where(Observation.patient_id == patient_id)
    if category:
        stmt = stmt.where(Observation.category == category)
    if since:
        stmt = stmt.where(Observation.observed_on >= since)
    if until:
        stmt = stmt.where(Observation.observed_on <= until)
    stmt = stmt.order_by(Observation.observed_on.desc()).limit(limit)
    return list(db.scalars(stmt).all())


@router.post("", response_model=ObservationOut, status_code=status.HTTP_201_CREATED)
def create_observation(
    patient_id: int,
    body: ObservationCreate,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
) -> Observation:
    get_patient_for_user(user, patient_id, db)
    try:
        validated_metrics = body.validated_metrics()
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e)) from e
    obs = Observation(
        patient_id=patient_id,
        category=body.category,
        observed_on=body.observed_on,
        source=body.source,
        confidence=body.confidence,
        metrics=validated_metrics,
    )
    db.add(obs)
    db.commit()
    db.refresh(obs)
    return obs


@router.delete("/{observation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_observation(
    patient_id: int,
    observation_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
) -> None:
    get_patient_for_user(user, patient_id, db)
    obs = db.get(Observation, observation_id)
    if not obs or obs.patient_id != patient_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Observation not found")
    db.delete(obs)
    db.commit()
