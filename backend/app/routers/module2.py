"""Module 2 endpoints — extended ML prediction engine."""
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user, get_patient_for_user
from app.models.user import User
from app.schemas.predictions import (
    AdherenceOut,
    BaselineRiskOut,
    InterventionPlan,
    InterventionResponseOut,
    Module2Response,
    ProfileStratification,
)
from app.services import module2

router = APIRouter(prefix="/api/patients/{patient_id}", tags=["module2"])


@router.get("/stratification", response_model=ProfileStratification)
def stratification(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    get_patient_for_user(user, patient_id, db)
    return module2.stratification(db, patient_id)


@router.get("/risk", response_model=BaselineRiskOut)
def baseline_risk(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    get_patient_for_user(user, patient_id, db)
    try:
        return module2.baseline_risk(db, patient_id)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.post("/intervention-response", response_model=InterventionResponseOut)
def intervention_response(
    patient_id: int,
    plan: InterventionPlan,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    get_patient_for_user(user, patient_id, db)
    try:
        return module2.intervention_response(
            db, patient_id, plan.intervention, plan.duration_months, plan.intensity
        )
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.post("/adherence", response_model=AdherenceOut)
def adherence(
    patient_id: int,
    plan: InterventionPlan,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    get_patient_for_user(user, patient_id, db)
    try:
        return module2.adherence(
            db, patient_id, plan.intervention, plan.duration_months, plan.intensity
        )
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.get("/module2", response_model=Module2Response)
def module2_bundle(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    get_patient_for_user(user, patient_id, db)
    try:
        return module2.module2_bundle(db, patient_id)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
