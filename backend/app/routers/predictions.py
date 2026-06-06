from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user, get_patient_for_user
from app.ml.features import coverage, coverage_by_category, featurize
from app.models.observations import Observation
from app.models.user import User
from app.services.prediction import predict_for_patient

router = APIRouter(prefix="/api/patients/{patient_id}", tags=["predictions"])


@router.get("/profile")
def profile(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    """Quick rollup of feature coverage and last-known values."""
    get_patient_for_user(user, patient_id, db)
    obs = list(
        db.scalars(select(Observation).where(Observation.patient_id == patient_id)).all()
    )
    fv = featurize(obs)
    return {
        "feature_vector": fv.as_dict(),
        "feature_present": {n: bool(m) for n, m in zip(fv.names, fv.present_mask)},
        "feature_coverage": round(coverage(fv), 3),
        "observation_count_by_category": coverage_by_category(obs),
        "observation_count": len(obs),
    }


@router.get("/predict")
def predict_endpoint(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    """Run the prediction model only (no LLM agent layer). Fast path."""
    get_patient_for_user(user, patient_id, db)
    obs = list(
        db.scalars(select(Observation).where(Observation.patient_id == patient_id)).all()
    )
    fv, result = predict_for_patient(obs)
    return {
        "archetype": {
            "id": result.archetype_id,
            "name": result.archetype_name,
            "description": result.archetype_description,
        },
        "ranked": [
            {"intervention": name, "probability": round(p, 4)}
            for name, p in result.ranked
        ],
        "feature_vector": fv.as_dict(),
        "feature_present": {n: bool(m) for n, m in zip(fv.names, fv.present_mask)},
        "contributions": {
            intervention: [
                {"feature": f, "value": v, "contribution": c, "direction": d}
                for f, v, c, d in items[:8]
            ]
            for intervention, items in result.contributions.items()
        },
    }
