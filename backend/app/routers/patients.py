from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user, get_patient_for_user, require_clinician
from app.models.patient import Patient
from app.models.user import User, UserRole
from app.schemas.patient import PatientCreate, PatientOut, PatientUpdate

router = APIRouter(prefix="/api/patients", tags=["patients"])


@router.get("", response_model=list[PatientOut])
def list_patients(
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
) -> list[Patient]:
    if user.role == UserRole.patient:
        if not user.patient_id:
            return []
        p = db.get(Patient, user.patient_id)
        return [p] if p else []
    stmt = select(Patient)
    if user.role == UserRole.clinician:
        stmt = stmt.where((Patient.clinician_id == user.id) | (Patient.clinician_id.is_(None)))
    return list(db.scalars(stmt.order_by(Patient.updated_at.desc())).all())


@router.post("", response_model=PatientOut, status_code=status.HTTP_201_CREATED)
def create_patient(
    body: PatientCreate,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(require_clinician)],
) -> Patient:
    patient = Patient(**body.model_dump(), clinician_id=user.id)
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return patient


@router.get("/{patient_id}", response_model=PatientOut)
def get_patient(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
) -> Patient:
    return get_patient_for_user(user, patient_id, db)


@router.patch("/{patient_id}", response_model=PatientOut)
def update_patient(
    patient_id: int,
    body: PatientUpdate,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(require_clinician)],
) -> Patient:
    patient = get_patient_for_user(user, patient_id, db)
    data = body.model_dump(exclude_unset=True)
    for k, v in data.items():
        setattr(patient, k, v)
    db.commit()
    db.refresh(patient)
    return patient


@router.delete("/{patient_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_patient(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(require_clinician)],
) -> None:
    patient = get_patient_for_user(user, patient_id, db)
    db.delete(patient)
    db.commit()
