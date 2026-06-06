from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field


class PatientBase(BaseModel):
    full_name: str = Field(min_length=1, max_length=255)
    mrn: str | None = Field(default=None, max_length=64)
    date_of_birth: date | None = None
    sex: str | None = Field(default=None, max_length=16)
    height_cm: float | None = Field(default=None, gt=30, lt=260)
    notes: str | None = Field(default=None, max_length=2000)


class PatientCreate(PatientBase):
    pass


class PatientUpdate(BaseModel):
    full_name: str | None = None
    mrn: str | None = None
    date_of_birth: date | None = None
    sex: str | None = None
    height_cm: float | None = None
    notes: str | None = None


class PatientOut(PatientBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    clinician_id: int | None
    created_at: datetime
    updated_at: datetime
