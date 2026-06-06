"""One-shot seed: clinician + patient accounts, sample observations, RAG corpus, ML artifact.

Run: ``python -m app.knowledge_base.seed``
"""
from __future__ import annotations

import logging
from datetime import date, timedelta

from sqlalchemy import select

from app.db import SessionLocal, init_db
from app.knowledge_base.guidelines import DOCS
from app.ml.train import train
from app.models.observations import Observation, ObservationCategory
from app.models.patient import Patient
from app.models.user import User, UserRole
from app.security import hash_password
from app.services import rag

logger = logging.getLogger(__name__)


CLINICIAN_EMAIL = "clinician@metnav.dev"
PATIENT_EMAIL = "patient@metnav.dev"
DEMO_PASSWORD = "metnav-demo"


def _ensure_user(db, email: str, full_name: str, role: UserRole, password: str, patient_id: int | None = None):
    existing = db.scalar(select(User).where(User.email == email))
    if existing:
        return existing
    user = User(
        email=email,
        full_name=full_name,
        role=role,
        hashed_password=hash_password(password),
        patient_id=patient_id,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _ensure_patient(db, full_name: str, mrn: str, **kwargs) -> Patient:
    existing = db.scalar(select(Patient).where(Patient.mrn == mrn))
    if existing:
        return existing
    p = Patient(full_name=full_name, mrn=mrn, **kwargs)
    db.add(p)
    db.commit()
    db.refresh(p)
    return p


def _seed_observations(db, patient: Patient, archetype: str) -> None:
    if db.scalar(select(Observation).where(Observation.patient_id == patient.id)):
        return
    today = date.today()
    if archetype == "lifestyle_responsive":
        rows = [
            (ObservationCategory.glycemic, {"hba1c_pct": 5.8, "fasting_glucose_mgdl": 98, "time_in_range_pct": 78, "glucose_cv_pct": 28}),
            (ObservationCategory.body_composition, {"bmi": 28.4, "weight_kg": 81, "waist_cm": 92, "body_fat_pct": 31}),
            (ObservationCategory.activity, {"steps_per_day": 5800, "exercise_minutes_per_week": 90, "sedentary_minutes_per_day": 560}),
            (ObservationCategory.sleep, {"total_sleep_hours": 6.4, "sleep_efficiency_pct": 84, "awakenings_per_night": 2}),
            (ObservationCategory.stress_mh, {"perceived_stress_0_10": 5, "hrv_ms": 39, "phq9": 4}),
            (ObservationCategory.vitals, {"systolic_mmhg": 124, "diastolic_mmhg": 78, "heart_rate_bpm": 72}),
            (ObservationCategory.nutrition, {"calories_kcal": 2080, "fiber_g": 22, "eating_window_hours": 12.5}),
            (ObservationCategory.lipids, {"ldl_mgdl": 118, "hdl_mgdl": 55, "triglycerides_mgdl": 140, "total_cholesterol_mgdl": 198, "apob_mgdl": 92}),
            (ObservationCategory.liver, {"alt_u_l": 22, "ast_u_l": 21, "ggt_u_l": 28, "fib4_index": 0.9, "fatty_liver_index": 22}),
            (ObservationCategory.renal, {"egfr_ml_min_173": 98, "creatinine_mgdl": 0.85, "urine_acr_mg_g": 9}),
            (ObservationCategory.genomic, {"obesity_prs_z": 0.4, "t2d_prs_z": 0.2, "appetite_satiety_prs_z": 0.1, "lipid_prs_z": -0.2, "nafld_prs_z": 0.1, "ancestry": "EUR", "panel": "GSA-v3"}),
            (ObservationCategory.microbiome, {"shannon_alpha": 3.4, "firmicutes_bacteroidetes_ratio": 1.1, "akkermansia_pct": 0.9, "f_prausnitzii_pct": 5.2, "dysbiosis_index": 0.32, "scfa_production_score": 0.7, "carb_fermentation_score": 0.6, "predicted_postprandial_glucose_auc": 110, "glycemic_response_phenotype": "low", "fiber_responsiveness": "high", "sequencing_platform": "16S-V3V4"}),
        ]
    elif archetype == "glp1_candidate":
        rows = [
            (ObservationCategory.glycemic, {"hba1c_pct": 7.7, "fasting_glucose_mgdl": 144, "time_in_range_pct": 54, "glucose_cv_pct": 37}),
            (ObservationCategory.body_composition, {"bmi": 35.6, "weight_kg": 106, "waist_cm": 114, "body_fat_pct": 41}),
            (ObservationCategory.activity, {"steps_per_day": 4100, "exercise_minutes_per_week": 50, "sedentary_minutes_per_day": 680}),
            (ObservationCategory.sleep, {"total_sleep_hours": 6.0, "sleep_efficiency_pct": 79}),
            (ObservationCategory.stress_mh, {"perceived_stress_0_10": 6, "hrv_ms": 31}),
            (ObservationCategory.vitals, {"systolic_mmhg": 136, "diastolic_mmhg": 86, "heart_rate_bpm": 78}),
            (ObservationCategory.nutrition, {"calories_kcal": 2700, "fiber_g": 14, "eating_window_hours": 14}),
            (ObservationCategory.lipids, {"ldl_mgdl": 142, "hdl_mgdl": 42, "triglycerides_mgdl": 220, "apob_mgdl": 118}),
            (ObservationCategory.liver, {"alt_u_l": 48, "ast_u_l": 36, "ggt_u_l": 62, "fib4_index": 1.4, "fatty_liver_index": 65}),
            (ObservationCategory.renal, {"egfr_ml_min_173": 84, "creatinine_mgdl": 1.0, "urine_acr_mg_g": 22}),
            (ObservationCategory.genomic, {"obesity_prs_z": 1.6, "t2d_prs_z": 1.1, "insulin_resistance_prs_z": 1.2, "appetite_satiety_prs_z": 1.3, "lipid_prs_z": 0.6, "waist_hip_ratio_prs_z": 1.4, "glp1_response_class": "normal", "ancestry": "EUR", "panel": "GSA-v3"}),
            (ObservationCategory.microbiome, {"shannon_alpha": 2.7, "firmicutes_bacteroidetes_ratio": 1.9, "akkermansia_pct": 0.25, "f_prausnitzii_pct": 2.9, "dysbiosis_index": 0.62, "scfa_production_score": 0.45, "carb_fermentation_score": 0.45, "predicted_postprandial_glucose_auc": 175, "glycemic_response_phenotype": "high", "sequencing_platform": "shotgun"}),
        ]
    elif archetype == "metformin_baseline":
        rows = [
            (ObservationCategory.glycemic, {"hba1c_pct": 7.2, "fasting_glucose_mgdl": 138, "time_in_range_pct": 60, "glucose_cv_pct": 30}),
            (ObservationCategory.body_composition, {"bmi": 29.0, "weight_kg": 86, "waist_cm": 99}),
            (ObservationCategory.activity, {"steps_per_day": 5200, "exercise_minutes_per_week": 100}),
            (ObservationCategory.sleep, {"total_sleep_hours": 7.1, "sleep_efficiency_pct": 87}),
            (ObservationCategory.vitals, {"systolic_mmhg": 128, "diastolic_mmhg": 80}),
            (ObservationCategory.nutrition, {"calories_kcal": 2200, "fiber_g": 20}),
            (ObservationCategory.lipids, {"ldl_mgdl": 128, "hdl_mgdl": 50, "triglycerides_mgdl": 165, "apob_mgdl": 100}),
            (ObservationCategory.liver, {"alt_u_l": 30, "ast_u_l": 26, "ggt_u_l": 36, "fib4_index": 1.0, "fatty_liver_index": 40}),
            (ObservationCategory.renal, {"egfr_ml_min_173": 92, "creatinine_mgdl": 0.9, "urine_acr_mg_g": 14}),
            (ObservationCategory.genomic, {"obesity_prs_z": 0.4, "t2d_prs_z": 1.3, "insulin_resistance_prs_z": 0.6, "beta_cell_dysfunction_prs_z": 1.0, "metformin_response_class": "normal", "ancestry": "EUR", "panel": "GSA-v3"}),
            (ObservationCategory.microbiome, {"shannon_alpha": 3.1, "firmicutes_bacteroidetes_ratio": 1.3, "f_prausnitzii_pct": 4.2, "dysbiosis_index": 0.45, "scfa_production_score": 0.58, "predicted_postprandial_glucose_auc": 138, "glycemic_response_phenotype": "moderate", "sequencing_platform": "16S-V3V4"}),
        ]
    else:  # combination
        rows = [
            (ObservationCategory.glycemic, {"hba1c_pct": 8.6, "fasting_glucose_mgdl": 168, "time_in_range_pct": 40, "glucose_cv_pct": 44}),
            (ObservationCategory.body_composition, {"bmi": 37.2, "weight_kg": 113, "waist_cm": 118, "body_fat_pct": 43}),
            (ObservationCategory.activity, {"steps_per_day": 3100, "exercise_minutes_per_week": 30, "sedentary_minutes_per_day": 720}),
            (ObservationCategory.sleep, {"total_sleep_hours": 5.7, "sleep_efficiency_pct": 76, "awakenings_per_night": 4}),
            (ObservationCategory.stress_mh, {"perceived_stress_0_10": 8, "hrv_ms": 25, "phq9": 11}),
            (ObservationCategory.vitals, {"systolic_mmhg": 144, "diastolic_mmhg": 90, "heart_rate_bpm": 82}),
            (ObservationCategory.nutrition, {"calories_kcal": 2900, "fiber_g": 11, "eating_window_hours": 15}),
            (ObservationCategory.environmental, {"shift_work": True, "screen_time_hours": 8, "smoking_status": "former"}),
            (ObservationCategory.lipids, {"ldl_mgdl": 158, "hdl_mgdl": 36, "triglycerides_mgdl": 295, "apob_mgdl": 138}),
            (ObservationCategory.liver, {"alt_u_l": 78, "ast_u_l": 54, "ggt_u_l": 110, "fib4_index": 2.8, "fatty_liver_index": 85}),
            (ObservationCategory.renal, {"egfr_ml_min_173": 56, "creatinine_mgdl": 1.4, "urine_acr_mg_g": 88}),
            (ObservationCategory.genomic, {"obesity_prs_z": 1.9, "t2d_prs_z": 1.7, "insulin_resistance_prs_z": 1.5, "beta_cell_dysfunction_prs_z": 1.3, "lipid_prs_z": 1.5, "nafld_prs_z": 1.8, "cv_risk_prs_z": 1.2, "waist_hip_ratio_prs_z": 1.6, "glp1_response_class": "intermediate", "ancestry": "EUR", "panel": "WGS-30x"}),
            (ObservationCategory.microbiome, {"shannon_alpha": 2.3, "firmicutes_bacteroidetes_ratio": 2.4, "akkermansia_pct": 0.10, "f_prausnitzii_pct": 1.8, "dysbiosis_index": 0.78, "scfa_production_score": 0.32, "bile_acid_metabolism_score": 0.40, "carb_fermentation_score": 0.38, "predicted_postprandial_glucose_auc": 215, "glycemic_response_phenotype": "high", "sequencing_platform": "shotgun"}),
        ]
    for cat, metrics in rows:
        db.add(
            Observation(
                patient_id=patient.id,
                category=cat,
                observed_on=today - timedelta(days=7),
                source="seed",
                confidence=0.9,
                metrics=metrics,
            )
        )
    db.commit()


def seed_users_and_patients() -> None:
    db = SessionLocal()
    try:
        clinician = _ensure_user(
            db,
            CLINICIAN_EMAIL,
            full_name="Δρ. Ελένη Παπαδοπούλου",
            role=UserRole.clinician,
            password=DEMO_PASSWORD,
        )
        p1 = _ensure_patient(
            db, "Μαρία Δημητρίου", mrn="MN-1001",
            date_of_birth=date(1979, 4, 12), sex="F", height_cm=165,
            clinician_id=clinician.id,
            notes="Pre-diabetes; goal-oriented; prefers lifestyle-first.",
        )
        p2 = _ensure_patient(
            db, "Γιώργος Αντωνίου", mrn="MN-1002",
            date_of_birth=date(1972, 9, 3), sex="M", height_cm=178,
            clinician_id=clinician.id,
            notes="T2D, BMI 35, considering GLP-1.",
        )
        p3 = _ensure_patient(
            db, "Σοφία Νικολάου", mrn="MN-1003",
            date_of_birth=date(1969, 1, 22), sex="F", height_cm=170,
            clinician_id=clinician.id,
            notes="Metformin-naive; modest weight; T2D.",
        )
        p4 = _ensure_patient(
            db, "Κώστας Παπαδημητρίου", mrn="MN-1004",
            date_of_birth=date(1965, 7, 30), sex="M", height_cm=180,
            clinician_id=clinician.id,
            notes="Multi-risk; shift worker; HTN; HbA1c 8.6%.",
        )

        _seed_observations(db, p1, "lifestyle_responsive")
        _seed_observations(db, p2, "glp1_candidate")
        _seed_observations(db, p3, "metformin_baseline")
        _seed_observations(db, p4, "combination")

        _ensure_user(
            db,
            PATIENT_EMAIL,
            full_name="Μαρία Δημητρίου",
            role=UserRole.patient,
            password=DEMO_PASSWORD,
            patient_id=p1.id,
        )
    finally:
        db.close()


def seed_rag() -> int:
    rag.reset()
    return rag.ingest(DOCS)


def _train_module2() -> None:
    """Train and persist Module 2 artifacts (baseline risk, intervention
    response, adherence). Falls back gracefully if heavy deps aren't
    installed — the runtime service will still lazy-train on first request.
    """
    try:
        from app.ml import baseline_risk as br
        a = br.train()
        a.save()
        logger.info("Saved baseline risk artifact.")
    except Exception as e:
        logger.warning("Baseline risk training failed: %s", e)
    try:
        from app.ml import intervention_response as ir
        a = ir.train()
        a.save()
        logger.info("Saved intervention response artifact.")
    except Exception as e:
        logger.warning("Intervention response training failed: %s", e)
    try:
        from app.ml import adherence as adh
        a = adh.train()
        a.save()
        logger.info("Saved adherence artifact.")
    except Exception as e:
        logger.warning("Adherence training failed: %s", e)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    init_db()
    seed_users_and_patients()
    n = seed_rag()
    logger.info("Seeded %d guideline docs", n)
    artifact = train()
    path = artifact.save()
    logger.info("Saved prediction artifact to %s", path)
    _train_module2()
    logger.info(
        "Seed complete. Login: %s / %s (clinician) or %s / %s (patient).",
        CLINICIAN_EMAIL, DEMO_PASSWORD, PATIENT_EMAIL, DEMO_PASSWORD,
    )


if __name__ == "__main__":
    main()
