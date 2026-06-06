"""Extended patient profile for Module 2.

Pulls every relevant metric from a patient's observation history into a
single flat feature record, layered into four logical blocks:

* ``demographics`` — age, sex (one-hot), height, smoking
* ``clinical`` — labs and vitals (glycemic, lipids, liver, renal,
  body comp, vitals)
* ``lifestyle`` — activity, sleep, nutrition, stress
* ``genomic`` — polygenic risk scores
* ``microbiome`` — gut sequencing features

Each block is independently introspectable so downstream models can use
any subset (e.g. baseline risk doesn't need microbiome; the diet response
predictor leans on it heavily).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Iterable

import numpy as np

from app.models.observations import Observation, ObservationCategory
from app.models.patient import Patient

# ----------------------------------------------------------------------------
# Feature schema: each entry is (name, category, metric_key, default_value)
# ----------------------------------------------------------------------------

DEMOGRAPHICS = [
    ("age_years", None, None, 50.0),
    ("sex_male", None, None, 0.5),
    ("sex_female", None, None, 0.5),
    ("height_cm", None, None, 170.0),
    ("smoking_current", ObservationCategory.environmental, "smoking_status", 0.0),
    ("smoking_former", ObservationCategory.environmental, "smoking_status", 0.0),
]

CLINICAL = [
    # Glycemic
    ("hba1c_pct", ObservationCategory.glycemic, "hba1c_pct", 6.0),
    ("fasting_glucose", ObservationCategory.glycemic, "fasting_glucose_mgdl", 100.0),
    ("time_in_range", ObservationCategory.glycemic, "time_in_range_pct", 70.0),
    ("glucose_cv", ObservationCategory.glycemic, "glucose_cv_pct", 30.0),
    ("postprandial_peak", ObservationCategory.glycemic, "postprandial_peak_mgdl", 160.0),
    # Body composition
    ("bmi", ObservationCategory.body_composition, "bmi", 28.0),
    ("weight_kg", ObservationCategory.body_composition, "weight_kg", 85.0),
    ("waist_cm", ObservationCategory.body_composition, "waist_cm", 95.0),
    ("body_fat_pct", ObservationCategory.body_composition, "body_fat_pct", 32.0),
    # Vitals
    ("systolic_bp", ObservationCategory.vitals, "systolic_mmhg", 128.0),
    ("diastolic_bp", ObservationCategory.vitals, "diastolic_mmhg", 80.0),
    ("resting_hr", ObservationCategory.vitals, "heart_rate_bpm", 72.0),
    # Lipids
    ("ldl", ObservationCategory.lipids, "ldl_mgdl", 110.0),
    ("hdl", ObservationCategory.lipids, "hdl_mgdl", 48.0),
    ("triglycerides", ObservationCategory.lipids, "triglycerides_mgdl", 140.0),
    ("total_cholesterol", ObservationCategory.lipids, "total_cholesterol_mgdl", 190.0),
    ("apob", ObservationCategory.lipids, "apob_mgdl", 95.0),
    # Liver
    ("alt", ObservationCategory.liver, "alt_u_l", 25.0),
    ("ast", ObservationCategory.liver, "ast_u_l", 23.0),
    ("ggt", ObservationCategory.liver, "ggt_u_l", 30.0),
    ("fib4", ObservationCategory.liver, "fib4_index", 1.0),
    ("fatty_liver_index", ObservationCategory.liver, "fatty_liver_index", 20.0),
    # Renal
    ("egfr", ObservationCategory.renal, "egfr_ml_min_173", 95.0),
    ("creatinine", ObservationCategory.renal, "creatinine_mgdl", 0.9),
    ("urine_acr", ObservationCategory.renal, "urine_acr_mg_g", 10.0),
]

LIFESTYLE = [
    ("steps_per_day", ObservationCategory.activity, "steps_per_day", 6000.0),
    ("exercise_min_week", ObservationCategory.activity, "exercise_minutes_per_week", 90.0),
    ("sedentary_min", ObservationCategory.activity, "sedentary_minutes_per_day", 600.0),
    ("sleep_hours", ObservationCategory.sleep, "total_sleep_hours", 6.8),
    ("sleep_efficiency", ObservationCategory.sleep, "sleep_efficiency_pct", 85.0),
    ("stress_score", ObservationCategory.stress_mh, "perceived_stress_0_10", 5.0),
    ("hrv_ms", ObservationCategory.stress_mh, "hrv_ms", 40.0),
    ("phq9", ObservationCategory.stress_mh, "phq9", 3.0),
    ("calories_kcal", ObservationCategory.nutrition, "calories_kcal", 2100.0),
    ("fiber_g", ObservationCategory.nutrition, "fiber_g", 18.0),
    ("eating_window", ObservationCategory.nutrition, "eating_window_hours", 13.0),
]

GENOMIC = [
    ("obesity_prs_z", ObservationCategory.genomic, "obesity_prs_z", 0.0),
    ("t2d_prs_z", ObservationCategory.genomic, "t2d_prs_z", 0.0),
    ("ir_prs_z", ObservationCategory.genomic, "insulin_resistance_prs_z", 0.0),
    ("beta_cell_prs_z", ObservationCategory.genomic, "beta_cell_dysfunction_prs_z", 0.0),
    ("appetite_prs_z", ObservationCategory.genomic, "appetite_satiety_prs_z", 0.0),
    ("lipid_prs_z", ObservationCategory.genomic, "lipid_prs_z", 0.0),
    ("nafld_prs_z", ObservationCategory.genomic, "nafld_prs_z", 0.0),
    ("whr_prs_z", ObservationCategory.genomic, "waist_hip_ratio_prs_z", 0.0),
    ("cv_prs_z", ObservationCategory.genomic, "cv_risk_prs_z", 0.0),
    ("glp1_pgx_intermediate", ObservationCategory.genomic, "glp1_response_class", 0.0),
    ("glp1_pgx_poor", ObservationCategory.genomic, "glp1_response_class", 0.0),
    ("metformin_pgx_intermediate", ObservationCategory.genomic, "metformin_response_class", 0.0),
    ("metformin_pgx_poor", ObservationCategory.genomic, "metformin_response_class", 0.0),
]

MICROBIOME = [
    ("shannon_alpha", ObservationCategory.microbiome, "shannon_alpha", 3.2),
    ("f_b_ratio", ObservationCategory.microbiome, "firmicutes_bacteroidetes_ratio", 1.2),
    ("akkermansia_pct", ObservationCategory.microbiome, "akkermansia_pct", 0.5),
    ("f_prausnitzii_pct", ObservationCategory.microbiome, "f_prausnitzii_pct", 4.0),
    ("dysbiosis_index", ObservationCategory.microbiome, "dysbiosis_index", 0.4),
    ("scfa_score", ObservationCategory.microbiome, "scfa_production_score", 0.6),
    ("bile_acid_score", ObservationCategory.microbiome, "bile_acid_metabolism_score", 0.5),
    ("carb_ferm_score", ObservationCategory.microbiome, "carb_fermentation_score", 0.5),
    ("postprandial_auc", ObservationCategory.microbiome, "predicted_postprandial_glucose_auc", 120.0),
    ("glycemic_high_responder", ObservationCategory.microbiome, "glycemic_response_phenotype", 0.0),
]

ALL_BLOCKS = [
    ("demographics", DEMOGRAPHICS),
    ("clinical", CLINICAL),
    ("lifestyle", LIFESTYLE),
    ("genomic", GENOMIC),
    ("microbiome", MICROBIOME),
]

FEATURE_NAMES: list[str] = [name for _, block in ALL_BLOCKS for (name, *_rest) in block]


@dataclass
class PatientProfile:
    """Flat feature record + block-level breakdown + presence mask."""
    values: np.ndarray
    present: np.ndarray  # 1 if from observation, 0 if defaulted
    blocks: dict[str, slice] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float]:
        return {n: float(v) for n, v in zip(FEATURE_NAMES, self.values)}

    def coverage(self) -> float:
        return float(self.present.mean()) if self.present.size else 0.0

    def coverage_by_block(self) -> dict[str, float]:
        return {name: float(self.present[s].mean()) for name, s in self.blocks.items()}

    def block(self, name: str) -> np.ndarray:
        return self.values[self.blocks[name]]


def _latest_metric(observations: Iterable[Observation], category: ObservationCategory | None, key: str | None):
    if category is None or key is None:
        return None
    best: Observation | None = None
    for obs in observations:
        if obs.category != category:
            continue
        v = (obs.metrics or {}).get(key)
        if v is None:
            continue
        if best is None or obs.observed_on > best.observed_on:
            best = obs
    return None if best is None else best.metrics.get(key)


def _age_years(dob: date | None) -> float | None:
    if not dob:
        return None
    today = date.today()
    return (today - dob).days / 365.25


def _to_float(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _encode_categorical(
    name: str, value, category: ObservationCategory | None, key: str | None, default: float
) -> float | None:
    """One-hot encoders for the categorical fields embedded in feature names."""
    if value is None:
        return None
    s = str(value).strip().lower()
    if category == ObservationCategory.environmental and key == "smoking_status":
        if name == "smoking_current":
            return 1.0 if s == "current" else 0.0
        if name == "smoking_former":
            return 1.0 if s == "former" else 0.0
    if category == ObservationCategory.genomic:
        if key == "glp1_response_class":
            if name == "glp1_pgx_intermediate":
                return 1.0 if s == "intermediate" else 0.0
            if name == "glp1_pgx_poor":
                return 1.0 if s in ("poor", "non-responder") else 0.0
        if key == "metformin_response_class":
            if name == "metformin_pgx_intermediate":
                return 1.0 if s == "intermediate" else 0.0
            if name == "metformin_pgx_poor":
                return 1.0 if s in ("poor", "non-responder") else 0.0
    if category == ObservationCategory.microbiome and key == "glycemic_response_phenotype":
        if name == "glycemic_high_responder":
            return 1.0 if s == "high" else 0.0
    return _to_float(value)


def build_profile(patient: Patient, observations: Iterable[Observation]) -> PatientProfile:
    obs_list = list(observations)
    values: list[float] = []
    present: list[float] = []
    blocks: dict[str, slice] = {}
    idx = 0
    for block_name, block in ALL_BLOCKS:
        start = idx
        for (name, category, key, default) in block:
            v: float | None = None
            if name == "age_years":
                v = _age_years(patient.date_of_birth)
            elif name == "sex_male":
                v = 1.0 if (patient.sex or "").upper().startswith("M") else 0.0 if patient.sex else None
            elif name == "sex_female":
                v = 1.0 if (patient.sex or "").upper().startswith("F") else 0.0 if patient.sex else None
            elif name == "height_cm":
                v = patient.height_cm
            else:
                raw = _latest_metric(obs_list, category, key)
                v = _encode_categorical(name, raw, category, key, default)
            if v is None:
                values.append(default)
                present.append(0.0)
            else:
                values.append(float(v))
                present.append(1.0)
            idx += 1
        blocks[block_name] = slice(start, idx)
    return PatientProfile(
        values=np.array(values, dtype=float),
        present=np.array(present, dtype=float),
        blocks=blocks,
    )
