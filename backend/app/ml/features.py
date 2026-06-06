"""Flatten a patient's observation history into a fixed-length feature vector.

The schema below is intentionally narrow — these are the features the demo
classifier expects. Adding new features requires retraining (see
:mod:`app.knowledge_base.seed`).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from app.models.observations import Observation, ObservationCategory


# (feature_name, category, metric_key)
FEATURE_SCHEMA: list[tuple[str, ObservationCategory, str]] = [
    ("hba1c", ObservationCategory.glycemic, "hba1c_pct"),
    ("fasting_glucose", ObservationCategory.glycemic, "fasting_glucose_mgdl"),
    ("time_in_range", ObservationCategory.glycemic, "time_in_range_pct"),
    ("glucose_cv", ObservationCategory.glycemic, "glucose_cv_pct"),
    ("bmi", ObservationCategory.body_composition, "bmi"),
    ("waist_cm", ObservationCategory.body_composition, "waist_cm"),
    ("weight_kg", ObservationCategory.body_composition, "weight_kg"),
    ("body_fat_pct", ObservationCategory.body_composition, "body_fat_pct"),
    ("steps_per_day", ObservationCategory.activity, "steps_per_day"),
    ("exercise_min_week", ObservationCategory.activity, "exercise_minutes_per_week"),
    ("sedentary_min", ObservationCategory.activity, "sedentary_minutes_per_day"),
    ("sleep_hours", ObservationCategory.sleep, "total_sleep_hours"),
    ("sleep_efficiency", ObservationCategory.sleep, "sleep_efficiency_pct"),
    ("stress_score", ObservationCategory.stress_mh, "perceived_stress_0_10"),
    ("hrv_ms", ObservationCategory.stress_mh, "hrv_ms"),
    ("systolic_bp", ObservationCategory.vitals, "systolic_mmhg"),
    ("diastolic_bp", ObservationCategory.vitals, "diastolic_mmhg"),
    ("fiber_g", ObservationCategory.nutrition, "fiber_g"),
    ("calories_kcal", ObservationCategory.nutrition, "calories_kcal"),
    ("eating_window", ObservationCategory.nutrition, "eating_window_hours"),
]

FEATURE_NAMES: list[str] = [f[0] for f in FEATURE_SCHEMA]


# Plausible mean values used when a metric is absent. These are rough
# population priors used purely so missing inputs don't dominate the model.
DEFAULTS: dict[str, float] = {
    "hba1c": 6.0,
    "fasting_glucose": 100.0,
    "time_in_range": 70.0,
    "glucose_cv": 30.0,
    "bmi": 28.0,
    "waist_cm": 95.0,
    "weight_kg": 85.0,
    "body_fat_pct": 32.0,
    "steps_per_day": 6000.0,
    "exercise_min_week": 90.0,
    "sedentary_min": 600.0,
    "sleep_hours": 6.8,
    "sleep_efficiency": 85.0,
    "stress_score": 5.0,
    "hrv_ms": 40.0,
    "systolic_bp": 128.0,
    "diastolic_bp": 80.0,
    "fiber_g": 18.0,
    "calories_kcal": 2100.0,
    "eating_window": 13.0,
}


@dataclass
class FeatureVector:
    values: np.ndarray
    present_mask: np.ndarray  # 1.0 if value came from observation, 0.0 if defaulted
    names: list[str]

    def as_dict(self) -> dict[str, float]:
        return {n: float(v) for n, v in zip(self.names, self.values)}


def _latest_metric(observations: Iterable[Observation], category: ObservationCategory, key: str):
    best_obs: Observation | None = None
    for obs in observations:
        if obs.category != category:
            continue
        if (obs.metrics or {}).get(key) is None:
            continue
        if best_obs is None or obs.observed_on > best_obs.observed_on:
            best_obs = obs
    if best_obs is None:
        return None
    return best_obs.metrics.get(key)


def featurize(observations: Iterable[Observation]) -> FeatureVector:
    obs_list = list(observations)
    values = np.zeros(len(FEATURE_SCHEMA), dtype=float)
    mask = np.zeros(len(FEATURE_SCHEMA), dtype=float)
    for i, (name, cat, key) in enumerate(FEATURE_SCHEMA):
        v = _latest_metric(obs_list, cat, key)
        if v is None:
            values[i] = DEFAULTS[name]
        else:
            try:
                values[i] = float(v)
                mask[i] = 1.0
            except (TypeError, ValueError):
                values[i] = DEFAULTS[name]
    return FeatureVector(values=values, present_mask=mask, names=FEATURE_NAMES)


def coverage(fv: FeatureVector) -> float:
    """Fraction of features that came from real observations (0..1)."""
    if fv.present_mask.size == 0:
        return 0.0
    return float(fv.present_mask.mean())


def coverage_by_category(observations: Iterable[Observation]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for obs in observations:
        counts[obs.category.value] += 1
    return dict(counts)
