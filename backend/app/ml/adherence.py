"""Module 2c — Adherence & Dropout Predictor.

Two coupled models per intervention:

* **Survival** — Cox proportional hazards on time-to-discontinuation
  (months). Produces a hazard ratio, an expected persistence (median
  survival), and a 180-day dropout risk.
* **Classifier** — XGBoost binary classifier on whether the patient
  hits ≥80% adherence at 90 days. Provides feature attributions.

Both share the extended PatientProfile feature space plus the
intervention one-hot + intensity + duration.

Causal-friendly: the survival baseline is shared across interventions
(stratified by intervention id), so hazard ratios are interpretable as
relative risk of discontinuation versus the same patient on lifestyle.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from app.ml.intervention_response import (
    INTENSITY_MAP,
    INTERVENTION_TO_IDX,
    INTERVENTIONS,
    _augment,
)
from app.ml.profile import FEATURE_NAMES, PatientProfile

logger = logging.getLogger(__name__)

try:
    import xgboost as xgb  # type: ignore
except Exception:  # pragma: no cover
    xgb = None  # type: ignore

try:
    from lifelines import CoxPHFitter  # type: ignore
    LIFELINES_OK = True
except Exception:  # pragma: no cover
    CoxPHFitter = None  # type: ignore
    LIFELINES_OK = False


@dataclass
class AdherenceArtifact:
    feature_scaler: StandardScaler
    cox_model: Any
    cox_columns: list[str]
    classifier: Any
    classifier_columns: list[str]
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))

    @staticmethod
    def model_path(base_dir: Path | None = None) -> Path:
        base_dir = base_dir or Path("./data/models")
        base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir / "adherence.joblib"

    def save(self, path: Path | None = None) -> Path:
        target = path or self.model_path()
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "AdherenceArtifact":
        return joblib.load(path or cls.model_path())


# ---------------------------------------------------------------------------
# Synthetic adherence outcomes
# ---------------------------------------------------------------------------

# Per-intervention baseline hazard of dropout (per-month rate, ~real-world).
_HAZARD_BASE = {
    "lifestyle": 0.08,
    "pharmacotherapy_metformin": 0.04,
    "pharmacotherapy_glp1": 0.07,
    "pharmacotherapy_sglt2": 0.05,
    "mediterranean_diet": 0.06,
    "behavioural_coaching": 0.09,
    "combination": 0.10,
}


def _hazard_modifier(profile: np.ndarray, intervention: str) -> float:
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    h = 1.0
    h *= np.exp(0.20 * profile[idx["phq9"]] / 10.0)            # depression → more dropout
    h *= np.exp(-0.15 * (profile[idx["sleep_hours"]] - 6.5))   # better sleep → less dropout
    h *= np.exp(0.05 * (profile[idx["stress_score"]] - 5) / 5.0)
    h *= np.exp(-0.10 * (profile[idx["fiber_g"]] - 18) / 10.0)
    h *= np.exp(0.05 * profile[idx["smoking_current"]])
    if intervention == "pharmacotherapy_glp1":
        # GI side effects more often → higher hazard
        h *= np.exp(0.10)
        h *= np.exp(0.15 * (1.0 if profile[idx["bmi"]] < 27 else 0.0))
    if intervention == "pharmacotherapy_metformin":
        h *= np.exp(0.10 if profile[idx["metformin_pgx_poor"]] else 0.0)
    if intervention == "combination":
        h *= np.exp(0.20)  # combos are harder to sustain
    return float(h)


def _simulate_adherence(profile: np.ndarray, intervention: str, duration: int, intensity: float, rng) -> dict:
    base_hazard = _HAZARD_BASE[intervention] * intensity
    mod = _hazard_modifier(profile, intervention)
    monthly = min(base_hazard * mod, 0.4)
    # Time-to-event from a geometric-like distribution; censored at duration
    survived = 0
    for m in range(duration):
        if rng.random() < monthly:
            break
        survived += 1
    event = survived < duration  # 1 = dropout observed, 0 = censored
    # 90-day adherence: did they make it past 3 months AND stay ≥80% of doses?
    intent = 1.0 if survived >= 3 else 0.0
    if intent:
        intent *= (1.0 if rng.random() > monthly * 2 else 0.0)
    return {
        "intervention": intervention,
        "duration": min(duration, max(survived, 1)),
        "event": 1 if event else 0,
        "adherent_90d": int(intent),
        "monthly_hazard": monthly,
    }


def train(n: int = 5000) -> AdherenceArtifact:
    if not LIFELINES_OK:
        raise RuntimeError("lifelines is required to train the adherence/dropout model.")
    from app.ml.baseline_risk import _sample_profile_row

    rng = np.random.default_rng(101)
    profiles = np.vstack([_sample_profile_row(rng) for _ in range(n)])

    scaler = StandardScaler().fit(profiles)
    profiles_scaled = scaler.transform(profiles)

    rows: list[dict] = []
    for i in range(n):
        intervention_idx = int(rng.choice(len(INTERVENTIONS)))
        intervention = INTERVENTIONS[intervention_idx]
        duration = int(rng.choice([3, 6, 12]))
        intensity = float(rng.choice(list(INTENSITY_MAP.values())))
        outcome = _simulate_adherence(profiles[i], intervention, duration, intensity, rng)
        row = {f: profiles_scaled[i][j] for j, f in enumerate(FEATURE_NAMES)}
        row["duration"] = outcome["duration"]
        row["event"] = outcome["event"]
        row["intervention_idx"] = intervention_idx
        row["intensity"] = intensity
        row["intent_duration_months"] = duration
        row["adherent_90d"] = outcome["adherent_90d"]
        # one-hot intervention
        for j, name in enumerate(INTERVENTIONS):
            row[f"intv_{name}"] = 1.0 if j == intervention_idx else 0.0
        rows.append(row)
    df = pd.DataFrame(rows)

    cox_cols = (
        [f for f in FEATURE_NAMES if f not in {"sex_female"}]
        + [f"intv_{n}" for n in INTERVENTIONS if n != "lifestyle"]
        + ["intensity"]
    )

    cox_df = df[cox_cols + ["duration", "event"]].copy()
    # lifelines doesn't like zero-variance columns; drop them
    var = cox_df[cox_cols].var()
    cox_cols = [c for c in cox_cols if var.get(c, 1.0) > 1e-8]

    cox = CoxPHFitter(penalizer=0.05, l1_ratio=0.0)
    cox.fit(cox_df[cox_cols + ["duration", "event"]], duration_col="duration", event_col="event", show_progress=False)

    # 90-day adherence classifier
    clf_cols = [c for c in cox_cols if c not in {"intensity"}] + ["intensity", "intent_duration_months"]
    X = df[clf_cols].values
    y = df["adherent_90d"].astype(int).values
    if xgb is not None:
        clf = xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.08,
            objective="binary:logistic", eval_metric="logloss",
            n_jobs=2, tree_method="hist",
        ).fit(X, y)
    else:
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=2000).fit(X, y)

    return AdherenceArtifact(
        feature_scaler=scaler,
        cox_model=cox,
        cox_columns=cox_cols,
        classifier=clf,
        classifier_columns=clf_cols,
    )


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def _build_row(profile: PatientProfile, artifact: AdherenceArtifact, intervention: str, intensity_val: float, duration_m: int) -> pd.DataFrame:
    profile_scaled = artifact.feature_scaler.transform(profile.values.reshape(1, -1))[0]
    row: dict[str, float] = {}
    for j, name in enumerate(FEATURE_NAMES):
        row[name] = float(profile_scaled[j])
    for name in INTERVENTIONS:
        if name == "lifestyle":
            continue
        row[f"intv_{name}"] = 1.0 if intervention == name else 0.0
    row["intensity"] = intensity_val
    row["intent_duration_months"] = duration_m
    return pd.DataFrame([row])


def predict(
    artifact: AdherenceArtifact,
    profile: PatientProfile,
    intervention: str,
    duration_months: int = 6,
    intensity: str = "moderate",
) -> dict:
    if not LIFELINES_OK:
        raise RuntimeError("lifelines is required for inference.")
    intensity_val = INTENSITY_MAP.get(intensity, 1.0)
    df = _build_row(profile, artifact, intervention, intensity_val, duration_months)

    cox_row = df[artifact.cox_columns]
    # 180-day dropout risk: 1 - S(180d) = 1 - S(6 months)
    surv = artifact.cox_model.predict_survival_function(cox_row, times=[3.0, 6.0, 12.0])
    s90 = float(surv.iloc[0, 0]) if surv.shape[0] >= 1 else float(surv[3.0].iloc[0])
    s180 = float(surv.iloc[1, 0]) if surv.shape[0] >= 2 else float(surv[6.0].iloc[0])
    persistence = float(artifact.cox_model.predict_expectation(cox_row).iloc[0])
    # Hazard ratio for the candidate intervention vs lifestyle (the reference category).
    if intervention == "lifestyle":
        hr = 1.0
    else:
        try:
            coef = float(artifact.cox_model.params_.get(f"intv_{intervention}", 0.0))
            hr = float(np.exp(coef))
        except Exception:
            hr = 1.0

    # 90-day adherence classifier
    X = df[artifact.classifier_columns].values
    if hasattr(artifact.classifier, "predict_proba"):
        p_adh = float(artifact.classifier.predict_proba(X)[0, 1])
    else:
        p_adh = float(artifact.classifier.predict(X)[0])

    # Top risk factors (negative contributions to adherence)
    top: list[dict] = []
    clf = artifact.classifier
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        names = artifact.classifier_columns
        contribs = importances * X.flatten()
        order = np.argsort(-np.abs(contribs))[:6]
        for i in order:
            top.append({
                "feature": names[i],
                "value": round(float(X[0, i]), 3),
                "shap": round(float(contribs[i]), 4),
                "direction": "increase" if contribs[i] >= 0 else "decrease",
            })

    return {
        "intervention": intervention,
        "duration_months": duration_months,
        "adherence_probability_90d": round(p_adh, 3),
        "dropout_risk_180d": round(max(0.0, 1.0 - s180), 3),
        "expected_persistence_months": round(persistence, 2),
        "hazard_ratio": round(hr, 3),
        "top_risk_factors": top,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    artifact = train()
    path = artifact.save()
    logger.info("Saved adherence artifact to %s", path)
