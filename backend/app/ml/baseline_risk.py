"""Module 2a — Baseline Metabolic Risk Model.

XGBoost ensemble:

* 4 binary risk classifiers (5-yr T2D, 10-yr CV, NAFLD progression,
  CKD progression)
* 4 regressors projecting biomarker trajectories at 6/12/24 months
  (HbA1c, weight, CV risk score, FIB-4)

SHAP is used for per-feature attributions. We fall back to gain-weighted
feature importance if SHAP isn't installed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from app.ml.profile import FEATURE_NAMES, PatientProfile

logger = logging.getLogger(__name__)

try:
    import xgboost as xgb  # type: ignore
except Exception:  # pragma: no cover
    xgb = None  # type: ignore

try:
    import shap  # type: ignore
except Exception:  # pragma: no cover
    shap = None  # type: ignore


RISK_TASKS: list[str] = [
    "risk_t2d_5yr",
    "risk_cv_10yr",
    "risk_nafld_progression",
    "risk_ckd_progression",
]

TRAJECTORY_BIOMARKERS: list[tuple[str, str]] = [
    ("hba1c", "%"),
    ("weight_kg", "kg"),
    ("cv_risk_10yr", "probability"),
    ("fib4", "index"),
]
TRAJECTORY_HORIZONS: tuple[int, ...] = (6, 12, 24)


@dataclass
class BaselineRiskArtifact:
    scaler: StandardScaler
    risk_models: dict[str, Any]   # XGBClassifier per risk task
    traj_models: dict[str, Any]   # XGBRegressor per (biomarker, horizon)
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    horizons: tuple[int, ...] = TRAJECTORY_HORIZONS

    @staticmethod
    def model_path(base_dir: Path | None = None) -> Path:
        base_dir = base_dir or Path("./data/models")
        base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir / "baseline_risk.joblib"

    def save(self, path: Path | None = None) -> Path:
        target = path or self.model_path()
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "BaselineRiskArtifact":
        return joblib.load(path or cls.model_path())


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------

def _rng(seed: int = 7) -> np.random.Generator:
    return np.random.default_rng(seed)


def _sample_profile_row(rng) -> np.ndarray:
    """Sample one synthetic feature row. Distributions are chosen to span
    the realistic dynamic range of each feature; correlations are
    induced through the risk/trajectory labels (see below)."""
    n = len(FEATURE_NAMES)
    x = np.zeros(n)
    name_to_idx = {n_: i for i, n_ in enumerate(FEATURE_NAMES)}

    def setv(name: str, val: float) -> None:
        x[name_to_idx[name]] = val

    # Demographics
    setv("age_years", rng.normal(54, 12))
    sex = rng.random()
    setv("sex_male", 1.0 if sex < 0.5 else 0.0)
    setv("sex_female", 1.0 - x[name_to_idx["sex_male"]])
    setv("height_cm", rng.normal(170, 9))
    setv("smoking_current", 1.0 if rng.random() < 0.18 else 0.0)
    setv("smoking_former", 1.0 if (rng.random() < 0.25 and not x[name_to_idx["smoking_current"]]) else 0.0)

    # Clinical
    setv("hba1c_pct", np.clip(rng.normal(6.4, 1.2), 4.5, 13.0))
    setv("fasting_glucose", np.clip(20 * x[name_to_idx["hba1c_pct"]] - 30 + rng.normal(0, 10), 70, 280))
    setv("time_in_range", np.clip(110 - 8 * x[name_to_idx["hba1c_pct"]] + rng.normal(0, 6), 10, 99))
    setv("glucose_cv", np.clip(rng.normal(33, 6), 15, 60))
    setv("postprandial_peak", np.clip(rng.normal(165, 30), 100, 320))
    setv("bmi", np.clip(rng.normal(30, 5), 18, 50))
    setv("weight_kg", x[name_to_idx["bmi"]] * (x[name_to_idx["height_cm"]] / 100) ** 2 + rng.normal(0, 3))
    setv("waist_cm", np.clip(2.2 * x[name_to_idx["bmi"]] + rng.normal(35, 5), 60, 160))
    setv("body_fat_pct", np.clip(0.9 * x[name_to_idx["bmi"]] + rng.normal(2, 4), 8, 60))
    setv("systolic_bp", np.clip(rng.normal(128, 14), 90, 200))
    setv("diastolic_bp", np.clip(0.55 * x[name_to_idx["systolic_bp"]] + rng.normal(5, 6), 50, 120))
    setv("resting_hr", np.clip(rng.normal(74, 10), 45, 120))
    setv("ldl", np.clip(rng.normal(115, 30), 40, 240))
    setv("hdl", np.clip(rng.normal(48, 12), 20, 90))
    setv("triglycerides", np.clip(rng.normal(145, 60), 40, 600))
    setv("total_cholesterol", x[name_to_idx["ldl"]] + x[name_to_idx["hdl"]] + 0.2 * x[name_to_idx["triglycerides"]])
    setv("apob", np.clip(0.85 * x[name_to_idx["ldl"]] + rng.normal(0, 8), 30, 200))
    setv("alt", np.clip(rng.normal(28, 14) + 0.3 * (x[name_to_idx["bmi"]] - 28), 5, 200))
    setv("ast", np.clip(0.8 * x[name_to_idx["alt"]] + rng.normal(0, 5), 5, 180))
    setv("ggt", np.clip(rng.normal(32, 18) + 0.4 * (x[name_to_idx["bmi"]] - 28), 5, 250))
    setv("fib4", np.clip((x[name_to_idx["age_years"]] * x[name_to_idx["ast"]]) /
                          (max(x[name_to_idx["alt"]], 1.0) ** 0.5 * 50.0) + rng.normal(0, 0.3), 0.2, 8.0))
    setv("fatty_liver_index", np.clip(0.8 * (x[name_to_idx["bmi"]] - 22) + 0.3 * (x[name_to_idx["ggt"]] - 25) + rng.normal(20, 10), 0, 100))
    setv("egfr", np.clip(110 - 0.7 * (x[name_to_idx["age_years"]] - 30) + rng.normal(0, 10), 15, 130))
    setv("creatinine", np.clip(1.2 * 100 / max(x[name_to_idx["egfr"]], 10) + rng.normal(0, 0.1), 0.4, 5.0))
    setv("urine_acr", np.clip(np.exp(rng.normal(2.0, 1.0)) - 5, 1, 1500))

    # Lifestyle
    setv("steps_per_day", np.clip(rng.normal(5500, 1800), 500, 20000))
    setv("exercise_min_week", np.clip(rng.normal(90, 60), 0, 400))
    setv("sedentary_min", np.clip(rng.normal(620, 120), 240, 960))
    setv("sleep_hours", np.clip(rng.normal(6.7, 1.1), 3, 11))
    setv("sleep_efficiency", np.clip(rng.normal(84, 8), 50, 99))
    setv("stress_score", np.clip(rng.normal(5.2, 2.0), 0, 10))
    setv("hrv_ms", np.clip(rng.normal(40, 10), 10, 90))
    setv("phq9", np.clip(rng.normal(4.5, 4.0), 0, 27))
    setv("calories_kcal", np.clip(rng.normal(2200, 450), 1000, 4500))
    setv("fiber_g", np.clip(rng.normal(18, 7), 4, 50))
    setv("eating_window", np.clip(rng.normal(13, 1.8), 8, 18))

    # Genomic PRS (z-scores)
    for prs in ("obesity_prs_z", "t2d_prs_z", "ir_prs_z", "beta_cell_prs_z",
                "appetite_prs_z", "lipid_prs_z", "nafld_prs_z",
                "whr_prs_z", "cv_prs_z"):
        setv(prs, float(rng.normal(0, 1)))
    setv("glp1_pgx_intermediate", 1.0 if rng.random() < 0.30 else 0.0)
    setv("glp1_pgx_poor", 1.0 if (rng.random() < 0.10 and not x[name_to_idx["glp1_pgx_intermediate"]]) else 0.0)
    setv("metformin_pgx_intermediate", 1.0 if rng.random() < 0.25 else 0.0)
    setv("metformin_pgx_poor", 1.0 if (rng.random() < 0.08 and not x[name_to_idx["metformin_pgx_intermediate"]]) else 0.0)

    # Microbiome
    setv("shannon_alpha", np.clip(rng.normal(3.2, 0.5), 1.5, 5.0))
    setv("f_b_ratio", np.clip(np.exp(rng.normal(0.1, 0.5)), 0.2, 6.0))
    setv("akkermansia_pct", np.clip(np.exp(rng.normal(-0.6, 0.8)), 0.0, 8.0))
    setv("f_prausnitzii_pct", np.clip(np.exp(rng.normal(1.3, 0.5)), 0.1, 12.0))
    setv("dysbiosis_index", np.clip(rng.normal(0.4, 0.18) + 0.005 * (x[name_to_idx["bmi"]] - 28), 0, 1.0))
    setv("scfa_score", np.clip(rng.normal(0.6, 0.15), 0, 1))
    setv("bile_acid_score", np.clip(rng.normal(0.55, 0.15), 0, 1))
    setv("carb_ferm_score", np.clip(rng.normal(0.55, 0.15), 0, 1))
    setv("postprandial_auc", np.clip(40 + 70 * x[name_to_idx["dysbiosis_index"]] + rng.normal(80, 25), 40, 350))
    setv("glycemic_high_responder", 1.0 if x[name_to_idx["postprandial_auc"]] > 160 else 0.0)
    return x


def _make_labels(X: np.ndarray) -> dict[str, np.ndarray]:
    """Derive synthetic labels from feature values.

    The relationships are documented for transparency — each label is a
    sum of clinically-motivated linear terms passed through a logistic.
    """
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    n = X.shape[0]

    def col(name: str) -> np.ndarray:
        return X[:, idx[name]]

    rng = np.random.default_rng(11)

    # 5-yr T2D incident risk
    z_t2d = (
        1.2 * (col("hba1c_pct") - 6.0)
        + 0.04 * (col("fasting_glucose") - 100)
        + 0.06 * (col("bmi") - 28)
        + 0.025 * (col("waist_cm") - 95)
        + 0.5 * col("t2d_prs_z")
        + 0.3 * col("ir_prs_z")
        + 0.2 * col("beta_cell_prs_z")
        - 0.0003 * (col("steps_per_day") - 6000)
        - 0.04 * (col("fiber_g") - 18)
        - 4.0
    )
    p_t2d = 1.0 / (1.0 + np.exp(-z_t2d))

    # 10-yr CV risk
    z_cv = (
        0.04 * (col("age_years") - 50)
        + 0.6 * col("sex_male")
        + 0.02 * (col("systolic_bp") - 120)
        + 0.01 * (col("ldl") - 100)
        - 0.025 * (col("hdl") - 50)
        + 0.6 * col("smoking_current")
        + 0.3 * col("cv_prs_z")
        + 0.2 * col("lipid_prs_z")
        + 0.5 * (col("hba1c_pct") - 6.0)
        - 3.5
    )
    p_cv = 1.0 / (1.0 + np.exp(-z_cv))

    # NAFLD progression
    z_nafld = (
        0.04 * (col("alt") - 25)
        + 0.7 * (col("fib4") - 1.0)
        + 0.04 * (col("fatty_liver_index") - 30)
        + 0.4 * col("nafld_prs_z")
        + 0.06 * (col("bmi") - 28)
        + 0.4 * (col("hba1c_pct") - 6.0)
        - 3.0
    )
    p_nafld = 1.0 / (1.0 + np.exp(-z_nafld))

    # CKD progression
    z_ckd = (
        -0.06 * (col("egfr") - 90)
        + 0.002 * np.log1p(col("urine_acr"))
        + 0.04 * (col("systolic_bp") - 120)
        + 0.3 * (col("hba1c_pct") - 6.0)
        + 0.2 * col("t2d_prs_z")
        - 2.5
    )
    p_ckd = 1.0 / (1.0 + np.exp(-z_ckd))

    y_t2d = (rng.random(n) < p_t2d).astype(int)
    y_cv = (rng.random(n) < p_cv).astype(int)
    y_nafld = (rng.random(n) < p_nafld).astype(int)
    y_ckd = (rng.random(n) < p_ckd).astype(int)

    # Trajectories at horizons 6/12/24 months — natural-history (no intervention)
    out: dict[str, np.ndarray] = {
        "risk_t2d_5yr": y_t2d,
        "risk_cv_10yr": y_cv,
        "risk_nafld_progression": y_nafld,
        "risk_ckd_progression": y_ckd,
    }
    base_hba1c = col("hba1c_pct")
    base_weight = col("weight_kg")
    base_cv = p_cv
    base_fib4 = col("fib4")

    # Per-horizon drift = baseline severity slope + noise
    for months in TRAJECTORY_HORIZONS:
        scale = months / 12.0  # years
        out[f"hba1c_m{months}"] = base_hba1c + (0.10 + 0.08 * (base_hba1c - 6.0) + 0.05 * col("t2d_prs_z")) * scale + rng.normal(0, 0.10, n)
        out[f"weight_kg_m{months}"] = base_weight + (0.5 + 0.05 * (col("bmi") - 28)) * scale + rng.normal(0, 0.8, n)
        out[f"cv_risk_10yr_m{months}"] = np.clip(base_cv + 0.01 * scale + 0.005 * col("cv_prs_z") * scale, 0, 1)
        out[f"fib4_m{months}"] = base_fib4 + (0.04 + 0.06 * col("nafld_prs_z")) * scale + rng.normal(0, 0.08, n)
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _fit_classifier(X: np.ndarray, y: np.ndarray):
    if xgb is None:
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=2000).fit(X, y)
    return xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.08,
        objective="binary:logistic", eval_metric="logloss",
        n_jobs=2, tree_method="hist",
    ).fit(X, y)


def _fit_regressor(X: np.ndarray, y: np.ndarray):
    if xgb is None:
        from sklearn.linear_model import Ridge
        return Ridge(alpha=1.0).fit(X, y)
    return xgb.XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.08,
        objective="reg:squarederror", n_jobs=2, tree_method="hist",
    ).fit(X, y)


def train(n: int = 3000) -> BaselineRiskArtifact:
    rng = _rng()
    X = np.vstack([_sample_profile_row(rng) for _ in range(n)])
    labels = _make_labels(X)

    scaler = StandardScaler().fit(X)
    X_used = X  # XGBoost doesn't need scaling; we keep the scaler for attribution maths

    risk_models = {task: _fit_classifier(X_used, labels[task]) for task in RISK_TASKS}
    traj_models: dict[str, Any] = {}
    for marker, _ in TRAJECTORY_BIOMARKERS:
        for months in TRAJECTORY_HORIZONS:
            key = f"{marker}_m{months}"
            traj_models[key] = _fit_regressor(X_used, labels[key])

    artifact = BaselineRiskArtifact(scaler=scaler, risk_models=risk_models, traj_models=traj_models)
    return artifact


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def _shap_or_gain(model, X_row: np.ndarray) -> np.ndarray:
    """Return per-feature contribution for a single row.

    Uses SHAP when available; falls back to feature-importance × value
    otherwise (useful only for ranking, not magnitudes).
    """
    X_row = X_row.reshape(1, -1)
    if shap is not None and xgb is not None and hasattr(model, "get_booster"):
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_row)
            arr = np.array(sv)
            if arr.ndim == 3:  # multi-class
                arr = arr[1]
            return arr.flatten()
        except Exception as e:
            logger.debug("SHAP failed (%s) — falling back to gain ranking", e)
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_ * X_row.flatten()
    if hasattr(model, "coef_"):
        return model.coef_.flatten() * X_row.flatten()
    return np.zeros(X_row.size)


def _proba(model, X_row: np.ndarray) -> float:
    X_row = X_row.reshape(1, -1)
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(X_row)[0, 1])
    return float(model.predict(X_row)[0])


def _regress(model, X_row: np.ndarray) -> float:
    return float(model.predict(X_row.reshape(1, -1))[0])


def predict(artifact: BaselineRiskArtifact, profile: PatientProfile) -> dict:
    x = profile.values
    # Per-feature presence mask. The model still runs against the full
    # vector (so XGBoost can use the population priors as a fallback),
    # but every output that surfaces a value carries an ``imputed`` flag
    # so the UI can distinguish real from imputed data.
    present_map = {n: bool(p) for n, p in zip(profile.feature_names if hasattr(profile, "feature_names") else FEATURE_NAMES, profile.present)}

    risks = {task: _proba(artifact.risk_models[task], x) for task in RISK_TASKS}
    composite = float(np.mean(list(risks.values())))

    trajectories = []
    feature_map = profile.as_dict()
    # Trajectory baselines must come from real data only — falling back
    # to "no baseline available" rather than the population prior.
    def _bsline(name):
        return feature_map.get(name) if present_map.get(name) else None
    baselines = {
        "hba1c": _bsline("hba1c_pct"),
        "weight_kg": _bsline("weight_kg"),
        "cv_risk_10yr": risks["risk_cv_10yr"],
        "fib4": _bsline("fib4"),
    }
    trajectory_imputed = {
        "hba1c": not present_map.get("hba1c_pct"),
        "weight_kg": not present_map.get("weight_kg"),
        "cv_risk_10yr": False,  # derived from model, not imputed
        "fib4": not present_map.get("fib4"),
    }
    for marker, units in TRAJECTORY_BIOMARKERS:
        points = []
        # Run the regressor anyway (it can use defaults), but flag if the
        # baseline isn't real.
        for months in TRAJECTORY_HORIZONS:
            key = f"{marker}_m{months}"
            mean = _regress(artifact.traj_models[key], x)
            sigma = max(0.05 * abs(mean), 0.05) * (months / 12.0)
            points.append({
                "months": months,
                "value": round(mean, 3),
                "lower": round(mean - 1.28 * sigma, 3),
                "upper": round(mean + 1.28 * sigma, 3),
            })
        baseline_value = baselines[marker]
        trajectories.append({
            "biomarker": marker,
            "units": units,
            "baseline": round(float(baseline_value), 3) if baseline_value is not None else None,
            "baseline_imputed": bool(trajectory_imputed[marker]),
            "points": points,
        })

    # Top SHAP drivers for the composite (use T2D model — broadest signal).
    # We flag each driver with its imputed status so the UI can grey out
    # population-prior features.
    contribs = _shap_or_gain(artifact.risk_models["risk_t2d_5yr"], x)
    top_idx = np.argsort(-np.abs(contribs))[:8]
    drivers = []
    for i in top_idx:
        feat_name = FEATURE_NAMES[i]
        drivers.append({
            "feature": feat_name,
            "value": round(float(x[i]), 3),
            "shap": round(float(contribs[i]), 4),
            "direction": "increase" if contribs[i] >= 0 else "decrease",
            "imputed": not present_map.get(feat_name, False),
        })

    return {
        **{k: round(v, 4) for k, v in risks.items()},
        "composite_metabolic_risk": round(composite, 4),
        "trajectories": trajectories,
        "top_drivers": drivers,
        "feature_coverage": round(profile.coverage(), 3),
        "coverage_by_block": {k: round(v, 3) for k, v in profile.coverage_by_block().items()},
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    artifact = train()
    path = artifact.save()
    logger.info("Saved baseline risk artifact to %s", path)
