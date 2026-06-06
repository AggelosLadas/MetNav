"""Module 2b — Intervention Response Model.

Multi-task PyTorch network. Inputs: PatientProfile features + a
one-hot intervention encoding + intensity + duration. Outputs: predicted
change (delta) for 5 biomarkers — HbA1c, weight, LDL, systolic BP, and
ALT — over the requested horizon.

Uncertainty is quantified with Monte-Carlo dropout (stochastic forward
passes at inference). For each biomarker we return mean ± 80% CI plus
a confidence score = exp(-CV).

Causal handling:

* A separate scikit-learn logistic regression estimates a *propensity
  score* P(treatment | profile) so the agent can flag when a
  recommendation lies far from the support of the training data.
* CATE estimation: we report uplift vs. the lifestyle baseline
  intervention by running the NN twice (once with the candidate plan,
  once with lifestyle) and reporting the difference in overall response
  score.

This is a teaching/demo model trained on synthetic data — not validated.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from app.ml.profile import FEATURE_NAMES, PatientProfile

logger = logging.getLogger(__name__)

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    TORCH_OK = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    TORCH_OK = False


INTERVENTIONS: list[str] = [
    "lifestyle",
    "pharmacotherapy_metformin",
    "pharmacotherapy_glp1",
    "pharmacotherapy_sglt2",
    "mediterranean_diet",
    "behavioural_coaching",
    "combination",
]
INTERVENTION_TO_IDX = {name: i for i, name in enumerate(INTERVENTIONS)}

BIOMARKERS: list[tuple[str, str, str]] = [
    # (biomarker_key, feature_name_for_baseline, units)
    ("hba1c", "hba1c_pct", "%"),
    ("weight_kg", "weight_kg", "kg"),
    ("ldl", "ldl", "mg/dL"),
    ("systolic_bp", "systolic_bp", "mmHg"),
    ("alt", "alt", "U/L"),
]

INTENSITY_MAP = {"low": 0.5, "moderate": 1.0, "high": 1.5}


# ---------------------------------------------------------------------------
# Per-intervention effect-size prior (synthetic data generator only).
# Numbers loosely informed by ADA/EASD + STEP/SURMOUNT-class trials.
# Each row: per-month delta if duration=6 at moderate intensity.

EFFECT_PRIORS = {
    "lifestyle": {"hba1c": -0.08, "weight_kg": -0.6, "ldl": -2.0, "systolic_bp": -1.0, "alt": -1.5},
    "pharmacotherapy_metformin": {"hba1c": -0.18, "weight_kg": -0.3, "ldl": -1.5, "systolic_bp": -0.5, "alt": -1.0},
    "pharmacotherapy_glp1": {"hba1c": -0.22, "weight_kg": -1.6, "ldl": -2.5, "systolic_bp": -2.0, "alt": -2.0},
    "pharmacotherapy_sglt2": {"hba1c": -0.16, "weight_kg": -0.5, "ldl": -0.5, "systolic_bp": -3.0, "alt": -1.0},
    "mediterranean_diet": {"hba1c": -0.10, "weight_kg": -0.5, "ldl": -5.0, "systolic_bp": -2.5, "alt": -2.0},
    "behavioural_coaching": {"hba1c": -0.06, "weight_kg": -0.4, "ldl": -1.0, "systolic_bp": -0.5, "alt": -0.8},
    "combination": {"hba1c": -0.28, "weight_kg": -1.8, "ldl": -4.5, "systolic_bp": -2.8, "alt": -2.5},
}


@dataclass
class InterventionResponseArtifact:
    feature_scaler: StandardScaler
    model_state: dict[str, Any]  # PyTorch state_dict, JSON-able via joblib
    model_arch: dict[str, Any]
    propensity_model: LogisticRegression
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    interventions: list[str] = field(default_factory=lambda: list(INTERVENTIONS))
    biomarkers: list[tuple[str, str, str]] = field(default_factory=lambda: list(BIOMARKERS))

    @staticmethod
    def model_path(base_dir: Path | None = None) -> Path:
        base_dir = base_dir or Path("./data/models")
        base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir / "intervention_response.joblib"

    def save(self, path: Path | None = None) -> Path:
        target = path or self.model_path()
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "InterventionResponseArtifact":
        return joblib.load(path or cls.model_path())


# ---------------------------------------------------------------------------
# Torch model
# ---------------------------------------------------------------------------

if TORCH_OK:

    class MultiTaskNN(nn.Module):  # type: ignore[misc]
        def __init__(self, n_features: int, n_interventions: int, n_outputs: int, hidden: int = 96, p: float = 0.25):
            super().__init__()
            self.n_features = n_features
            self.n_interventions = n_interventions
            self.dropout_p = p
            in_dim = n_features + n_interventions + 2  # + intensity + duration
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(p),
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p),
            )
            self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(n_outputs)])

        def forward(self, x):
            h = self.trunk(x)
            return torch.cat([head(h) for head in self.heads], dim=1)

else:

    class MultiTaskNN:  # type: ignore[no-redef]
        def __init__(self, *a, **kw):
            raise RuntimeError("PyTorch not available")


# ---------------------------------------------------------------------------
# Synthetic data + training
# ---------------------------------------------------------------------------

def _augment(features: np.ndarray, intervention_idx: int, duration_m: int, intensity: float, n_interventions: int) -> np.ndarray:
    onehot = np.zeros(n_interventions)
    onehot[intervention_idx] = 1.0
    return np.concatenate([features, onehot, [duration_m / 12.0, intensity]])


def _synthetic_delta(profile: np.ndarray, intervention: str, duration_m: int, intensity: float, rng) -> dict[str, float]:
    """Synthesize biomarker deltas as f(intervention, duration, intensity, profile)."""
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    out: dict[str, float] = {}
    months_factor = duration_m / 6.0  # priors are calibrated to 6 mo
    for bm, baseline_feat, _ in BIOMARKERS:
        prior = EFFECT_PRIORS[intervention][bm] * months_factor * intensity
        # Profile modifiers
        modifier = 1.0
        if intervention == "pharmacotherapy_glp1":
            modifier += 0.30 * (profile[idx["bmi"]] - 30) / 10.0
            modifier -= 0.30 * profile[idx["glp1_pgx_poor"]]
            modifier -= 0.15 * profile[idx["glp1_pgx_intermediate"]]
            modifier += 0.20 * profile[idx["appetite_prs_z"]]
        if intervention == "pharmacotherapy_metformin":
            modifier -= 0.40 * profile[idx["metformin_pgx_poor"]]
            modifier -= 0.15 * profile[idx["metformin_pgx_intermediate"]]
        if intervention in ("lifestyle", "mediterranean_diet"):
            modifier += 0.20 * (profile[idx["fiber_g"]] - 18) / 10.0
            modifier += 0.15 * (profile[idx["sleep_hours"]] - 6.5) / 1.0
            modifier += 0.15 * (1.0 - profile[idx["dysbiosis_index"]])
        if bm == "hba1c" and intervention != "lifestyle":
            modifier *= (1.0 + 0.20 * profile[idx["t2d_prs_z"]])
        if bm == "weight_kg":
            modifier *= (1.0 + 0.25 * profile[idx["obesity_prs_z"]])
        # noise grows with intensity/duration
        sigma = 0.20 * abs(prior) + 0.1
        out[bm] = float(prior * modifier + rng.normal(0, sigma))
    return out


def _sample_treatment(profile: np.ndarray, rng) -> int:
    """Crude treatment-assignment policy used to fit the propensity model."""
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    hba1c = profile[idx["hba1c_pct"]]
    bmi = profile[idx["bmi"]]
    logits = np.zeros(len(INTERVENTIONS))
    logits[INTERVENTION_TO_IDX["lifestyle"]] = 1.0 - 0.3 * (hba1c - 6.5) - 0.05 * (bmi - 28)
    logits[INTERVENTION_TO_IDX["pharmacotherapy_metformin"]] = 0.6 + 0.5 * max(hba1c - 6.8, 0) - 0.05 * (bmi - 30)
    logits[INTERVENTION_TO_IDX["pharmacotherapy_glp1"]] = -0.5 + 0.6 * max(bmi - 30, 0) + 0.3 * max(hba1c - 7.0, 0)
    logits[INTERVENTION_TO_IDX["pharmacotherapy_sglt2"]] = -0.2 + 0.3 * max(hba1c - 6.8, 0) + 0.2 * max(profile[idx["egfr"]] / 60 - 1, 0)
    logits[INTERVENTION_TO_IDX["mediterranean_diet"]] = 0.4 + 0.2 * (profile[idx["ldl"]] - 110) / 20.0
    logits[INTERVENTION_TO_IDX["behavioural_coaching"]] = 0.5 - 0.05 * (hba1c - 6.5) + 0.2 * (profile[idx["phq9"]] - 4) / 10.0
    logits[INTERVENTION_TO_IDX["combination"]] = -1.0 + 0.5 * max(hba1c - 8.0, 0) + 0.3 * max(bmi - 33, 0)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return int(rng.choice(len(INTERVENTIONS), p=p))


def train(n: int = 4000, epochs: int = 60) -> InterventionResponseArtifact:
    if not TORCH_OK:
        raise RuntimeError("PyTorch is required to train the intervention response model.")
    from app.ml.baseline_risk import _sample_profile_row
    rng = np.random.default_rng(31)

    profiles = np.vstack([_sample_profile_row(rng) for _ in range(n)])
    scaler = StandardScaler().fit(profiles)
    profiles_scaled = scaler.transform(profiles)

    interventions: list[int] = []
    durations: list[int] = []
    intensities: list[float] = []
    deltas: list[list[float]] = []
    for i in range(n):
        intervention_idx = _sample_treatment(profiles[i], rng)
        duration = int(rng.choice([3, 6, 12]))
        intensity = float(rng.choice(list(INTENSITY_MAP.values())))
        d = _synthetic_delta(profiles[i], INTERVENTIONS[intervention_idx], duration, intensity, rng)
        interventions.append(intervention_idx)
        durations.append(duration)
        intensities.append(intensity)
        deltas.append([d[bm] for bm, _, _ in BIOMARKERS])

    X = np.stack(
        [_augment(profiles_scaled[i], interventions[i], durations[i], intensities[i], len(INTERVENTIONS)) for i in range(n)]
    )
    Y = np.array(deltas, dtype=np.float32)

    X_t = torch.tensor(X, dtype=torch.float32)
    Y_t = torch.tensor(Y, dtype=torch.float32)

    model = MultiTaskNN(n_features=len(FEATURE_NAMES), n_interventions=len(INTERVENTIONS), n_outputs=len(BIOMARKERS))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    bs = 256
    n_batches = max(1, len(X_t) // bs)
    for epoch in range(epochs):
        perm = torch.randperm(len(X_t))
        running = 0.0
        for i in range(n_batches):
            idx = perm[i * bs:(i + 1) * bs]
            xb, yb = X_t[idx], Y_t[idx]
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            running += loss.item()
        if (epoch + 1) % 15 == 0:
            logger.info("InterventionResponseNN epoch %d loss=%.4f", epoch + 1, running / n_batches)

    # Propensity model: P(intervention | profile)
    # Note: `multi_class` was removed in sklearn 1.8 (it had been deprecated
    # since 1.5). The default behaviour ("auto" → multinomial for >2 classes
    # with lbfgs) is what we want; just omit the argument so the code works
    # on both old and new sklearn.
    # `n_jobs` is a no-op since sklearn 1.8 for this estimator — omitting it
    # silences the FutureWarning.
    propensity = LogisticRegression(max_iter=1000, solver="lbfgs")
    propensity.fit(profiles_scaled, interventions)

    artifact = InterventionResponseArtifact(
        feature_scaler=scaler,
        model_state={k: v.cpu() for k, v in model.state_dict().items()},
        model_arch={
            "n_features": len(FEATURE_NAMES),
            "n_interventions": len(INTERVENTIONS),
            "n_outputs": len(BIOMARKERS),
            "hidden": 96,
            "p": 0.25,
        },
        propensity_model=propensity,
    )
    return artifact


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def _build_model(artifact: InterventionResponseArtifact):
    arch = artifact.model_arch
    model = MultiTaskNN(arch["n_features"], arch["n_interventions"], arch["n_outputs"], arch["hidden"], arch["p"])
    model.load_state_dict(artifact.model_state)
    return model


def _mc_dropout_predict(model, x: np.ndarray, n_samples: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, std) over n_samples forward passes with dropout *enabled*."""
    model.train()  # keep dropout active for MC
    x_t = torch.tensor(x[None, :], dtype=torch.float32)
    with torch.no_grad():
        samples = torch.stack([model(x_t) for _ in range(n_samples)], dim=0)
    samples = samples.squeeze(1).cpu().numpy()
    return samples.mean(axis=0), samples.std(axis=0)


def predict(
    artifact: InterventionResponseArtifact,
    profile: PatientProfile,
    intervention: str,
    duration_months: int = 6,
    intensity: str = "moderate",
) -> dict:
    if not TORCH_OK:
        raise RuntimeError("PyTorch is required for inference.")
    if intervention not in INTERVENTION_TO_IDX:
        raise ValueError(f"unknown intervention: {intervention}")
    intensity_val = INTENSITY_MAP.get(intensity, 1.0)

    profile_scaled = artifact.feature_scaler.transform(profile.values.reshape(1, -1))[0]
    x_cand = _augment(profile_scaled, INTERVENTION_TO_IDX[intervention], duration_months, intensity_val, len(INTERVENTIONS))
    x_base = _augment(profile_scaled, INTERVENTION_TO_IDX["lifestyle"], duration_months, INTENSITY_MAP["moderate"], len(INTERVENTIONS))

    model = _build_model(artifact)
    mean_cand, std_cand = _mc_dropout_predict(model, x_cand)
    mean_base, _ = _mc_dropout_predict(model, x_base)

    feature_map = profile.as_dict()
    present_map = {n: bool(p) for n, p in zip(FEATURE_NAMES, profile.present)}
    deltas: list[dict] = []
    overall_score_cand = 0.0
    overall_score_base = 0.0
    for i, (bm, base_feat, units) in enumerate(BIOMARKERS):
        baseline_present = present_map.get(base_feat, False)
        baseline = float(feature_map.get(base_feat, 0.0))
        delta = float(mean_cand[i])
        sigma = float(std_cand[i])
        ci_low, ci_high = delta - 1.28 * sigma, delta + 1.28 * sigma
        norms = {"hba1c": 1.0, "weight_kg": 5.0, "ldl": 20.0, "systolic_bp": 10.0, "alt": 10.0}
        overall_score_cand += -delta / norms[bm]
        overall_score_base += -float(mean_base[i]) / norms[bm]
        cv = sigma / max(abs(delta), 1e-3)
        confidence = float(np.exp(-cv))
        # If the baseline is imputed, lower the confidence proportionally
        # (we shouldn't claim certainty about a delta when we don't even
        # know where the patient starts).
        if not baseline_present:
            confidence = min(confidence, 0.5)
        deltas.append({
            "biomarker": bm,
            "units": units,
            "baseline": round(baseline, 3) if baseline_present else None,
            "baseline_imputed": not baseline_present,
            "predicted_delta": round(delta, 3),
            "predicted_value": round(baseline + delta, 3) if baseline_present else None,
            "ci_low": round(baseline + ci_low, 3) if baseline_present else None,
            "ci_high": round(baseline + ci_high, 3) if baseline_present else None,
            "confidence": round(min(max(confidence, 0.0), 1.0), 3),
        })

    # Propensity = probability *this* intervention would be assigned by the policy
    propensity = float(
        artifact.propensity_model.predict_proba(profile_scaled.reshape(1, -1))[0, INTERVENTION_TO_IDX[intervention]]
    )

    # Rationale lines — strict: cite a feature only if we have *real*
    # data for it, never the population prior.
    rationale: list[str] = []
    sorted_deltas = sorted(deltas, key=lambda d: d["predicted_delta"])
    best = sorted_deltas[0]
    rationale.append(
        f"Largest projected improvement is in {best['biomarker']} "
        f"({best['predicted_delta']:+.2f} {best['units']})."
    )
    if intervention == "pharmacotherapy_glp1" and present_map.get("bmi") and feature_map.get("bmi", 0) >= 30:
        rationale.append(f"BMI {feature_map['bmi']:.1f} ≥ 30 supports GLP-1 RA per ADA/NICE guidance.")
    if intervention == "pharmacotherapy_metformin" and present_map.get("egfr") and feature_map.get("egfr", 100) < 45:
        rationale.append("Caution: eGFR < 45 — metformin dose reduction recommended.")
    if intervention == "lifestyle" and present_map.get("dysbiosis_index") and feature_map.get("dysbiosis_index", 0.5) > 0.6:
        rationale.append("High dysbiosis index suggests lower-than-typical diet response — monitor at 3 mo.")
    if present_map.get("glp1_pgx_poor") and feature_map.get("glp1_pgx_poor", 0) >= 1 and intervention == "pharmacotherapy_glp1":
        rationale.append("Pharmacogenomic flag: poor GLP-1 responder — consider alternative.")

    return {
        "intervention": intervention,
        "duration_months": duration_months,
        "deltas": deltas,
        "overall_response_score": round(overall_score_cand, 3),
        "propensity_score": round(propensity, 3),
        "cate_uplift_vs_lifestyle": round(overall_score_cand - overall_score_base, 3),
        "rationale": rationale,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    artifact = train()
    path = artifact.save()
    logger.info("Saved intervention response artifact to %s", path)
