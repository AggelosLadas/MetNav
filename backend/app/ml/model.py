"""Demo prediction + stratification model.

This module owns the artifact format used by both the seed script (which
trains on synthetic data) and the runtime predictor (which loads it).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.features import FEATURE_NAMES, FeatureVector

logger = logging.getLogger(__name__)

INTERVENTIONS: tuple[str, ...] = (
    "lifestyle",
    "pharmacotherapy_glp1",
    "pharmacotherapy_metformin",
    "combination",
)

InterventionId = Literal[
    "lifestyle",
    "pharmacotherapy_glp1",
    "pharmacotherapy_metformin",
    "combination",
]

ARCHETYPES: dict[int, dict[str, str]] = {
    0: {
        "name": "Lifestyle-Responsive",
        "description": (
            "Earlier-stage dysmetabolism with modifiable lifestyle drivers — "
            "elevated postprandial glucose, low activity, short sleep — but not "
            "yet pharmacologic territory."
        ),
    },
    1: {
        "name": "GLP-1 Candidate",
        "description": (
            "Higher BMI/waist with insulin-resistant pattern; weight loss is a "
            "co-primary goal alongside glycemic control."
        ),
    },
    2: {
        "name": "Metformin Baseline",
        "description": (
            "Predominantly glycemic phenotype with modest adiposity; classic "
            "first-line metformin candidate."
        ),
    },
    3: {
        "name": "Combination Therapy",
        "description": (
            "Multi-system risk — high HbA1c, hypertension, sleep-disordered, "
            "high stress — needs combined pharmacotherapy plus structured lifestyle support."
        ),
    },
}


@dataclass
class PredictionArtifact:
    scaler: StandardScaler
    cluster: KMeans
    classifiers: dict[str, Pipeline]
    feature_names: list[str]
    archetype_to_intervention: dict[int, str]

    @staticmethod
    def model_path(base_dir: Path | None = None) -> Path:
        base_dir = base_dir or Path("./data/models")
        base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir / "metnav_model.joblib"

    def save(self, path: Path | None = None) -> Path:
        target = path or self.model_path()
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "PredictionArtifact":
        target = path or cls.model_path()
        return joblib.load(target)


@dataclass
class PredictionResult:
    archetype_id: int
    archetype_name: str
    archetype_description: str
    probabilities: dict[str, float]
    ranked: list[tuple[str, float]]  # (intervention, probability)
    contributions: dict[str, list[tuple[str, float, float, str]]]
    # contributions[intervention] = [(feature_name, value, contribution, direction)]


def _logreg_contributions(
    pipeline: Pipeline, feature_values: np.ndarray
) -> list[tuple[str, float, float, str]]:
    """Per-feature contribution = z_i * coef_i for a logistic regression.

    Returns the list sorted by absolute contribution descending.
    """
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    z = (feature_values - scaler.mean_) / scaler.scale_
    coefs = clf.coef_[0]
    contributions = z * coefs
    items: list[tuple[str, float, float, str]] = []
    for name, val, contrib in zip(FEATURE_NAMES, feature_values, contributions):
        direction = "increase" if contrib >= 0 else "decrease"
        items.append((name, float(val), float(contrib), direction))
    items.sort(key=lambda x: abs(x[2]), reverse=True)
    return items


def predict(artifact: PredictionArtifact, fv: FeatureVector) -> PredictionResult:
    x = fv.values.reshape(1, -1)
    archetype_id = int(artifact.cluster.predict(artifact.scaler.transform(x))[0])
    archetype = ARCHETYPES.get(archetype_id, {"name": "Unclassified", "description": ""})

    probabilities: dict[str, float] = {}
    contributions: dict[str, list[tuple[str, float, float, str]]] = {}
    for intervention in INTERVENTIONS:
        pipe = artifact.classifiers[intervention]
        p = float(pipe.predict_proba(x)[0, 1])
        probabilities[intervention] = p
        contributions[intervention] = _logreg_contributions(pipe, fv.values)

    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    return PredictionResult(
        archetype_id=archetype_id,
        archetype_name=archetype["name"],
        archetype_description=archetype["description"],
        probabilities=probabilities,
        ranked=ranked,
        contributions=contributions,
    )
