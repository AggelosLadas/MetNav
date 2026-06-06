"""Train the demo prediction artifact on synthetic data.

The synthetic generator encodes domain knowledge for each archetype:
weights, glucose, activity, sleep, etc. are sampled from archetype-specific
distributions, and the "true" most-responsive intervention is mostly
correlated with the archetype (with deliberate noise).

This is a teaching/demo model — not validated for clinical use.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.features import DEFAULTS, FEATURE_NAMES
from app.ml.model import INTERVENTIONS, PredictionArtifact

logger = logging.getLogger(__name__)


@dataclass
class _ArchetypeProfile:
    label: int
    response: str  # primary intervention class
    means: dict[str, float]
    stds: dict[str, float]


PROFILES: list[_ArchetypeProfile] = [
    _ArchetypeProfile(
        label=0,
        response="lifestyle",
        means={
            "hba1c": 5.9, "fasting_glucose": 96, "time_in_range": 78, "glucose_cv": 26,
            "bmi": 28, "waist_cm": 92, "weight_kg": 80, "body_fat_pct": 30,
            "steps_per_day": 5500, "exercise_min_week": 90, "sedentary_min": 540,
            "sleep_hours": 6.5, "sleep_efficiency": 86,
            "stress_score": 5.5, "hrv_ms": 38,
            "systolic_bp": 124, "diastolic_bp": 78,
            "fiber_g": 22, "calories_kcal": 2100, "eating_window": 13,
        },
        stds={k: max(1.0, abs(v) * 0.10) for k, v in DEFAULTS.items()},
    ),
    _ArchetypeProfile(
        label=1,
        response="pharmacotherapy_glp1",
        means={
            "hba1c": 7.6, "fasting_glucose": 142, "time_in_range": 54, "glucose_cv": 36,
            "bmi": 35, "waist_cm": 112, "weight_kg": 104, "body_fat_pct": 41,
            "steps_per_day": 4200, "exercise_min_week": 50, "sedentary_min": 660,
            "sleep_hours": 6.2, "sleep_efficiency": 80,
            "stress_score": 6.0, "hrv_ms": 32,
            "systolic_bp": 134, "diastolic_bp": 84,
            "fiber_g": 14, "calories_kcal": 2700, "eating_window": 14,
        },
        stds={k: max(1.0, abs(v) * 0.10) for k, v in DEFAULTS.items()},
    ),
    _ArchetypeProfile(
        label=2,
        response="pharmacotherapy_metformin",
        means={
            "hba1c": 7.2, "fasting_glucose": 138, "time_in_range": 60, "glucose_cv": 30,
            "bmi": 29, "waist_cm": 99, "weight_kg": 86, "body_fat_pct": 33,
            "steps_per_day": 5200, "exercise_min_week": 100, "sedentary_min": 600,
            "sleep_hours": 7.0, "sleep_efficiency": 87,
            "stress_score": 4.5, "hrv_ms": 42,
            "systolic_bp": 128, "diastolic_bp": 80,
            "fiber_g": 20, "calories_kcal": 2200, "eating_window": 13,
        },
        stds={k: max(1.0, abs(v) * 0.10) for k, v in DEFAULTS.items()},
    ),
    _ArchetypeProfile(
        label=3,
        response="combination",
        means={
            "hba1c": 8.6, "fasting_glucose": 168, "time_in_range": 40, "glucose_cv": 44,
            "bmi": 37, "waist_cm": 118, "weight_kg": 112, "body_fat_pct": 43,
            "steps_per_day": 3200, "exercise_min_week": 30, "sedentary_min": 720,
            "sleep_hours": 5.8, "sleep_efficiency": 76,
            "stress_score": 7.5, "hrv_ms": 26,
            "systolic_bp": 144, "diastolic_bp": 90,
            "fiber_g": 12, "calories_kcal": 2900, "eating_window": 15,
        },
        stds={k: max(1.0, abs(v) * 0.10) for k, v in DEFAULTS.items()},
    ),
]


def _sample_profile(profile: _ArchetypeProfile, rng: np.random.Generator) -> np.ndarray:
    vec = np.zeros(len(FEATURE_NAMES))
    for i, name in enumerate(FEATURE_NAMES):
        mu = profile.means[name]
        sigma = profile.stds.get(name, max(1.0, abs(mu) * 0.10))
        vec[i] = rng.normal(mu, sigma)
    return vec


def build_dataset(n_per_archetype: int = 600, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X: list[np.ndarray] = []
    archetypes: list[int] = []
    responses: list[str] = []
    for profile in PROFILES:
        for _ in range(n_per_archetype):
            X.append(_sample_profile(profile, rng))
            archetypes.append(profile.label)
            # 75% of patients respond to their archetype's primary intervention;
            # the rest respond best to a neighbor — adds realistic noise.
            if rng.random() < 0.75:
                responses.append(profile.response)
            else:
                responses.append(rng.choice([p.response for p in PROFILES]))
    return np.vstack(X), np.array(archetypes), np.array(responses)


def train() -> PredictionArtifact:
    X, archetypes, responses = build_dataset()

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    cluster = KMeans(n_clusters=4, n_init=10, random_state=7).fit(Xs)

    # Align learned cluster labels with our archetype IDs by majority vote.
    cluster_to_arch: dict[int, int] = {}
    for c in range(4):
        mask = cluster.labels_ == c
        if not mask.any():
            cluster_to_arch[c] = c
            continue
        most_common = int(np.bincount(archetypes[mask]).argmax())
        cluster_to_arch[c] = most_common
    # Remap centroids so cluster.predict() returns archetype IDs directly
    new_order = [None] * 4
    for c, arch in cluster_to_arch.items():
        new_order[arch] = c
    cluster.cluster_centers_ = cluster.cluster_centers_[new_order]
    cluster.labels_ = np.array([list(cluster_to_arch.values()).index(cluster_to_arch[c]) for c in cluster.labels_])

    classifiers: dict[str, Pipeline] = {}
    for intervention in INTERVENTIONS:
        y = (responses == intervention).astype(int)
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, C=1.0)),
            ]
        )
        pipe.fit(X, y)
        classifiers[intervention] = pipe

    archetype_to_intervention = {p.label: p.response for p in PROFILES}

    artifact = PredictionArtifact(
        scaler=scaler,
        cluster=cluster,
        classifiers=classifiers,
        feature_names=list(FEATURE_NAMES),
        archetype_to_intervention=archetype_to_intervention,
    )
    return artifact


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    artifact = train()
    path = artifact.save()
    logger.info("Saved prediction artifact to %s", path)
