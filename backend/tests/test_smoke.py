"""Smoke tests — verify the core wiring imports cleanly and predicts."""
from __future__ import annotations

from datetime import date

from app.ml.features import featurize
from app.ml.train import train
from app.ml.model import predict
from app.models.observations import Observation, ObservationCategory


def _obs(category, metrics):
    o = Observation()
    o.patient_id = 1
    o.category = category
    o.observed_on = date.today()
    o.source = "test"
    o.confidence = 1.0
    o.metrics = metrics
    return o


def test_train_predict_roundtrip():
    artifact = train()
    obs = [
        _obs(ObservationCategory.glycemic, {"hba1c_pct": 8.5, "time_in_range_pct": 42}),
        _obs(ObservationCategory.body_composition, {"bmi": 36.5, "weight_kg": 110}),
        _obs(ObservationCategory.activity, {"steps_per_day": 3200}),
    ]
    fv = featurize(obs)
    result = predict(artifact, fv)
    assert result.archetype_id in (0, 1, 2, 3)
    assert len(result.ranked) == 4
    assert all(0.0 <= p <= 1.0 for _, p in result.ranked)


def test_schema_round_trip():
    from app.schemas.observations import GlycemicMetrics

    m = GlycemicMetrics.model_validate({"hba1c_pct": 7.4})
    assert m.hba1c_pct == 7.4
    assert m.fasting_glucose_mgdl is None
