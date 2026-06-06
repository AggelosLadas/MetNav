"""Runtime predictor — loads the trained artifact lazily."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from app.ml.features import FeatureVector, featurize
from app.ml.model import PredictionArtifact, PredictionResult, predict
from app.models.observations import Observation

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_artifact: PredictionArtifact | None = None


def _load_or_train() -> PredictionArtifact:
    global _artifact
    if _artifact is not None:
        return _artifact
    with _lock:
        if _artifact is not None:
            return _artifact
        path = PredictionArtifact.model_path()
        if Path(path).exists():
            logger.info("Loading prediction artifact from %s", path)
            _artifact = PredictionArtifact.load(path)
        else:
            logger.warning("No trained artifact at %s — training in-process", path)
            from app.ml.train import train

            _artifact = train()
            _artifact.save(path)
        return _artifact


def reset_cache() -> None:
    global _artifact
    with _lock:
        _artifact = None


def predict_for_patient(observations: list[Observation]) -> tuple[FeatureVector, PredictionResult]:
    artifact = _load_or_train()
    fv = featurize(observations)
    result = predict(artifact, fv)
    return fv, result
