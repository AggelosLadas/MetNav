"""Runtime adapter for Module 2 — baseline risk + intervention response + adherence."""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ml import adherence as adh
from app.ml import baseline_risk as br
from app.ml import intervention_response as ir
from app.ml.profile import PatientProfile, build_profile
from app.ml.stratifier import stratify
from app.models.observations import Observation
from app.models.patient import Patient

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_baseline: br.BaselineRiskArtifact | None = None
_intervention: ir.InterventionResponseArtifact | None = None
_adh: adh.AdherenceArtifact | None = None


def _load_or_train_baseline() -> br.BaselineRiskArtifact:
    global _baseline
    if _baseline is not None:
        return _baseline
    with _lock:
        if _baseline is not None:
            return _baseline
        path = br.BaselineRiskArtifact.model_path()
        if Path(path).exists():
            _baseline = br.BaselineRiskArtifact.load(path)
        else:
            logger.warning("No baseline_risk artifact — training in-process.")
            _baseline = br.train()
            _baseline.save(path)
        return _baseline


def _load_or_train_intervention() -> ir.InterventionResponseArtifact:
    global _intervention
    if _intervention is not None:
        return _intervention
    with _lock:
        if _intervention is not None:
            return _intervention
        path = ir.InterventionResponseArtifact.model_path()
        if Path(path).exists():
            _intervention = ir.InterventionResponseArtifact.load(path)
        else:
            logger.warning("No intervention_response artifact — training in-process.")
            _intervention = ir.train()
            _intervention.save(path)
        return _intervention


def _load_or_train_adherence() -> adh.AdherenceArtifact:
    global _adh
    if _adh is not None:
        return _adh
    with _lock:
        if _adh is not None:
            return _adh
        path = adh.AdherenceArtifact.model_path()
        if Path(path).exists():
            _adh = adh.AdherenceArtifact.load(path)
        else:
            logger.warning("No adherence artifact — training in-process.")
            _adh = adh.train()
            _adh.save(path)
        return _adh


def reset_cache() -> None:
    global _baseline, _intervention, _adh
    with _lock:
        _baseline = _intervention = _adh = None


def _profile_for(db: Session, patient_id: int) -> tuple[Patient, PatientProfile]:
    patient = db.get(Patient, patient_id)
    if not patient:
        raise ValueError(f"patient {patient_id} not found")
    obs = list(db.scalars(select(Observation).where(Observation.patient_id == patient_id)).all())
    return patient, build_profile(patient, obs)


def stratification(db: Session, patient_id: int) -> dict:
    _, profile = _profile_for(db, patient_id)
    return stratify(profile)


def baseline_risk(db: Session, patient_id: int) -> dict:
    artifact = _load_or_train_baseline()
    _, profile = _profile_for(db, patient_id)
    return br.predict(artifact, profile)


def intervention_response(
    db: Session, patient_id: int, intervention: str, duration_months: int, intensity: str
) -> dict:
    artifact = _load_or_train_intervention()
    _, profile = _profile_for(db, patient_id)
    return ir.predict(artifact, profile, intervention, duration_months, intensity)


def adherence(db: Session, patient_id: int, intervention: str, duration_months: int, intensity: str) -> dict:
    artifact = _load_or_train_adherence()
    _, profile = _profile_for(db, patient_id)
    return adh.predict(artifact, profile, intervention, duration_months, intensity)


def module2_bundle(db: Session, patient_id: int) -> dict:
    """Run all three sub-models for a patient and return a combined payload.

    For intervention response + adherence we score the top candidates
    suggested by the stratifier (plus lifestyle baseline) at moderate
    intensity / 6 months so the UI has a useful default panel without a
    sidecar request per option.
    """
    patient, profile = _profile_for(db, patient_id)
    strat = stratify(profile)

    risk = br.predict(_load_or_train_baseline(), profile)

    # Choose 4 candidate interventions to score based on archetype
    archetype = strat["archetype"]
    candidate_map = {
        "A": ["lifestyle", "pharmacotherapy_metformin", "pharmacotherapy_glp1", "pharmacotherapy_sglt2"],
        "B": ["lifestyle", "pharmacotherapy_glp1", "behavioural_coaching", "combination"],
        "C": ["lifestyle", "mediterranean_diet", "pharmacotherapy_sglt2", "combination"],
        "D": ["lifestyle", "behavioural_coaching", "mediterranean_diet", "pharmacotherapy_metformin"],
        "E": ["combination", "pharmacotherapy_glp1", "pharmacotherapy_metformin", "lifestyle"],
        # Low-risk: rank preventive lifestyle options. We still score the
        # pharmacotherapy classes so the clinician can see they're not
        # warranted yet.
        "F": ["lifestyle", "mediterranean_diet", "behavioural_coaching", "pharmacotherapy_metformin"],
    }
    candidates = candidate_map.get(archetype, ["lifestyle", "pharmacotherapy_glp1", "pharmacotherapy_metformin", "combination"])

    ir_artifact = _load_or_train_intervention()
    adh_artifact = _load_or_train_adherence()

    intervention_options: list[dict] = []
    adherence_options: list[dict] = []
    for intervention in candidates:
        intervention_options.append(ir.predict(ir_artifact, profile, intervention, 6, "moderate"))
        adherence_options.append(adh.predict(adh_artifact, profile, intervention, 6, "moderate"))

    return {
        "patient_id": patient.id,
        "profile_coverage": round(profile.coverage(), 3),
        "stratification": strat,
        "baseline_risk": risk,
        "intervention_options": intervention_options,
        "adherence": adherence_options,
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
    }
