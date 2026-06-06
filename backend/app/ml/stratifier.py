"""A-E profile stratifier.

Each archetype gets a transparent severity score in [0, 1] computed from
linear feature contributions on the *extended* patient profile (lipids,
liver, renal, PRS, microbiome). The archetype with the highest score is
assigned, with the contributing drivers surfaced so the clinician can
audit.

Rules-based by design — clinicians need to see why a profile got
classified the way it did, and the brief explicitly lists the primary
driver for each archetype.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.ml.profile import FEATURE_NAMES, PatientProfile


ARCHETYPES = {
    "A": {
        "name": "Glycemic-Dominant",
        "primary_driver": "HbA1c / fasting glucose / TIR",
        "best_intervention_class": "Metformin / GLP-1 / SGLT2i + diet",
        "clinician_message": "Prioritize glucose-lowering response.",
    },
    "B": {
        "name": "Adiposity-Dominant",
        "primary_driver": "BMI / waist / weight trajectory",
        "best_intervention_class": "GLP-1 / caloric restriction / coaching",
        "clinician_message": "Highest expected benefit from weight-loss pathway.",
    },
    "C": {
        "name": "Lipid / CVD-Risk Dominant",
        "primary_driver": "LDL / TG / BP",
        "best_intervention_class": "Mediterranean or DASH + lipid/BP management",
        "clinician_message": "Focus on cardiometabolic risk reduction.",
    },
    "D": {
        "name": "Lifestyle-Sensitive",
        "primary_driver": "Activity / sleep / diet / adherence",
        "best_intervention_class": "Behavioural coaching + structured lifestyle",
        "clinician_message": "High modifiability via lifestyle support.",
    },
    "E": {
        "name": "Complex High-Risk / Organ-Sensitive",
        "primary_driver": "CKD / liver / multi-organ risk",
        "best_intervention_class": "Clinician-supervised combination",
        "clinician_message": "Needs safety-aware combination strategy.",
    },
    "F": {
        # Fires when no A-E rule trips with enough weight — used as the
        # "patient is largely within healthy ranges" classification.
        "name": "Low metabolic risk / Preventive",
        "primary_driver": "No high-risk indicators detected",
        "best_intervention_class": "Preventive lifestyle + routine surveillance",
        "clinician_message": (
            "No archetype-level risk drivers fire. Maintain current habits, "
            "annual metabolic panel, and rescreen if BMI / waist / glycemic "
            "markers drift."
        ),
    },
}


@dataclass
class _Rule:
    feature: str
    threshold: float
    weight: float  # signed; positive ⇒ pushes toward this archetype
    direction: str  # "above" or "below"
    label: str

    def apply(self, value: float) -> tuple[float, bool]:
        triggered = (value >= self.threshold) if self.direction == "above" else (value <= self.threshold)
        contribution = self.weight if triggered else 0.0
        return contribution, triggered


# Score in [0, 1] = sigmoid of weighted sum minus a small bias. Weights tuned
# so a "clearly archetype-X" profile lands ≥0.7 and a flat one stays around 0.3.
RULES: dict[str, list[_Rule]] = {
    "A": [
        _Rule("hba1c_pct", 6.5, 1.0, "above", "HbA1c ≥ 6.5%"),
        _Rule("hba1c_pct", 7.5, 0.8, "above", "HbA1c ≥ 7.5%"),
        _Rule("fasting_glucose", 126, 0.6, "above", "Fasting glucose ≥ 126 mg/dL"),
        _Rule("time_in_range", 60, 0.6, "below", "TIR < 60%"),
        _Rule("postprandial_peak", 180, 0.4, "above", "Postprandial peak ≥ 180 mg/dL"),
        _Rule("t2d_prs_z", 1.0, 0.5, "above", "T2D PRS > +1 SD"),
        _Rule("ir_prs_z", 1.0, 0.4, "above", "Insulin-resistance PRS > +1 SD"),
        _Rule("beta_cell_prs_z", 1.0, 0.4, "above", "Beta-cell dysfunction PRS > +1 SD"),
    ],
    "B": [
        _Rule("bmi", 30, 0.9, "above", "BMI ≥ 30"),
        _Rule("bmi", 35, 0.8, "above", "BMI ≥ 35"),
        _Rule("waist_cm", 102, 0.7, "above", "Waist ≥ 102 cm"),
        _Rule("body_fat_pct", 35, 0.4, "above", "Body fat ≥ 35%"),
        _Rule("obesity_prs_z", 1.0, 0.5, "above", "Obesity PRS > +1 SD"),
        _Rule("appetite_prs_z", 1.0, 0.4, "above", "Appetite/satiety PRS > +1 SD"),
        _Rule("whr_prs_z", 1.0, 0.3, "above", "WHR PRS > +1 SD"),
    ],
    "C": [
        _Rule("ldl", 130, 0.8, "above", "LDL ≥ 130 mg/dL"),
        _Rule("ldl", 160, 0.6, "above", "LDL ≥ 160 mg/dL"),
        _Rule("triglycerides", 200, 0.6, "above", "TG ≥ 200 mg/dL"),
        _Rule("hdl", 40, 0.3, "below", "HDL < 40 mg/dL"),
        _Rule("systolic_bp", 140, 0.7, "above", "Systolic BP ≥ 140"),
        _Rule("diastolic_bp", 90, 0.5, "above", "Diastolic BP ≥ 90"),
        _Rule("apob", 120, 0.4, "above", "ApoB ≥ 120 mg/dL"),
        _Rule("lipid_prs_z", 1.0, 0.4, "above", "Lipid PRS > +1 SD"),
        _Rule("cv_prs_z", 1.0, 0.4, "above", "CV PRS > +1 SD"),
        _Rule("smoking_current", 0.5, 0.4, "above", "Current smoker"),
    ],
    "D": [
        _Rule("steps_per_day", 5000, 0.5, "below", "Steps/day < 5000"),
        _Rule("exercise_min_week", 75, 0.5, "below", "Exercise < 75 min/week"),
        _Rule("sleep_hours", 6.0, 0.6, "below", "Sleep < 6 h"),
        _Rule("sleep_efficiency", 80, 0.4, "below", "Sleep efficiency < 80%"),
        _Rule("fiber_g", 18, 0.4, "below", "Fiber < 18 g/day"),
        _Rule("stress_score", 7, 0.5, "above", "Perceived stress ≥ 7"),
        _Rule("phq9", 10, 0.5, "above", "PHQ-9 ≥ 10"),
        _Rule("eating_window", 14, 0.3, "above", "Eating window > 14 h"),
    ],
    "E": [
        _Rule("egfr", 60, 1.0, "below", "eGFR < 60"),
        _Rule("egfr", 45, 0.8, "below", "eGFR < 45"),
        _Rule("urine_acr", 30, 0.6, "above", "Urine ACR ≥ 30 mg/g"),
        _Rule("alt", 60, 0.6, "above", "ALT ≥ 60 U/L"),
        _Rule("fib4", 2.67, 0.8, "above", "FIB-4 ≥ 2.67"),
        _Rule("fatty_liver_index", 60, 0.5, "above", "FLI ≥ 60"),
        _Rule("nafld_prs_z", 1.0, 0.4, "above", "NAFLD PRS > +1 SD"),
        _Rule("hba1c_pct", 9.0, 0.5, "above", "HbA1c ≥ 9%"),
        _Rule("systolic_bp", 160, 0.4, "above", "Systolic BP ≥ 160"),
    ],
}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def stratify(profile: PatientProfile) -> dict:
    """Return ``ProfileStratification`` payload as plain dict."""
    feature_map = profile.as_dict()
    scores: dict[str, float] = {}
    drivers: dict[str, list[str]] = {a: [] for a in ARCHETYPES}

    for arch, rules in RULES.items():
        if arch == "F":  # F is the synthetic low-risk classification, no rules
            continue
        raw = 0.0
        for rule in rules:
            v = feature_map.get(rule.feature)
            if v is None:
                continue
            contrib, triggered = rule.apply(float(v))
            raw += contrib
            if triggered:
                drivers[arch].append(rule.label)
        # Convert raw weighted sum (typically 0-4 range) to a probability-like score.
        scores[arch] = round(_sigmoid(raw - 1.0), 4)

    # Selection logic:
    # 1. If no rules fired at all across A-E (every score sits at the
    #    sigmoid(-1) ≈ 0.27 baseline), the patient is "low risk / preventive".
    # 2. If 3+ archetypes are simultaneously elevated, route to E
    #    (organ-aware combination) per the brief.
    # 3. Otherwise pick the highest scorer.
    elevated = [a for a, s in scores.items() if s >= 0.7]
    any_rule_fired = any(drivers[a] for a in scores)
    if not any_rule_fired:
        winner = "F"
        # Surface a synthetic "F score" that reflects how clean the profile
        # looks (1 minus the highest A-E baseline = ~0.73 when nothing fires).
        scores["F"] = round(1.0 - max(scores.values()), 4)
    elif len(elevated) >= 3 and scores["E"] >= 0.5:
        winner = "E"
    else:
        winner = max(scores, key=scores.get)
    meta = ARCHETYPES[winner]
    return {
        "archetype": winner,
        "name": meta["name"],
        "primary_driver": meta["primary_driver"],
        "best_intervention_class": meta["best_intervention_class"],
        "clinician_message": meta["clinician_message"],
        "scores": scores,
        "drivers": drivers[winner],
    }
