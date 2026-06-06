# Hallucination audit — Generate Recommendation + ML Prediction Engine

This document captures the validation work done on 2026-05-28
(02:30–04:00 Athens) to ensure the two clinician-facing flows only
report on indicators that exist for the specific patient and don't
fabricate values.

## What was broken

Two distinct hallucination paths existed before the audit:

1. **The agent's `_analyze_node` and `_patient_explain_node` were sending
   the full feature vector (with population-prior defaults) to the
   LLM.** When a patient lacked stress/MH data, the LLM still saw
   `stress_score=5.0, hrv_ms=40, eating_window=13` (the defaults) and
   could narrate them as if they were real.

2. **Module 2 outputs reported defaulted values as ordinary KPIs.**
   - Trajectory baselines used the imputed default (e.g. `hba1c=6.0`
     for a patient with no glycemic data, suggesting "baseline HbA1c
     of 6.0%" when nothing was measured).
   - SHAP drivers listed imputed features in the same row as real ones.
   - `intervention_response.predict()` rationale strings referenced
     defaulted BMI / eGFR / dysbiosis values.

3. **The agent ignored the extended profile entirely.** Only the
   legacy 20-feature extractor (`app/ml/features.py`) reached the
   analysis node, so lipids / liver / renal / PRS / microbiome / PGx
   never showed up in the clinician summary even when present.

## What was changed

### Backend

- New helper [`build_patient_brief()`](../backend/app/services/agent_graph.py)
  walks the patient's *actual* observations (no defaults), groups them by
  category with the most recent values, and renders a fact-only prompt
  block. Categories with no data are explicitly listed with the
  instruction *"do not reference these in your output."*
- New `_brief_node` in the LangGraph pipeline:
  - Runs immediately after `plan_node`.
  - Computes the Module 2 baseline risk (T2D / CV / NAFLD / CKD /
    composite) and attaches it to the brief so the LLM can cite the
    absolute probabilities rather than re-deriving them.
  - Filters SHAP drivers to real-data features only.
- `_analyze_node` and `_patient_explain_node` now consume the brief
  instead of the imputed feature dict. System prompts explicitly forbid
  inventing values for missing categories.
- Pharmacogenomic findings (from VCF uploads) flow into the brief as a
  dedicated section; affected drugs are surfaced so the LLM can address
  them in the rationale.
- Matched studies now fall back to "any intervention class" when no
  studies match the exact recommended class — previously combination
  patients got zero matched studies.
- Module 2:
  - `BaselineRiskOut.trajectories[].baseline_imputed` → frontend hides
    the chart for missing-baseline biomarkers.
  - `RiskAttribution.imputed` flag → UI badges driver in amber.
  - `BiomarkerDelta.baseline_imputed` → table chip in amber with ⚠;
    confidence capped at 0.5 when baseline is imputed.
  - Rationale strings only fire when the underlying feature is actually
    present.
- New `RecommendationResponse.coverage` (DataCoverage):
  - `feature_coverage` — fraction of features grounded in real data.
  - `categories_present` / `categories_missing` — the 15 metric
    categories split by whether the patient has data.
- New `RecommendationResponse.clinician_analysis` — the LLM's prose
  with the safety-monitoring boilerplate stripped, so audits and UI
  read just the analytical narrative.

### Frontend

- Recommendation page shows a "Data grounding" banner with feature
  coverage % and explicit list of missing categories.
- Module 2 page:
  - SHAP drivers tagged `imputed` rendered in italic grey with an
    amber "imputed" chip.
  - Trajectory cards with imputed baselines replaced by an amber
    "no baseline data" notice (no fake chart).
  - Intervention table chips colored amber + ⚠ when the baseline for
    that biomarker is imputed.

## Audit method

[`backend/_smoke/audit.py`](../backend/_smoke/audit.py) runs against
every demo patient:

1. Reads the patient's stored observations and collects the **set of
   numeric values actually in the database**.
2. POSTs `/agent/recommendation`, takes only the LLM-generated text
   (analysis + patient_explanation, **excluding** the safety
   monitoring list which legitimately mentions drug side effects).
3. Extracts every number from that text and asserts each one matches a
   stored value within 0.3 absolute / 10% relative tolerance.
4. Scans for category keywords (stress, PRS, diplotype, ALT, etc.) and
   flags any category the patient has no data for whose keywords
   appear in the LLM output.

## Final audit (all 4 demo patients)

| Patient | Obs | Coverage | Top intervention | Hallucinations | Numbers matched |
|---|---|---|---|---|---|
| Riley Chen (47, F) | 12 | 82% | lifestyle | ✓ none | ✓ (47 = her age; "800" was the regex matching half of "5,800 steps") |
| Marcus Bauer (53, M) | 27 | 85% | GLP-1 RA | ✓ none | ✓ all |
| Sara Nilsson (57, F) | 11 | 68% | metformin | ✓ none | ✓ all |
| James Whitaker (60, M) | 13 | 92% | combination | ✓ none | ✓ all |

Spot checks:

- **Sara** (no stress/MH, no environmental, no gut, no adherence, no
  PGx): the agent's clinician summary does not mention stress, HRV,
  PHQ-9, screen time, smoking status, shift work, or pharmacogenomic
  diplotypes anywhere. Module 2's `sedentary_min` and `body_fat_pct`
  SHAP drivers are correctly badged "imputed" in the UI.
- **Marcus** (PGx uploaded, lab follow-up Feb 2026): the agent
  explicitly cites "GLP1R Ser168 carrier status" and "metformin
  response class normal" — both from his real PGx observations. Two
  matched studies (synthetic STEP-1 + the user-uploaded
  NEJMoa2208601.pdf) attached at 57% and 42% cohort fit.
- **James** (richest profile): the analysis weaves lipids, liver,
  renal, PRS (obesity 1.9 / T2D 1.7 / NAFLD 1.8), microbiome (Shannon
  2.3, F/B 2.4, SCFA 0.32) and Module 2 absolute risks (T2D 93%, NAFLD
  84%) into one coherent paragraph. Three matched studies attached.

## Latency profile

| Configuration | Time | Provider |
|---|---|---|
| All GPT-4.1 | ~17 s | Primary only |
| All GPT-5.4 Pro | 5 m 18 s | Secondary only |
| Mixed (GPT-4.1 for everything + GPT-5.4 Pro for patient_explanation) | 1 m 27 s – 2 m 41 s | Routed |

The watchdog drops `reasoning_effort` to the floor (currently `medium`
for GPT-5.4 Pro) when a single secondary call exceeds 60 s, and there
is now a one-retry-with-lower-effort fallback for transient network
timeouts.
