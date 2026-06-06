# MetNav architecture

## Modules (mapped to the brief)

| Module                  | Code path                                           |
| ----------------------- | --------------------------------------------------- |
| 1. Identity & access    | `app/models/user.py`, `app/security.py`, `app/routers/auth.py`, `app/routers/users.py` |
| 2. Patient data service | `app/models/patient.py`, `app/models/observations.py`, `app/schemas/observations.py`, `app/routers/patients.py`, `app/routers/observations.py` |
| 3. Document ingestion   | `app/services/document_extraction.py`, `app/routers/documents.py` |
| 4. LLM agent layer      | `app/services/agent_graph.py`, `app/services/llm_provider.py`, `app/routers/agent.py` |
| 5. RAG knowledge base   | `app/services/rag.py`, `app/knowledge_base/guidelines.py`, `app/knowledge_base/seed.py` |
| 6. Prediction service   | `app/ml/features.py`, `app/ml/model.py`, `app/ml/train.py`, `app/services/prediction.py`, `app/routers/predictions.py` |
| 7. ML Engine (Module 2) | `app/ml/profile.py`, `app/ml/stratifier.py`, `app/ml/baseline_risk.py`, `app/ml/intervention_response.py`, `app/ml/adherence.py`, `app/services/module2.py`, `app/routers/module2.py` |
| 8. Frontend             | `frontend/src/**`                                   |

## Request flow — agent recommendation

```
client → POST /api/patients/{id}/agent/recommendation
   → load observations
   → LangGraph: plan → predict (sklearn) → retrieve_evidence (RAG)
                → analyze (clinical_reasoning) → simulate (deterministic
                effect-size projection) → safety_check (DDI)
                → patient_explanation
   → return RecommendationResponse
        { archetype, predictions[], top_recommendation,
          safety[], citations[], patient_explanation,
          clinician_summary, generated_at }
```

Each node calls `llm_provider.chat(role, …)`. `role` is resolved to a
concrete model name via env config (see [.env.example](../backend/.env.example)),
so the brief's task→model matrix is one config flip away from running:
Qwen3-VL-8B-Instruct for clinical reasoning, Gemma 3 27B for RAG synthesis,
GPT-5 for planning / explanation, DrugInteraction-LLM for DDI, etc.

## Provider strategy

- `LLM_PROVIDER=stub` — deterministic offline responses (the JSON shape
  contracts are preserved so the rest of the app runs end-to-end).
- `LLM_PROVIDER=openai|vllm` — any OpenAI-compatible endpoint. Point
  `OPENAI_BASE_URL` at a vLLM server hosting Gemma 3 / Meditron /
  GPT-OSS, or at the OpenAI cloud, or at a router that does both.
- `EMBEDDING_PROVIDER=stub|openai` — same idea. The stub embedder is a
  deterministic hashing+BoW vector so RAG retrieval works without
  network access (semantic quality is, of course, lower).

## Data model

See [data_model.md](data_model.md). Notably:

- The 10 metabolic categories are an enum on `Observation`; per-category
  metric shapes live in `app/schemas/observations.py` as Pydantic models.
- The same Pydantic models double as the JSON-schema contract for the
  LLM extraction step — extracted values are validated before insertion,
  malformed observations are dropped with a warning rather than rolling
  back the whole upload.

## Explainability

For each intervention class, the per-feature contribution to the model's
log-odds is reported (z-score × coefficient). The frontend renders this
as a signed bar chart per feature. The clinician summary, patient
explanation, and counterfactual simulation make the *why* legible to
both the clinician and the patient.

## Safety + grounding

Every recommendation runs through:

1. A DDI / contraindication LLM call (`role="ddi"`) returning a
   structured severity + monitoring plan.
2. RAG citations attached to the response so the clinician can audit
   *which guideline* the recommendation aligns with.

## Module 2 — ML prediction engine

Three sub-models share one extended `PatientProfile` (clinical labs,
lifestyle signals, genomic PRS, microbiome features) defined in
[backend/app/ml/profile.py](../backend/app/ml/profile.py):

**2a — Baseline Metabolic Risk** ([baseline_risk.py](../backend/app/ml/baseline_risk.py)).
XGBoost ensemble:
- 4 binary risk classifiers: 5-yr T2D, 10-yr CV, NAFLD progression,
  CKD progression. Composite = mean.
- 12 trajectory regressors (4 biomarkers × 3 horizons): HbA1c,
  weight, CV risk, FIB-4 at 6/12/24 months, with 80% CI.
- Per-feature SHAP attributions (falls back to gain × value if SHAP
  unavailable).

**2b — Intervention Response** ([intervention_response.py](../backend/app/ml/intervention_response.py)).
PyTorch multi-task NN predicting Δ for 5 biomarkers
(HbA1c / weight / LDL / SBP / ALT) given (profile, intervention, duration,
intensity). MC-dropout sampling at inference gives an 80% CI + a
confidence score per biomarker. Causal helpers:
- Logistic-regression propensity model `P(intervention | profile)` —
  flags low-support recommendations.
- CATE uplift vs lifestyle baseline (forward-pass difference).

**2c — Adherence & Dropout** ([adherence.py](../backend/app/ml/adherence.py)).
- Cox proportional hazards (lifelines) on time-to-discontinuation:
  expected persistence, 180-day dropout, hazard ratio vs lifestyle.
- XGBoost binary classifier for ≥80% adherence at 90 days with
  feature attributions.

**A-E Profile Stratifier** ([stratifier.py](../backend/app/ml/stratifier.py)).
Transparent rule-based scoring per archetype on the extended profile;
falls back to E (organ-aware combination) when ≥3 archetypes co-fire.

The `/api/patients/{id}/module2` endpoint returns the full bundle:
stratification, baseline risk + trajectories, intervention response
across the top candidates for the archetype, and adherence forecasts.

## NGS / multi-modal signals

The Module 2 feature space includes:
- **Genomic** PRS (z-scored): obesity, T2D, IR, beta-cell, appetite,
  lipid, NAFLD, WHR, CV. Plus pharmacogenomic flags for GLP-1 and
  metformin response.
- **Microbiome**: Shannon α, F/B ratio, Akkermansia/F. prausnitzii %,
  dysbiosis index, SCFA & bile-acid scores, predicted postprandial
  glucose AUC, glycemic-response phenotype, fiber/probiotic
  responsiveness.

These flow into all three sub-models — e.g. obesity PRS modifies the NN's
predicted weight response; dysbiosis index dampens lifestyle Δ; PRS scores
contribute to baseline risk SHAP rankings.

## Limitations (this prototype)

- Demo classifier is trained on synthetic data — not validated for
  clinical use.
- Guideline corpus is hand-paraphrased to keep the demo offline.
  Replace with a licensed ingest pipeline for real deployment.
- Extraction runs synchronously; for scale, swap to a worker queue.
- No HIPAA / GDPR posture — encrypt at rest, RBAC scoping, audit log,
  and consent flow before any real patient data touches this system.
