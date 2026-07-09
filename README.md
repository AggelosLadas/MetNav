# MetNav — Metabolic Intervention Navigator
> 🏆 **Winner of both Pfizer's & Microsoft's Tracks** at Athens LifeHack 2026

## Team behind the project
This project was developed by:

* **Aggelos Ladas** - [Portfolio](https://aggelosladas.com)
* **Minas Papageorgiou**
* **Ioannis Gkinis**
* **Ilias Alamounti**
* **Ioannis Sotiriadis**
## Introduction
A clinical decision-support prototype for metabolic disease. Predicts which
intervention class (lifestyle / pharmacotherapy / combination) is most
likely to work for a given patient, grounds the recommendation in clinical
guidelines and matched literature, and surfaces it through separate
clinician- and patient-facing front-ends.

> **Prototype, not a medical device.** Models are trained on synthetic
> data. The pipeline is wired end-to-end so the architecture can be
> evaluated, but no output is validated for clinical use. Treatment
> decisions remain with qualified clinicians.

---

## Contents

- [What it does](#what-it-does)
- [Status](#status)
- [Architecture](#architecture)
- [Repo layout](#repo-layout)
- [Quick start](#quick-start)
- [Demo accounts](#demo-accounts)
- [Configuration](#configuration)
- [Modules](#modules)
- [Patient front-end](#patient-front-end)
- [Pharmacogenomics pipeline](#pharmacogenomics-pipeline)
- [Recommendation agent](#recommendation-agent)
- [Documentation](#documentation)

---

## What it does

1. **Patient data service** — captures the 10-category metabolic profile
   (glycemic, nutrition, activity, sleep, stress / mental health, vitals,
   body composition, adherence, gut, environmental) plus the five
   "extended" blocks (lipids, liver, renal, genomic / PRS, microbiome,
   pharmacogenomics) per patient over time.
2. **Document ingestion** — upload PDFs or images of lab reports, CGM
   exports, food diaries, wearable summaries, even casual phone photos
   of meals. An LLM vision pass maps the content into the structured
   observation schema; food photos get a portion-size-aware nutrition
   estimate.
3. **Stratification + prediction** — two ML modules:
   - **Module 1**: archetype clustering (K-Means) + per-intervention
     logistic regression with SHAP-style attributions.
   - **Module 2**: XGBoost baseline absolute-risk model
     (5-yr T2D / 10-yr CV / NAFLD / CKD) with 6 / 12 / 24-month
     trajectory forecasts; PyTorch multi-task NN predicting biomarker
     deltas with MC-dropout CI and CATE uplift vs lifestyle; Cox-PH
     adherence / dropout model. All consume the extended patient profile.
4. **LangGraph agent** — orchestrates evidence retrieval (RAG over
   ADA / EASD / NICE / drug labels / PubMed), prediction execution,
   counterfactual simulation, safety checks (DDI), a clinician-facing
   analysis, a focused "why these features drove the recommendation"
   narrative, and a separate patient-facing explanation.
5. **Pharmacogenomics** — VCF upload runs PharmCAT (real CPIC star-allele
   calling) plus a direct-SNP track for the seven metabolic-syndrome
   single-SNP genes. Findings are persisted, surfaced in the UI, and a
   bridge step derives `glp1_response_class` / `metformin_response_class`
   so the Module 2 ML pipeline actually consumes the PGx signal.
6. **Two front-ends, one app** — the React app branches on the user's
   role: clinicians get the dense panel with the full ML breakdown,
   matched studies, safety panel, and SHAP chart; patients linked to
   their record get a simplified shell (`Home`, `My data`, `My plan`,
   `Send reports`) with lay-language labels and likelihood bands
   instead of probabilities.

## Status

| Capability | Working | Notes |
|---|---|---|
| Observation schema (15 categories) | yes | Pydantic per-category validation |
| Document → observation extraction | yes | PDF text + LLM vision; food-photo nutrition estimate |
| Module 1 (archetype + intervention probs) | yes | LogReg + KMeans, SHAP-style attributions |
| Module 2 (baseline risk) | yes | XGBoost, 4 risk tasks + 4 trajectory regressors |
| Module 2 (intervention response) | yes | PyTorch multi-task NN, MC-dropout, CATE uplift |
| Module 2 (adherence) | yes | Cox-PH on synthetic data |
| Pharmacogenomics (VCF) | yes | PharmCAT (jar / docker) + direct-SNP track |
| PGx → ML bridge | yes | GLP1R / SLC22A1 → `glp1_response_class` / `metformin_response_class` |
| LangGraph agent | yes | 10-node pipeline with caching |
| Guideline RAG | yes | Chroma + (stub / BioBERT / OpenAI / Azure) embeddings |
| Study RAG | yes | Marker (Gemini table correction) + BioBERT or Azure embeddings |
| Clinician front-end | yes | React + Vite + Tailwind + React Query |
| Patient front-end | yes | Role-branched shell, lay-language labels |
| Recommendation caching | yes | Fingerprint over observations + study corpus |
| Recommendation explainability narrative | yes | LLM-generated 2-3 sentence summary above the SHAP chart |

## Architecture

```
                       Browser
        ──────────────────────────────────────────
        |  React 18 + Vite + Tailwind + Query  |
        |   - Clinician shell                  |
        |   - Patient shell (role-branched)    |
        ─────────────────┬────────────────────
                         │ /api
        ─────────────────┴────────────────────
        |  FastAPI + SQLAlchemy + JWT        |
        ─────────────────┬────────────────────
                         │
   ┌──────────┬──────────┼──────────┬──────────┬──────────┐
   │          │          │          │          │          │
┌──┴──┐  ┌────┴───┐  ┌───┴────┐ ┌───┴───┐ ┌────┴────┐ ┌───┴────┐
│ M1  │  │  M2    │  │ PGx    │ │ RAG   │ │ Studies │ │  LLM   │
│LR + │  │ XGB +  │  │PharmCAT│ │Chroma │ │ Marker  │ │ Azure  │
│KMean│  │  NN +  │  │+ SNP   │ │BioBERT│ │ +Gemini │ │ pri/sec│
│SHAP │  │  Cox   │  │bridge  │ │       │ │ tables  │ │        │
└─────┘  └────────┘  └────────┘ └───────┘ └─────────┘ └────────┘
                         │
                  ┌──────┴───────┐
                  │  LangGraph   │
                  │  agent       │
                  └──────────────┘
```

LangGraph node chain for the recommendation:

```
plan -> brief -> predict -> drivers_narrative -> retrieve
     -> match_studies -> analyze -> simulate -> safety -> explain
```

## Repo layout

```
backend/        FastAPI + SQLAlchemy + scikit-learn + PyTorch + LangGraph
  app/
    routers/         HTTP endpoints (auth, patients, observations,
                     documents, genomics, predictions, module2, agent,
                     studies, users)
    services/        RAG, genomics, document_extraction, agent_graph,
                     study_rag, marker_patch (custom Gemini retries)
    ml/              Module 1 + Module 2 model code (features, profile,
                     stratifier, baseline_risk, intervention_response,
                     adherence, genomics_variants)
    models/          SQLAlchemy tables (User, Patient, Observation,
                     Document, Study)
    schemas/         Pydantic request/response models
    knowledge_base/  Seed script (users, demo patients, guideline corpus)
  _smoke/            Reproducible setup scripts + synthetic data
                     (e.g. `python -m _smoke.seed_patient5`)
  data/              SQLite, vector store, uploaded files, model artifacts
frontend/       React 18 + Vite + TypeScript + Tailwind + React Query
  src/
    components/      Shared HCP components
    pages/           HCP routes (PatientsList, PatientDetail, Module2,
                     Recommendation, Studies, Login)
    patient/         Patient-facing sibling shell + pages + labels
    auth/, api/, lib/, hooks/   Shared infrastructure
docs/           Architecture + per-module deep dives
tools/          Optional bundled binaries (JDK 21, PharmCAT JAR,
                positions file) for Windows portable installs
```

## Quick start

```powershell
# --- backend ---
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1                 # bash: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                       # fill in real keys
python -m app.knowledge_base.seed            # users, demo patients, RAG corpus
uvicorn app.main:app --reload --port 8000

# --- frontend (in a second terminal) ---
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

Optional extras:

```powershell
# Add a fifth demo patient (Greek-named, full biomarker set + VCF;
# exercises the PGx -> ML bridge with a homozygous GLP1R variant)
cd backend
python -m _smoke.seed_patient5
```

## Demo accounts

After running the seed script:

| Email | Password | Role | Profile |
|---|---|---|---|
| `clinician@metnav.dev` | `metnav-demo` | clinician | Δρ. Ελένη Παπαδοπούλου — sees all five demo patients |
| `patient@metnav.dev` | `metnav-demo` | patient | Μαρία Δημητρίου — sees only her own record at `/`, `/my/data`, `/my/plan`, `/my/upload` |

Seeded patients:

| MRN | Name | Profile |
|---|---|---|
| MN-1001 | Μαρία Δημητρίου | Pre-diabetes, lifestyle-responsive |
| MN-1002 | Γιώργος Αντωνίου | T2D, BMI 35, GLP-1 candidate |
| MN-1003 | Σοφία Νικολάου | Metformin-naive T2D |
| MN-1004 | Κώστας Παπαδημητρίου | Multi-risk, shift worker, HTN, HbA1c 8.6% |
| MN-1005 | Νίκος Καραγιάννης | T2D + obesity; homozygous GLP1R Ser/Ser — PGx bridge exemplar |

## Configuration

Environment variables live in `backend/.env` (gitignored). Copy
`backend/.env.example` and fill in. The most important knobs:

### LLM providers

Two endpoints supported at once. Roles route to one or the other.

```ini
# Primary — fast chat model for most roles
LLM_PROVIDER=azure                       # stub | openai | vllm | azure | azure_responses
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://<resource>.cognitiveservices.azure.com
AZURE_API_VERSION=2025-01-01-preview
MODEL_CLINICAL_REASONING=gpt-4.1
MODEL_PATIENT_EXPLANATION=gpt-4.1
# ... etc per role

# Secondary (optional) — deeper reasoning for selected roles
LLM_PROVIDER_2=azure_responses
OPENAI_API_KEY_2=...
OPENAI_BASE_URL_2=https://<resource2>.cognitiveservices.azure.com
MODEL_PATIENT_EXPLANATION_2=gpt-5.4-pro

# Route only patient_explanation to the secondary
ROLE_PROVIDER_PATIENT_EXPLANATION=secondary
```

Adaptive watchdog: slow responses on the reasoning endpoint downgrade
`reasoning_effort` one notch (`xhigh → high → medium → low → minimal`)
and the lower setting sticks for the rest of the process.

### Embeddings

```ini
EMBEDDING_PROVIDER=biobert               # stub | openai | azure | biobert
EMBEDDING_MODEL=text-embedding-3-small
```

The `stub` embedder is hash-based — fine for wiring the pipeline up
offline, but retrieval quality is dominated by lexical overlap.
Switch to `biobert` (local, ~400 MB first-use download) or `azure`
for real semantic retrieval. After switching, re-ingest:

```powershell
python -m app.knowledge_base.seed     # rebuilds the guideline RAG
# studies need to be re-uploaded
```

### Marker (study PDF parsing)

Marker drives the study RAG ingestion. Its 5th-stage table-correction
LLM defaults to Google Gemini.

```ini
MARKER_ENABLED=true
MARKER_USE_LLM=true
GEMINI_API_KEY=...                       # https://aistudio.google.com/app/apikey
GEMINI_MODEL_NAME=gemini-2.5-flash       # or gemini-2.5-pro for dense numeric tables
GEMINI_MAX_RETRIES=4
GEMINI_TIMEOUT=120
GEMINI_RETRY_WAIT_TIME=5
```

A patched `RetryingGoogleGeminiService` (see
`backend/app/services/marker_patch.py`) extends Marker's upstream retry
codes from `{429, 443, 503}` to also include `{408, 500, 502, 504}` —
transient Gemini 504s no longer leave a table un-corrected.

### PharmCAT (pharmacogenomics)

```ini
PHARMCAT_MODE=jar                        # jar | docker | disabled
PHARMCAT_JAR=/path/to/pharmcat-3.2.0-all.jar
PHARMCAT_JAVA=/path/to/java
PHARMCAT_POSITIONS=/path/to/pharmcat_positions_3.2.0.vcf
PHARMCAT_PREPROCESS=true
```

`jar` mode needs Java 17+; `docker` mode just needs Docker on the host.
The included Python preprocessor fills missing positions as
reference-homozygous so real lab VCFs (variant-sites only) actually
produce PharmCAT diplotypes instead of `Unknown/Unknown`. Details in
[docs/pharmacogenomics.md](docs/pharmacogenomics.md).

See [backend/.env.example](backend/.env.example) for the full set with
defaults and comments.

## Modules

### Module 1 — archetype + first-pass intervention

`backend/app/ml/model.py`. 4-cluster K-Means over the 21-feature
`FeatureVector`, plus four per-intervention logistic regressions
(lifestyle / metformin / GLP-1 / combination). SHAP-style contributions
from the LogReg pipelines drive the "Why this recommendation?" chart.

### Module 2 — extended ML

`backend/app/ml/profile.py` builds a layered profile from the patient's
observation history:

```
demographics  (age, sex, height, smoking)
clinical      (glycemic, lipids, liver, renal, body comp, vitals)
lifestyle     (activity, sleep, nutrition, stress)
genomic       (9 PRS z-scores + 4 PGx response-class one-hots)
microbiome    (alpha diversity, F/B ratio, key taxa, SCFA score)
```

Three artifacts trained on synthetic data:

- **`baseline_risk`** — XGBoost classifiers for 5-yr T2D, 10-yr CV,
  NAFLD progression, CKD progression; XGBoost regressors for 6 / 12 / 24-
  month trajectories of HbA1c, weight, CV risk, FIB-4. SHAP per-feature
  attributions on the composite risk surface as `top_drivers`.
- **`intervention_response`** — PyTorch multi-task NN, intervention
  + intensity + duration → biomarker delta vector (HbA1c / weight / LDL
  / systolic BP / ALT). MC-dropout for 80% CI; CATE uplift vs lifestyle
  via paired forward passes; LogReg propensity model for treatment
  policy support.
- **`adherence`** — Cox-PH hazard for medication dropout at 180 days.

All three accept a Module 2 `intervention` value:
`lifestyle | pharmacotherapy_metformin | pharmacotherapy_glp1 |
pharmacotherapy_sglt2 | mediterranean_diet | behavioural_coaching |
combination`.

## Patient front-end

The React app branches on `user.role` inside `App.tsx`. Patient users
get a sibling shell at `frontend/src/patient/`:

- `/` — greeting + 3 nav cards
- `/my/data` — observation categories rendered in lay language
  ("Blood sugar", "Cholesterol", "Kidney health", …) with per-category
  "have data / nothing yet" indicators and a profile-coverage gauge
- `/my/plan` — top recommendation in friendly intervention names,
  the LLM `patient_explanation` verbatim, intervention options as
  `Likely to help / May help / Less likely to help` likelihood bands
  (no raw probabilities or SHAP), and a "Things to watch for" block
  built from the safety check
- `/my/upload` — same upload mechanic as the clinician panel but
  with patient copy and friendly status labels
  (`Received / Looking through it / Added to your file / Couldn't read it`)

Clinical-to-lay label maps live in
[`frontend/src/patient/lib/labels.ts`](frontend/src/patient/lib/labels.ts).

The backend already enforces "patient users see only their own record"
(`get_patient_for_user` in `backend/app/deps.py`), so the patient shell
needs no extra authorization plumbing.

## Pharmacogenomics pipeline

Two tracks run in parallel on every VCF upload:

1. **PharmCAT** (when configured) — official PharmGKB CPIC star-allele
   calling for CYP2C9, CYP2C19, SLCO1B1, and anything else PharmCAT
   covers. Source of truth for star-allele calls.
2. **Direct-SNP track** — pure-Python VCF scanner for the seven
   metabolic-syndrome single-SNP genes that aren't in PharmCAT's
   purview: TCF7L2, KCNJ11, PPARG, GLP1R, SLC22A1 (OCT1),
   SLC47A1 (MATE1), ABCC8. Plus a simplified star-allele fallback
   for the three CPIC genes when PharmCAT is disabled.

Findings persist as `pharmacogenomics` observations. A bridge step
(`derive_genomic_observation_payload`) then writes a separate `genomic`
observation containing `glp1_response_class` and / or
`metformin_response_class` derived from the findings, so the Module 2
intervention-response NN actually applies its PGx modifiers
(`-0.30 × glp1_pgx_poor`, `-0.40 × metformin_pgx_poor`, etc.).

Concrete demo: `MN-1005` (Νίκος Καραγιάννης) has a clinical profile
that lands him in the GLP-1 Candidate archetype, but his homozygous
GLP1R Ser168/Ser168 genotype derives a `glp1_response_class="poor"`,
which the NN's modifier pushes through to drop GLP-1 from the top of
the ranking to dead last — combination therapy bubbles up instead.

## Recommendation agent

A LangGraph state machine runs ten nodes per recommendation:

| Node | Role / model | Output |
|---|---|---|
| `plan` | planning LLM | list of steps |
| `brief` | (no LLM) | no-hallucination patient brief from real observations + Module 2 baseline risk |
| `predict` | (Module 1) | feature vector, ranked interventions, contributions |
| `drivers_narrative` | clinical_reasoning LLM | 2-3 sentence "why these features drove the recommendation" narrative |
| `retrieve` | (no LLM) | guideline RAG hits |
| `match_studies` | (no LLM) | patient-matched clinical studies via study RAG |
| `analyze` | clinical_reasoning LLM | full clinician analysis |
| `simulate` | (no LLM) | deterministic 6-month projections under each intervention |
| `safety` | ddi LLM | drug interactions, contraindications, monitoring, severity |
| `explain` | patient_explanation LLM | lay-language explanation for the patient view |

Output is cached per `(patient_id, fingerprint)` where the fingerprint
covers the patient's observations and the current study corpus. A
manual `Force re-run` from the UI bypasses the cache.

## Documentation

- [docs/architecture.md](docs/architecture.md) — full module breakdown
- [docs/data_model.md](docs/data_model.md) — observation schema, per-category metric keys
- [docs/pharmacogenomics.md](docs/pharmacogenomics.md) — PharmCAT integration, VCF preprocessing, gene catalog
- [docs/study_rag.md](docs/study_rag.md) — study ingestion, Marker pipeline, BioBERT embeddings
- [docs/deploying.md](docs/deploying.md) — production deployment notes
- [docs/no_hallucination_audit.md](docs/no_hallucination_audit.md) — how the agent avoids inventing values

---

## Disclaimer

MetNav is a research prototype. All trained models use synthetic data;
no clinical validation has been performed. The pipeline is intended as
an architecture demonstration. It must not be used to make actual
clinical decisions. Always consult a qualified healthcare professional.
