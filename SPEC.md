# MetNav — Technical & Functional Specification

**Version:** 1.0  
**Project:** MetNav — Metabolic Intervention Navigator  
**Purpose:** Clinical decision-support prototype for metabolic disease management  

> **CRITICAL DISCLAIMER:** This is a research prototype trained entirely on **synthetic data**. No clinical validation has been performed. It is not a medical device and **must not be used** for actual clinical decisions.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Technology Stack](#3-technology-stack)
4. [Directory Structure](#4-directory-structure)
5. [Database Schema](#5-database-schema)
6. [Observation Data Model](#6-observation-data-model)
7. [API Reference](#7-api-reference)
8. [ML Models & Prediction Pipeline](#8-ml-models--prediction-pipeline)
9. [LangGraph Recommendation Agent](#9-langgraph-recommendation-agent)
10. [LLM Provider Abstraction](#10-llm-provider-abstraction)
11. [RAG Pipelines](#11-rag-pipelines)
12. [Document Extraction Pipeline](#12-document-extraction-pipeline)
13. [Pharmacogenomics Pipeline](#13-pharmacogenomics-pipeline)
14. [Frontend Architecture](#14-frontend-architecture)
15. [Configuration & Environment Variables](#15-configuration--environment-variables)
16. [Setup & Quick Start](#16-setup--quick-start)
17. [Testing & Demo Data](#17-testing--demo-data)
18. [Deployment](#18-deployment)
19. [Design Patterns & Conventions](#19-design-patterns--conventions)
20. [Limitations & Roadmap](#20-limitations--roadmap)

---

## 1. Project Overview

MetNav is a full-stack clinical decision-support application for metabolic disease management (primarily T2D, obesity, metabolic syndrome). Given a patient's multimodal data — labs, wearables, diet, genomics, pharmacogenomics, microbiome — it:

1. **Profiles** the patient into one of four ML archetypes (lifestyle-responsive, GLP-1 candidate, metformin baseline, combination-therapy).
2. **Ranks** intervention options (lifestyle, GLP-1 pharmacotherapy, metformin, SGLT2, combinations) by predicted efficacy using a three-module ML engine.
3. **Grounds** recommendations in clinical guidelines (ADA/EASD/NICE) and patient-matched clinical studies via RAG.
4. **Explains** decisions in clinician-facing technical language and separately in patient-friendly lay language.
5. **Checks safety** — DDIs, contraindications, pharmacogenomics, organ function.

### Functional Scope

| Capability | Status |
|---|---|
| Multi-category observation ingestion | ✅ 16 categories |
| Document upload + LLM extraction | ✅ PDF, PNG, JPEG, WebP |
| VCF / Pharmacogenomics processing | ✅ PharmCAT + SNP fallback |
| Module 1 — Archetype + intervention ranking | ✅ KMeans + LogReg |
| Module 2 — Extended risk, response, adherence | ✅ XGBoost + PyTorch + Cox |
| LangGraph 10-node recommendation agent | ✅ Full pipeline |
| Guideline RAG | ✅ Chroma, ADA/EASD/NICE |
| Study RAG (clinical trial matching) | ✅ Marker PDF + BioBERT |
| Role-based UI (clinician / patient) | ✅ React shell branching |
| Recommendation caching (fingerprint-based) | ✅ SHA-256 invalidation |
| JWT authentication | ✅ |
| Docker deployment | ✅ |

---

## 2. System Architecture

### High-Level Diagram

```
┌─────────────────────────────────────────┐
│  Browser (React 18 + Vite + TypeScript)  │
│  ┌──────────────┐  ┌────────────────┐   │
│  │ Clinician UI │  │  Patient Shell │   │
│  │ (full panels)│  │ (lay language) │   │
│  └──────────────┘  └────────────────┘   │
└────────────────┬────────────────────────┘
                 │ HTTP /api
┌────────────────▼────────────────────────┐
│  FastAPI 0.115  +  SQLAlchemy 2.0       │
│  JWT Auth   │  Pydantic v2 validation   │
└──┬───────┬───┬────────┬────────┬────────┘
   │       │   │        │        │
   ▼       ▼   ▼        ▼        ▼
Module1  Module2  PGx   RAG    Agent
KMeans   XGB+     Pharm Chroma  Lang
+LogReg  PyTorch  CAT   +       Graph
         +Cox     +SNP  Bert    10-node
   │       │              │       │
   └───────┴──────────────┴───────┘
                   │
              SQLite DB
              (metnav.db)
```

### Request Flow (Recommendation)

```
GET /api/patients/{id}/agent/recommendation
  │
  ├─ Cache hit? → return cached JSON
  │
  └─ Cache miss:
       plan → brief → predict → drivers_narrative
           → retrieve (guidelines) → match_studies
           → analyze → simulate → safety → explain
       → store in recommendation_cache
       → return response
```

### Key Architectural Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Database | SQLite | Zero-infra for prototype; swap to Postgres for prod |
| Vector store | Chroma (persistent) | Self-hosted, no external service needed |
| Agent framework | LangGraph | Deterministic node graph, easy to extend |
| ML serialization | joblib | scikit-learn / XGBoost native; PyTorch state dict inside |
| Embeddings (dev) | Stub (hash-based) | No model downloads required for first run |
| LLM provider | Pluggable (5 backends) | Runs offline (stub) or connects to cloud |
| Frontend state | Zustand + React Query | Server state separated from client/UI state |
| Auth | JWT + bcrypt | Stateless, suitable for prototype scale |

---

## 3. Technology Stack

### Backend

| Layer | Library | Version |
|---|---|---|
| Web framework | FastAPI | 0.115.0 |
| ORM | SQLAlchemy | 2.0.35 |
| Validation | Pydantic | 2.9.2 |
| Auth | python-jose, passlib | latest |
| ML — clustering/logistic | scikit-learn | 1.5.2 |
| ML — gradient boosting | XGBoost | 2.1.1 |
| ML — neural network | PyTorch | 2.5.1 |
| ML — survival analysis | lifelines | 0.29.0 |
| ML — explainability | SHAP | 0.46.0 |
| Model serialization | joblib | 1.4.2 |
| Agent orchestration | LangGraph | 0.2.34 |
| LLM SDK | LangChain + langchain-core | 0.3.0 / 0.3.5 |
| Vector store | Chroma | 0.5.5 |
| Transformers (embeddings) | Hugging Face Transformers | 4.40+ |
| PDF parsing | Marker-PDF | 1.10+ |
| Async HTTP | httpx | 0.27.2 |
| PDF text extraction | pypdf | latest |

### Frontend

| Layer | Library | Version |
|---|---|---|
| UI framework | React | 18.3.1 |
| Build tool | Vite | 5.4.8 |
| Language | TypeScript | 5.6.2 |
| Routing | React Router | 6.27.0 |
| Styling | Tailwind CSS | 3.4.13 |
| Server state | TanStack React Query | 5.59.0 |
| Client state | Zustand | 4.5.5 |
| Charts | Recharts | 2.13.0 |

### Optional / External

| Component | Library / Service | Notes |
|---|---|---|
| Pharmacogenomics | PharmCAT 3.2.0 | Requires Java 17+ (JDK bundled in `tools/`) |
| Table correction | Google Gemini API | For Marker PDF table parsing |
| Cloud LLM | Azure OpenAI / OpenAI | Configurable per role |
| Local LLM | vLLM | Self-hosted OpenAI-compatible endpoint |
| Local embeddings | dmis-lab/biobert-v1.1 | ~400 MB download |

---

## 4. Directory Structure

```
MetNav - Git/
│
├── README.md                          Project overview & quick start
├── docker-compose.yml                 Dev container setup
├── .gitignore
├── SPEC.md                            ← this file
│
├── backend/
│   ├── .env.example                   Configuration template (copy to .env)
│   ├── Dockerfile                     Container build
│   ├── requirements.txt               Python dependencies
│   ├── module2.json                   Module 2 config overrides
│   ├── pharmcat.log                   PharmCAT execution log
│   │
│   ├── app/
│   │   ├── main.py                    FastAPI entry point, router registration, startup
│   │   ├── config.py                  Pydantic Settings (reads .env)
│   │   ├── db.py                      SQLAlchemy engine + session + Base; auto-creates tables
│   │   ├── security.py                JWT creation/verification + bcrypt hashing
│   │   ├── deps.py                    Dependency injection: get_db, get_current_user,
│   │   │                              require_clinician, get_patient_or_403
│   │   │
│   │   ├── models/                    SQLAlchemy ORM table definitions
│   │   │   ├── user.py                User, UserRole enum
│   │   │   ├── patient.py             Patient
│   │   │   ├── observations.py        Observation (polymorphic JSON metrics)
│   │   │   ├── documents.py           Document upload metadata
│   │   │   ├── study.py               Study + StudyChunk
│   │   │   └── recommendation_cache.py  Per-patient fingerprint cache
│   │   │
│   │   ├── schemas/                   Pydantic request/response models
│   │   │   ├── user.py                UserCreate, LoginRequest, TokenResponse
│   │   │   ├── patient.py             PatientCreate, PatientUpdate, PatientOut
│   │   │   ├── observations.py        Per-category metric schemas (16 schemas)
│   │   │   ├── predictions.py         Module 1/2 response types
│   │   │   ├── recommendations.py     Full agent response schema
│   │   │   └── study.py               StudyOut, StudyMatchOut
│   │   │
│   │   ├── routers/                   HTTP endpoint handlers (thin; business logic in services)
│   │   │   ├── auth.py                /api/auth/*
│   │   │   ├── users.py               /api/users/*
│   │   │   ├── patients.py            /api/patients/*
│   │   │   ├── observations.py        /api/patients/{id}/observations
│   │   │   ├── documents.py           /api/patients/{id}/documents
│   │   │   ├── predictions.py         /api/patients/{id}/predict, /profile
│   │   │   ├── module2.py             /api/patients/{id}/module2, /risk, /stratification, ...
│   │   │   ├── genomics.py            /api/patients/{id}/genomics/*
│   │   │   ├── studies.py             /api/studies/*
│   │   │   └── agent.py               /api/patients/{id}/agent/recommendation
│   │   │
│   │   ├── services/                  Business logic & ML inference
│   │   │   ├── llm_provider.py        LLM abstraction (stub/openai/vllm/azure)
│   │   │   ├── agent_graph.py         LangGraph 10-node orchestration
│   │   │   ├── document_extraction.py PDF/image → structured observations via LLM vision
│   │   │   ├── prediction.py          Module 1 inference wrapper
│   │   │   ├── module2.py             Module 2 bundle (2a + 2b + 2c)
│   │   │   ├── rag.py                 Guideline RAG (Chroma + embeddings)
│   │   │   ├── study_rag.py           Study ingestion + patient matching
│   │   │   ├── genomics.py            VCF parsing, PharmCAT bridge, SNP lookup
│   │   │   └── marker_patch.py        Marker retry/timeout patch
│   │   │
│   │   ├── ml/                        Feature engineering and model implementations
│   │   │   ├── features.py            20-feature vector builder; DEFAULTS dict
│   │   │   ├── model.py               Module 1: KMeans + LogReg train/predict
│   │   │   ├── profile.py             Module 2 extended profile builder (~60 features)
│   │   │   ├── stratifier.py          A-E archetype rule engine
│   │   │   ├── baseline_risk.py       Module 2a: XGBoost risk + trajectory
│   │   │   ├── intervention_response.py  Module 2b: PyTorch NN + MC-dropout
│   │   │   ├── adherence.py           Module 2c: Cox PH + XGBoost classifier
│   │   │   ├── genomics_variants.py   SNP catalog & lookup functions
│   │   │   └── train.py               Synthetic data generation + model training
│   │   │
│   │   └── knowledge_base/
│   │       ├── guidelines.py          Hand-curated ADA/EASD/NICE guideline snippets
│   │       └── seed.py                First-run seeder: corpus ingestion + demo users
│   │
│   ├── tests/
│   │   ├── __init__.py
│   │   └── test_smoke.py              Basic smoke tests
│   │
│   ├── _smoke/                        Reproducible demo & audit scripts
│   │   ├── seed_patient5.py           Add 5th demo patient (PGx bridge exemplar)
│   │   ├── audit.py                   Hallucination audit (no synthetic data in briefs)
│   │   ├── make_vcf.py                Synthetic VCF generator
│   │   ├── make_study_pdf.py          Synthetic study PDF generator
│   │   ├── *.json                     Test payloads (audit, M2, PGx, cache)
│   │   ├── baseline_check/            PharmCAT validation fixtures
│   │   ├── iso_check/
│   │   └── pharmcat_check/
│   │
│   └── data/                          Runtime artifacts (gitignored except structure)
│       ├── metnav.db                  SQLite database
│       ├── models/                    Trained model .joblib files
│       ├── vector_store/              Chroma persistent index
│       ├── seed/                      Guideline corpus text files
│       └── uploads/patient_{id}/
│           ├── genomics/              Uploaded VCF files
│           └── studies/               Uploaded study PDFs
│
├── frontend/
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts                 Proxy: /api → localhost:8000
│   ├── tailwind.config.js
│   │
│   └── src/
│       ├── main.tsx                   React entry; QueryClient; AuthProvider
│       ├── App.tsx                    Route tree (public vs protected vs patient)
│       │
│       ├── auth/
│       │   └── AuthProvider.tsx       JWT storage (localStorage); user context; role check
│       │
│       ├── api/
│       │   └── client.ts              Typed fetch wrapper; all API methods
│       │
│       ├── lib/
│       │   ├── types.ts               TypeScript interfaces (mirrors backend schemas)
│       │   ├── hooks.ts               Custom React hooks (usePatient, usePrediction, etc.)
│       │   └── labels.ts              HCP metric display names
│       │
│       ├── components/                Clinician-facing shared components
│       │   ├── Layout.tsx             Top nav + sidebar wrapper
│       │   ├── CategoryCard.tsx       One observation category (expandable)
│       │   ├── CoverageBar.tsx        Data completeness bar
│       │   ├── CoverageGauge.tsx      Radial gauge variant
│       │   ├── DocumentsListCard.tsx  Upload history
│       │   ├── ExplainabilityPanel.tsx  SHAP waterfall chart
│       │   ├── InterventionBar.tsx    Horizontal probability bar
│       │   ├── InterventionTable.tsx  Ranked intervention table
│       │   ├── MatchedStudiesPanel.tsx  Study RAG results
│       │   ├── PharmacogenomicsPanel.tsx  PGx gene/diplotype/phenotype table
│       │   ├── RiskScores.tsx         Module 2a risk probability cards
│       │   ├── StratificationCard.tsx A-E archetype badge + description
│       │   ├── TrajectoryChart.tsx    Recharts biomarker projection chart
│       │   ├── UploadDocsCard.tsx     Drag-and-drop document upload
│       │   ├── VcfUpload.tsx          VCF upload with status polling
│       │   ├── MetricSparkline.tsx    Mini sparkline for time-series metrics
│       │   └── HeaderMetrics.tsx      Key metrics bar at top of patient view
│       │
│       ├── pages/                     Clinician routes
│       │   ├── Login.tsx              JWT login form
│       │   ├── PatientsList.tsx       Panel list + inline quick-add
│       │   ├── PatientDetail.tsx      16 category cards + Module 1 profile
│       │   ├── Module2.tsx            Extended risk / response / adherence panels
│       │   ├── Recommendation.tsx     Full LangGraph agent output page
│       │   └── Studies.tsx            Study management + upload
│       │
│       └── patient/                   Patient-facing shell
│           ├── PatientShell.tsx       Role branch: if user.role === 'patient'
│           ├── components/
│           │   └── UnlinkedState.tsx  Shown when patient account not linked to a record
│           ├── lib/
│           │   └── labels.ts          Lay-language metric name map
│           └── pages/
│               ├── Home.tsx           Greeting, navigation cards
│               ├── MyData.tsx         Observation categories in lay language
│               ├── MyPlan.tsx         Top recommendation + likelihood bands + safety
│               └── MyUpload.tsx       Document/VCF upload with friendly status
│
├── docs/
│   ├── architecture.md                System design narrative
│   ├── data_model.md                  Observation schema + feature dictionaries
│   ├── pharmacogenomics.md            VCF/PharmCAT integration walkthrough
│   ├── study_rag.md                   Study ingestion pipeline
│   └── deploying.md                   Production deployment guide
│
└── tools/
    └── jdk-21.0.11+10/               Embedded Windows JDK for PharmCAT (optional)
        └── bin/java.exe
```

---

## 5. Database Schema

SQLAlchemy creates all tables automatically on first run (`db.py: Base.metadata.create_all`). The database is SQLite at `backend/data/metnav.db`.

### `users`

```sql
id            INTEGER PRIMARY KEY AUTOINCREMENT
email         VARCHAR UNIQUE NOT NULL
full_name     VARCHAR NOT NULL
hashed_password VARCHAR NOT NULL
role          VARCHAR NOT NULL  -- 'clinician' | 'patient' | 'admin'
is_active     BOOLEAN DEFAULT TRUE
patient_id    INTEGER REFERENCES patients(id) NULLABLE
              -- for patient-tier users; links their account to their record
created_at    DATETIME DEFAULT now()
```

### `patients`

```sql
id            INTEGER PRIMARY KEY AUTOINCREMENT
mrn           VARCHAR UNIQUE NULLABLE          -- medical record number
full_name     VARCHAR NOT NULL
date_of_birth DATE NULLABLE
sex           VARCHAR NULLABLE                 -- 'M' | 'F' | 'other'
height_cm     FLOAT NULLABLE
notes         VARCHAR(2000) NULLABLE
clinician_id  INTEGER REFERENCES users(id) NULLABLE
created_at    DATETIME DEFAULT now()
updated_at    DATETIME DEFAULT now()
```

### `observations`

```sql
id            INTEGER PRIMARY KEY AUTOINCREMENT
patient_id    INTEGER REFERENCES patients(id) NOT NULL
category      VARCHAR NOT NULL
              -- 'glycemic' | 'nutrition' | 'activity' | 'sleep' | 'stress_mh'
              -- | 'vitals' | 'body_composition' | 'adherence' | 'gut'
              -- | 'environmental' | 'lipids' | 'liver' | 'renal'
              -- | 'genomic' | 'microbiome' | 'pharmacogenomics'
observed_on   DATE NOT NULL
source        VARCHAR NOT NULL
              -- 'cgm' | 'wearable' | 'food-app' | 'document' | 'manual'
              -- | 'ngs' | 'lab' | 'microbiome' | etc.
confidence    FLOAT DEFAULT 1.0               -- 0.0 to 1.0
metrics       JSON NOT NULL                   -- validated per-category dict
document_id   INTEGER REFERENCES documents(id) NULLABLE
created_at    DATETIME DEFAULT now()
```

**Design note:** All observation categories share one table. The `metrics` JSON column holds category-specific fields validated at the API layer by per-category Pydantic schemas. There are no separate tables per category — this is intentional for flexibility.

### `documents`

```sql
id                  INTEGER PRIMARY KEY AUTOINCREMENT
patient_id          INTEGER REFERENCES patients(id) NOT NULL
uploaded_by_id      INTEGER REFERENCES users(id) NULLABLE
filename            VARCHAR NOT NULL
content_type        VARCHAR NOT NULL           -- MIME type
size_bytes          INTEGER NOT NULL
storage_path        VARCHAR NOT NULL           -- relative path under UPLOAD_DIR
status              VARCHAR NOT NULL
                    -- 'uploaded' | 'processing' | 'extracted' | 'failed'
extraction_summary  TEXT NULLABLE
error_message       TEXT NULLABLE
created_at          DATETIME DEFAULT now()
```

### `studies`

```sql
id                  INTEGER PRIMARY KEY AUTOINCREMENT
title               VARCHAR NOT NULL
authors             VARCHAR NULLABLE
journal             VARCHAR NULLABLE
year                INTEGER NULLABLE
doi                 VARCHAR NULLABLE
pmid                VARCHAR NULLABLE
intervention_class  VARCHAR NULLABLE           -- 'lifestyle' | 'glp1' | etc.
population_summary  TEXT NULLABLE
cohort_size         INTEGER NULLABLE
cohort_min_age      FLOAT NULLABLE
cohort_max_age      FLOAT NULLABLE
cohort_min_bmi      FLOAT NULLABLE
cohort_max_bmi      FLOAT NULLABLE
cohort_min_hba1c    FLOAT NULLABLE
cohort_max_hba1c    FLOAT NULLABLE
cohort_sex          VARCHAR NULLABLE           -- 'mixed' | 'M' | 'F'
primary_outcome     TEXT NULLABLE
duration_months     FLOAT NULLABLE
eligibility_keywords VARCHAR NULLABLE
metadata_json       JSON NOT NULL DEFAULT '{}'
filename            VARCHAR NOT NULL
storage_path        VARCHAR NOT NULL
status              VARCHAR NOT NULL
                    -- 'uploaded' | 'parsing' | 'chunking' | 'embedding' | 'ready' | 'failed'
error_message       TEXT NULLABLE
chunk_count         INTEGER DEFAULT 0
uploaded_by_id      INTEGER REFERENCES users(id) NULLABLE
created_at          DATETIME DEFAULT now()
```

### `study_chunks`

```sql
id            INTEGER PRIMARY KEY AUTOINCREMENT
study_id      INTEGER REFERENCES studies(id) NOT NULL
chunk_idx     INTEGER NOT NULL
chunk_type    VARCHAR NOT NULL               -- 'text' | 'table_summary' | 'title' | 'abstract'
text          TEXT NOT NULL                 -- what gets embedded
full_content  TEXT NULLABLE                 -- original HTML for table_summary chunks
page          INTEGER NULLABLE
section       VARCHAR NULLABLE
embedding_id  VARCHAR NOT NULL              -- vector store document ID
created_at    DATETIME DEFAULT now()
```

### `recommendation_cache`

```sql
id                  INTEGER PRIMARY KEY AUTOINCREMENT
patient_id          INTEGER REFERENCES patients(id) UNIQUE NOT NULL
                    -- one row per patient; overwritten on change
fingerprint         VARCHAR(64) NOT NULL     -- SHA-256 of inputs
response_json       TEXT NOT NULL            -- full agent response as JSON string
generation_seconds  FLOAT NOT NULL
created_at          DATETIME DEFAULT now()
used_at             DATETIME DEFAULT now()
```

**Cache invalidation:** The fingerprint is SHA-256 of `patient.updated_at + all observations (sorted by id) + study corpus digest`. Any new observation or patient update recomputes the fingerprint, causing a cache miss and fresh generation.

---

## 6. Observation Data Model

Each of the 16 categories has a dedicated Pydantic metrics schema defined in `backend/app/schemas/observations.py`. Below are the full metric definitions.

### `glycemic`
```
hba1c_pct                FLOAT   — HbA1c percentage
fasting_glucose_mgdl     FLOAT   — Fasting glucose mg/dL
time_in_range_pct        FLOAT   — CGM time in range (70–180 mg/dL)
glucose_cv_pct           FLOAT   — Coefficient of variation %
postprandial_peak_mgdl   FLOAT   — Post-meal glucose peak
avg_glucose_mgdl         FLOAT   — Average glucose
```

### `nutrition`
```
calories_kcal            FLOAT
carbs_g                  FLOAT
protein_g                FLOAT
fat_g                    FLOAT
fiber_g                  FLOAT
alcohol_units            FLOAT   — Standard drink units per day
eating_window_hours      FLOAT   — Time-restricted eating window
```

### `activity`
```
steps_per_day                INTEGER
exercise_minutes_per_week    INTEGER
vigorous_minutes             INTEGER
moderate_minutes             INTEGER
sedentary_minutes_per_day    INTEGER
```

### `sleep`
```
total_sleep_hours        FLOAT
deep_sleep_hours         FLOAT
rem_sleep_hours          FLOAT
sleep_efficiency_pct     FLOAT
awakenings_per_night     INTEGER
sleep_onset_minutes      FLOAT   — Sleep latency
```

### `stress_mh`
```
perceived_stress_0_10    FLOAT   — PSS-style 0–10 scale
mood_0_10                FLOAT
hrv_ms                   FLOAT   — Heart rate variability (ms)
phq9                     INTEGER — Depression screen (0–27)
gad7                     INTEGER — Anxiety screen (0–21)
mindfulness_minutes      FLOAT   — Daily meditation/mindfulness
```

### `vitals`
```
heart_rate_bpm           INTEGER
systolic_mmhg            INTEGER
diastolic_mmhg           INTEGER
spo2_pct                 FLOAT   — Oxygen saturation
body_temperature_c       FLOAT
```

### `body_composition`
```
weight_kg                FLOAT
bmi                      FLOAT
body_fat_pct             FLOAT
waist_cm                 FLOAT
visceral_fat_index       FLOAT
muscle_mass_kg           FLOAT
```

### `adherence`
```
medication_name          STRING
taken                    BOOLEAN
dose                     FLOAT
intended_dose_time       TIME
actual_dose_time         TIME
side_effects             LIST[STRING]
refill_due_date          DATE
```

### `gut`
```
bowel_frequency_per_day  FLOAT
bristol_scale            INTEGER — Bristol stool form scale (1–7)
bloating_0_10            FLOAT
nausea_0_10              FLOAT
abdominal_pain_0_10      FLOAT
```

### `environmental`
```
shift_work               BOOLEAN
travel_timezones_crossed INTEGER
screen_time_hours        FLOAT
sunlight_minutes         FLOAT
smoking_status           STRING  — 'never' | 'former' | 'current'
```

### `lipids`
```
total_cholesterol        FLOAT   — mg/dL
ldl                      FLOAT
hdl                      FLOAT
triglycerides            FLOAT
apob                     FLOAT   — Apolipoprotein B mg/dL
lpa_nmol_l               FLOAT   — Lipoprotein(a)
non_hdl                  FLOAT
```

### `liver`
```
alt                      FLOAT   — Alanine aminotransferase U/L
ast                      FLOAT   — Aspartate aminotransferase U/L
ggt                      FLOAT   — Gamma-glutamyltransferase U/L
alp                      FLOAT   — Alkaline phosphatase U/L
bilirubin                FLOAT   — Total bilirubin mg/dL
albumin                  FLOAT   — g/dL
fib4_index               FLOAT   — Fibrosis-4 index
fatty_liver_index        FLOAT   — FLI score 0–100
```

### `renal`
```
egfr                     FLOAT   — eGFR mL/min/1.73m²
creatinine               FLOAT   — mg/dL
urine_acr                FLOAT   — Urine albumin:creatinine ratio mg/g
bun                      FLOAT   — Blood urea nitrogen mg/dL
potassium                FLOAT   — Serum potassium mEq/L
```

### `genomic`
```
t2d_prs_z                FLOAT   — T2D polygenic risk score z
obesity_prs_z            FLOAT
cv_prs_z                 FLOAT   — Cardiovascular PRS
nafld_prs_z              FLOAT
ckd_prs_z                FLOAT
hba1c_prs_z              FLOAT
insulin_resistance_prs_z FLOAT
triglycerides_prs_z      FLOAT
ldl_prs_z                FLOAT
glp1_response_class      STRING  — 'high_responder' | 'average' | 'poor_responder'
metformin_response_class STRING  — 'high_responder' | 'average' | 'poor_responder'
ancestry                 STRING  — Self-reported ancestry
panel                    STRING  — Genotyping panel identifier
```

### `microbiome`
```
shannon_alpha            FLOAT   — Shannon α-diversity index
fb_ratio                 FLOAT   — Firmicutes/Bacteroidetes ratio
bacteroidetes_pct        FLOAT
firmicutes_pct           FLOAT
akkermansia_pct          FLOAT   — Akkermansia muciniphila relative abundance
lactobacillus_pct        FLOAT
bifidobacterium_pct      FLOAT
dysbiosis_score          FLOAT   — 0–1 dysbiosis index
scfa_score               FLOAT   — Short-chain fatty acid production score
ba_score                 FLOAT   — Bile acid metabolism score
glycemic_response_phenotype STRING  — 'high_glycemic_responder' | 'low_glycemic_responder' | 'average'
```

### `pharmacogenomics`
```
gene                     STRING  — e.g. 'CYP2C19', 'GLP1R'
diplotype                STRING  — e.g. '*1/*2'
phenotype                STRING  — e.g. 'Intermediate Metabolizer'
activity_score           FLOAT   — CPIC activity score
affected_drugs           LIST[STRING]
rsid                     STRING  — Lead rsID (for SNP-lookup entries)
source                   STRING  — 'pharmcat' | 'snp-lookup'
```

---

## 7. API Reference

All endpoints require JWT Bearer token except `/api/auth/login` and `/api/health`.

Authorization is enforced at `backend/app/deps.py`:
- `require_clinician`: role must be `clinician` or `admin`
- `get_patient_or_403`: clinician sees any patient in their panel; patient sees only their linked record

### Authentication

| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/api/auth/login` | None | Email + password → JWT token |
| POST | `/api/auth/token` | None | OAuth2 password flow (Swagger UI) |
| GET | `/api/users/me` | Bearer | Current user profile |

**Login request:**
```json
{ "email": "clinician@metnav.dev", "password": "metnav-demo" }
```

**Login response:**
```json
{ "access_token": "<jwt>", "token_type": "bearer", "role": "clinician", "patient_id": null }
```

### Patients

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/patients` | Bearer | List patients (clinician: own panel; patient: self only) |
| POST | `/api/patients` | Clinician | Create patient record |
| GET | `/api/patients/{id}` | Bearer | Retrieve patient |
| PATCH | `/api/patients/{id}` | Clinician | Update patient |
| DELETE | `/api/patients/{id}` | Clinician | Delete patient |

### Observations

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/patients/{id}/observations` | Bearer | List; query params: `category`, `since`, `until`, `limit` |
| POST | `/api/patients/{id}/observations` | Bearer | Create observation |
| DELETE | `/api/patients/{id}/observations/{obs_id}` | Clinician | Delete |

**Create observation body:**
```json
{
  "category": "glycemic",
  "observed_on": "2025-11-15",
  "source": "lab",
  "confidence": 1.0,
  "metrics": {
    "hba1c_pct": 7.4,
    "fasting_glucose_mgdl": 138
  }
}
```

### Documents

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/patients/{id}/documents` | Bearer | List uploads |
| POST | `/api/patients/{id}/documents` | Bearer | Upload file (multipart/form-data); triggers async extraction |

**Accepted MIME types:** `application/pdf`, `image/png`, `image/jpeg`, `image/webp`

**Upload response includes `status`:** `uploaded → processing → extracted | failed`

### Module 1 Predictions

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/patients/{id}/profile` | Bearer | Feature coverage report + last values per feature |
| GET | `/api/patients/{id}/predict` | Bearer | Module 1: archetype + ranked interventions + SHAP |

**Predict response (abbreviated):**
```json
{
  "archetype_id": 1,
  "archetype_name": "GLP-1 Candidate",
  "interventions": [
    { "name": "pharmacotherapy_glp1", "probability": 0.71, "label": "GLP-1 Agonist" },
    { "name": "combination", "probability": 0.18, "label": "Combination" }
  ],
  "shap_contributions": [
    { "feature": "bmi", "value": 34.2, "contribution": 0.23 },
    { "feature": "hba1c_pct", "value": 7.4, "contribution": 0.18 }
  ],
  "feature_coverage_pct": 72.0,
  "present_mask": { "hba1c_pct": true, "steps_per_day": false, ... }
}
```

### Module 2 Extended ML

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/patients/{id}/stratification` | Bearer | A-E archetype + subtype rules |
| GET | `/api/patients/{id}/risk` | Bearer | Baseline risk (4 tasks) + trajectories (4 × 3) |
| POST | `/api/patients/{id}/intervention-response` | Bearer | Δ biomarkers for given plan |
| POST | `/api/patients/{id}/adherence` | Bearer | Dropout risk + 80%-adherence predictor |
| GET | `/api/patients/{id}/module2` | Bearer | Full bundle: all four above |

**Intervention-response request:**
```json
{
  "intervention": "pharmacotherapy_glp1",
  "duration_months": 12,
  "intensity": "moderate"
}
```

**Risk response (abbreviated):**
```json
{
  "risks": {
    "t2d_5yr": { "probability": 0.68, "drivers": ["hba1c_pct", "bmi"] },
    "cv_10yr": { "probability": 0.23, "drivers": ["ldl", "systolic_mmhg"] }
  },
  "trajectories": {
    "hba1c_pct": {
      "6m": { "mean": 7.1, "ci_low": 6.8, "ci_high": 7.4 },
      "12m": { "mean": 6.9, "ci_low": 6.5, "ci_high": 7.3 },
      "24m": { "mean": 6.7, "ci_low": 6.2, "ci_high": 7.2 }
    }
  }
}
```

### Genomics

| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/api/patients/{id}/genomics/upload-vcf` | Bearer | Upload VCF; triggers PharmCAT + SNP lookup |
| GET | `/api/patients/{id}/pharmacogenomics` | Bearer | Retrieve latest PGx findings |

### Studies

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/studies` | Bearer | List all ingested studies |
| POST | `/api/studies/upload` | Clinician | Upload PDF (async Marker + embedding pipeline) |
| POST | `/api/patients/{id}/studies/match` | Bearer | Find studies matching this patient's profile |
| GET | `/api/studies/{id}` | Bearer | Study metadata + chunk count |

### Agent

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/patients/{id}/agent/recommendation` | Bearer | Full 10-node LangGraph run |

**Query params:** `?force=true` — bypass recommendation cache

**Agent response (abbreviated):**
```json
{
  "archetype": "GLP-1 Candidate",
  "top_recommendation": {
    "intervention": "pharmacotherapy_glp1",
    "rationale": "Patient's BMI 34.2 and HbA1c 7.4% with poor TIR...",
    "expected_hba1c_reduction": "0.9–1.4%",
    "expected_weight_reduction": "8–12 kg over 12 months"
  },
  "all_interventions": [ ... ],
  "safety": {
    "ddis": [],
    "contraindications": [],
    "monitoring": ["eGFR at 3 months", "pancreatitis symptoms"],
    "severity": "low"
  },
  "guideline_citations": [ "ADA 2024 §9.3.1", "EASD 2023 consensus" ],
  "matched_studies": [ ... ],
  "patient_explanation": "Your blood sugar has been a bit high...",
  "generation_seconds": 14.2,
  "from_cache": false
}
```

### Health

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/health` | None | Backend status + LLM provider + version |

---

## 8. ML Models & Prediction Pipeline

All models are trained on synthetic data by `backend/app/ml/train.py` and serialized to `backend/data/models/`.

### 8.1 Module 1 — Archetype & First-Pass Ranking

**Files:** `backend/app/ml/model.py`, `ml/features.py`  
**Artifact:** `data/models/metnav_model.joblib`

#### Feature Vector (20 features)

```python
FEATURE_NAMES = [
    "hba1c_pct",          # glycemic
    "fasting_glucose_mgdl",
    "time_in_range_pct",
    "bmi",                # body_composition
    "waist_cm",
    "weight_kg",
    "steps_per_day",      # activity
    "exercise_minutes",
    "sedentary_minutes",
    "total_sleep_hours",  # sleep
    "sleep_efficiency_pct",
    "perceived_stress",   # stress_mh
    "fiber_g",            # nutrition
    "calories_kcal",
    "systolic_mmhg",      # vitals
    "ldl",                # lipids
    "egfr",               # renal
    "alt",                # liver
    "t2d_prs_z",          # genomic
    "shannon_alpha",      # microbiome
]
```

Missing features are filled from `DEFAULTS` (population means). The `present_mask` dict tracks which features came from real observations vs defaults.

#### Pipeline

1. **KMeans (k=4):** Cluster the 20-feature vector → archetype ID
2. **LogReg (4 classifiers):** One per intervention class, fit on archetype × feature space
3. **SHAP:** `shap.LinearExplainer` on the winning LogReg → signed per-feature contributions
4. **Output:** archetype ID + name, ranked interventions with probabilities, SHAP contributions

#### Archetypes

| ID | Name | Dominant Drivers |
|---|---|---|
| 0 | Lifestyle-Responsive | Modifiable lifestyle; glycemia not yet critical |
| 1 | GLP-1 Candidate | High BMI, insulin resistance, elevated HbA1c |
| 2 | Metformin Baseline | Glycemic-dominant, modest adiposity |
| 3 | Combination Therapy | Multi-system risk, complex presentation |

#### Interventions

| Key | Display |
|---|---|
| `lifestyle` | Lifestyle Modification |
| `pharmacotherapy_glp1` | GLP-1 Receptor Agonist |
| `pharmacotherapy_metformin` | Metformin |
| `pharmacotherapy_sglt2` | SGLT-2 Inhibitor |
| `combination` | Combination Therapy |

---

### 8.2 Module 2 — Extended ML Engine

**Files:** `ml/profile.py`, `ml/baseline_risk.py`, `ml/intervention_response.py`, `ml/adherence.py`, `ml/stratifier.py`

#### Extended Patient Profile (~60 features)

Built by `ml/profile.py`. Extends Module 1's 20 features with:

```
Demographics:   age, sex_male, sex_female, height_cm, smoking_current, smoking_former
Clinical:       all Module 1 features + diastolic, hdl, triglycerides, apob,
                ggt, alp, albumin, fib4_index, creatinine, urine_acr, potassium
Lifestyle:      vigorous_minutes, moderate_minutes, deep_sleep_hours, rem_sleep_hours,
                hrv_ms, phq9, gad7, protein_g, fat_g, alcohol_units
Genomic (9 PRS): t2d_prs_z, obesity_prs_z, cv_prs_z, nafld_prs_z, ckd_prs_z,
                hba1c_prs_z, insulin_resistance_prs_z, triglycerides_prs_z, ldl_prs_z
PGx flags:      glp1_pgx_poor (0|1), metformin_pgx_poor (0|1)
Microbiome:     shannon_alpha, fb_ratio, dysbiosis_score, scfa_score, ba_score
```

---

#### Module 2a — Baseline Metabolic Risk

**File:** `ml/baseline_risk.py`  
**Artifact:** `data/models/baseline_risk.joblib`

**Model:** XGBoost ensemble

| Sub-model | Task | Output |
|---|---|---|
| `t2d_5yr_clf` | 5-year T2D onset probability | 0–1 |
| `cv_10yr_clf` | 10-year MACE probability | 0–1 |
| `nafld_clf` | NAFLD progression probability | 0–1 |
| `ckd_clf` | CKD progression probability | 0–1 |
| `hba1c_6m_reg` | HbA1c at 6 months | mmol/mol-equivalent |
| `weight_6m_reg` | Weight trajectory at 6 months | kg |
| `cv_6m_reg` | CV risk trajectory 6 months | score |
| `fib4_6m_reg` | FIB-4 trajectory 6 months | index |
| *(same × 12m, 24m)* | | |

**Explainability:** SHAP TreeExplainer → signed feature attributions. Falls back to XGBoost `gain`-weighted feature importance if SHAP fails.

**Output per risk task:**
```json
{ "probability": 0.68, "ci_low": 0.61, "ci_high": 0.75, "drivers": ["hba1c_pct", "t2d_prs_z"] }
```

---

#### Module 2b — Intervention Response

**File:** `ml/intervention_response.py`  
**Artifact:** `data/models/intervention_response.joblib` (contains PyTorch state dict + scaler)

**Model:** Multi-task PyTorch neural network

```
Input:  PatientProfile (~60 features)
        + intervention one-hot (7 classes)
        + duration_months (normalized)
        + intensity one-hot (low/moderate/high)

Architecture:
  FC(n_input → 256) → LayerNorm → ReLU → Dropout(0.3)
  FC(256 → 128) → LayerNorm → ReLU → Dropout(0.3)
  FC(128 → 64)  → LayerNorm → ReLU → Dropout(0.2)
  FC(64 → 5×3)  → reshape to (5 biomarkers × 3 horizons)

Outputs (Δ from baseline):
  Biomarkers: hba1c_pct, weight_kg, ldl, systolic_mmhg, alt
  Horizons:   6 months, 12 months, 24 months
```

**Uncertainty:** MC-dropout (10 forward passes with dropout active) → mean ± 1.28 × std → 80% CI

**Causal helpers:**
- **Propensity model:** XGBoost P(intervention | profile) → flags low-support recommendations
- **CATE uplift:** Run with intervention X minus run with lifestyle → treatment effect estimate

---

#### Module 2c — Adherence & Dropout

**File:** `ml/adherence.py`  
**Artifact:** `data/models/adherence.joblib`

**Two coupled models:**

| Model | Framework | Output |
|---|---|---|
| Cox PH | lifelines CoxPHFitter | Hazard ratio, median persistence (days), 180-day dropout probability |
| 80%-adherence classifier | XGBoost | P(patient achieves ≥80% adherence at 90 days) |

**Cox PH features:** Age, BMI, HbA1c, depression (PHQ-9), prior adherence history, intervention class

**Per-intervention stratified baseline hazards:** lifestyle / metformin / GLP-1 / SGLT-2 / combination each have separate baseline hazard calibrated on synthetic cohort.

---

#### Module 2 Stratifier — A-E Archetypes

**File:** `ml/stratifier.py`

Rule-based engine operating on the extended profile. No model file — pure Python logic.

| Archetype | Primary Driver | Key Rule |
|---|---|---|
| A | Glycemic-Dominant | HbA1c > 7.5% or TIR < 60% as leading abnormality |
| B | Adiposity-Dominant | BMI > 30 or waist > 102/88 cm as leading driver |
| C | Lipid/CVD-Risk Dominant | LDL > 3.4 or TG > 5.6 or 10yr CV risk > 15% |
| D | Lifestyle-Sensitive | Steps < 5000/day and poor sleep and stress PHQ-9 ≥ 10 |
| E | Complex High-Risk | eGFR < 45 or FIB-4 > 2.67 or multi-organ involvement |

---

## 9. LangGraph Recommendation Agent

**File:** `backend/app/services/agent_graph.py`

The agent is a compiled LangGraph `StateGraph` with 10 nodes executed in a deterministic sequence. Each node receives the accumulated state and adds its contribution.

### State Schema

```python
class AgentState(TypedDict):
    patient_id: int
    patient_brief: dict          # real observations only, no synthetic defaults
    feature_vector: list         # 20-feature Module 1 input
    present_mask: dict           # which features are real
    prediction: dict             # Module 1 output
    guideline_hits: list         # RAG snippets
    study_matches: list          # matched clinical studies
    drivers_narrative: str       # 2-3 sentence driver explanation
    analysis: str                # full clinician analysis
    simulations: dict            # 6-month projections per intervention
    safety: dict                 # DDIs, contraindications, monitoring
    patient_explanation: str     # lay-language explanation
    plan: list                   # planning steps
```

### Node Pipeline

```
plan → brief → predict → drivers_narrative → retrieve
     → match_studies → analyze → simulate → safety → explain
```

| Node | LLM Role | Description |
|---|---|---|
| `plan` | `planning` | Emit list of reasoning steps for this patient |
| `brief` | — | Build patient brief from DB; real observations only |
| `predict` | — | Run Module 1; populate prediction + feature_vector |
| `drivers_narrative` | `clinical_reasoning` | 2–3 sentences on top drivers |
| `retrieve` | — | Query guideline RAG; top-5 snippets |
| `match_studies` | — | Query study RAG; filter by patient cohort fit |
| `analyze` | `clinical_reasoning` | Full analysis citing guidelines + studies |
| `simulate` | — | Deterministic 6-month projections per intervention |
| `safety` | `ddi` | DDI check, contraindications, monitoring requirements |
| `explain` | `patient_explanation` | Lay-language version of top recommendation |

### Caching

Cache key computation:
```python
fingerprint = sha256(
    patient.updated_at.isoformat() +
    "|".join(str(o.id) for o in sorted(observations, key=lambda x: x.id)) +
    study_corpus_digest  # hash of all study IDs + chunk counts
).hexdigest()
```

On hit: return cached `response_json` and set `from_cache: true`.  
On miss: run all 10 nodes, store result, return fresh response.

Manual bypass: `GET /api/patients/{id}/agent/recommendation?force=true`

---

## 10. LLM Provider Abstraction

**File:** `backend/app/services/llm_provider.py`

### Task Roles

| Role Key | Default Use | Typical Model |
|---|---|---|
| `clinical_reasoning` | Driver narrative + full analysis | GPT-4.1 / Qwen3-VL-8B |
| `rag_synthesis` | Evidence summarization | Gemma 3 27B |
| `planning` | Agent planning step | GPT-5 / o-series |
| `ddi` | Drug interaction check | Specialized DDI model |
| `patient_explanation` | Lay-language generation | GPT-5 / GPT-4.1 |
| `research` | Deep literature review | med-r1 / deep-research |
| `vision_extraction` | Document image analysis | GPT-5 vision / GPT-4o |

### Backend Providers

| `LLM_PROVIDER` Value | Description |
|---|---|
| `stub` | Deterministic offline responses; no API calls; safe for dev |
| `openai` | OpenAI-compatible REST (`/chat/completions`); works with cloud OpenAI or vLLM |
| `vllm` | vLLM self-hosted; same interface as `openai` but different base URL |
| `azure` | Azure OpenAI with `api-key` auth |
| `azure_responses` | Azure OpenAI using `/responses` endpoint (GPT-5 Pro, o-series reasoning models) |

### Secondary Provider

Some roles can be routed to a second provider (e.g., a slower but deeper reasoning model):

```ini
LLM_PROVIDER_2=azure_responses
OPENAI_API_KEY_2=<key>
MODEL_PATIENT_EXPLANATION_2=gpt-5.4-pro
ROLE_PROVIDER_PATIENT_EXPLANATION=secondary
```

### Adaptive Watchdog

For slow LLM calls (reasoning models), the provider automatically downgrades `reasoning_effort`:  
`xhigh → high → medium → low → minimal`

---

## 11. RAG Pipelines

### 11.1 Guideline RAG

**File:** `backend/app/services/rag.py`  
**Vector store:** Chroma persistent collection `metnav_guidelines`

#### Corpus

Hand-curated snippets from:
- ADA Standards of Medical Care in Diabetes (2024)
- EASD/ADA consensus on pharmacotherapy
- NICE guidelines NG28 (T2D management)
- Prescribing information excerpts (GLP-1 agonists, metformin, SGLT-2 inhibitors)
- PubMed abstract excerpts on metabolic intervention

Defined in `backend/app/knowledge_base/guidelines.py`. Loaded on first run by `seed.py`.

#### Embedding Providers

| `EMBEDDING_PROVIDER` | Description |
|---|---|
| `stub` | Deterministic hash embedding; no downloads needed |
| `openai` | OpenAI `/embeddings` API |
| `azure` | Azure OpenAI embeddings |
| `biobert` | Local `dmis-lab/biobert-v1.1` (~400 MB); CPU-OK |

#### Retrieval

- Top-5 cosine similarity hits
- Metadata filter by intervention category when available
- Returns: chunk text + source citation string

---

### 11.2 Study RAG

**File:** `backend/app/services/study_rag.py`  
**Vector store:** Chroma persistent collection `metnav_studies`

#### Ingestion Pipeline (per uploaded PDF)

```
PDF file (upload)
    │
    ▼
1. Marker PDF parsing
   └─ GPU-accelerated layout + text + table detection
   └─ Google Gemini 5th-stage table correction (if MARKER_USE_LLM=true)
    │
    ▼
2. Metadata extraction
   └─ Title, authors, journal, year, intervention class
   └─ Cohort: size, age range, BMI range, HbA1c range, sex
    │
    ▼
3. Chunking
   └─ Text chunks: sentence-level (type='text')
   └─ Table chunks: LLM-generated plain-language summary (type='table_summary')
   └─ Special: title chunk + abstract chunk
    │
    ▼
4. Embedding + indexing
   └─ Each chunk → embedding → stored in Chroma
   └─ Chunk metadata stored in study_chunks table
    │
    ▼
5. Status: 'ready'
```

**Two-representation design:** Text passages are embedded as-is. Tables are embedded via a concise LLM-generated summary (e.g., "This table shows HbA1c reduction of 1.2% vs 0.4% placebo at 26 weeks, n=234"). This preserves structured information in embedding space.

#### Patient Matching

Given a patient, the study matcher:

1. Builds a query from patient demographics and clinical values
2. Semantic search over all `metnav_studies` chunks
3. **Cohort eligibility filter:** overlaps patient's age/BMI/HbA1c with study cohort range
4. **Intervention filter:** matches patient's top-1 intervention class
5. Returns ranked list with match score and relevant excerpt

---

## 12. Document Extraction Pipeline

**File:** `backend/app/services/document_extraction.py`

### Input Formats

- PDF: text extracted page-by-page with `pypdf`
- Images (PNG, JPEG, WebP): passed directly as vision content

### LLM Contract

The LLM receives a system prompt instructing it to extract observations from the document and return:

```json
{
  "summary": "One-paragraph description of what was extracted",
  "observations": [
    {
      "category": "glycemic",
      "observed_on": "2025-11-15",
      "source": "lab",
      "confidence": 0.9,
      "metrics": {
        "hba1c_pct": 7.4,
        "fasting_glucose_mgdl": 138
      }
    }
  ]
}
```

### Validation

Each extracted observation is validated against its per-category Pydantic schema. **Malformed entries are dropped silently** — extraction continues with valid entries. This prevents one bad field from failing the entire upload.

### Status Transitions

```
uploaded → processing → extracted  (on success)
                      → failed     (on unrecoverable error)
```

Status is readable via `GET /api/patients/{id}/documents`.

---

## 13. Pharmacogenomics Pipeline

**File:** `backend/app/services/genomics.py`

VCF upload triggers a two-track pipeline. Both tracks contribute observations to the `pharmacogenomics` category.

### Track 1 — PharmCAT (Official CPIC Star-Alleles)

**Genes covered:** CYP2C9, CYP2C19, CYP2D6, CYP3A4, CYP3A5, SLCO1B1, UGT1A1, and ~20 others (full PharmCAT scope per version 3.2.0)

**Modes:**

| `PHARMCAT_MODE` | Description |
|---|---|
| `jar` | Calls PharmCAT via `java -jar pharmcat-3.2.0-all.jar`; JDK bundled in `tools/` |
| `docker` | Runs PharmCAT container via Docker; no Java install needed |
| `disabled` | Skip PharmCAT; only SNP-lookup runs |

**VCF preprocessing:** Fills missing positions to reference-homozygous so variant-sites-only VCFs satisfy PharmCAT's completeness requirement.

**Output per gene:** diplotype (e.g., `*1/*2`), phenotype (e.g., `Intermediate Metabolizer`), activity score, list of affected drugs.

### Track 2 — Direct SNP Lookup

**Genes (metabolic syndrome focus):**

| Gene | Trait | Key SNP |
|---|---|---|
| TCF7L2 | T2D risk | rs7903146 |
| KCNJ11 | T2D risk | rs5219 |
| PPARG | Insulin sensitivity | rs1801282 |
| GLP1R | GLP-1 agonist response | rs6923761 |
| SLC22A1 (OCT1) | Metformin transport | rs1867351 |
| SLC47A1 (MATE1) | Metformin elimination | rs2289669 |
| ABCC8 | Sulfonylurea response | rs757110 |

**CPIC fallback:** Simplified star-allele caller for CYP2C9/CYP2C19/SLCO1B1 when PharmCAT is disabled.

### Bridge to Module 2

After PGx processing, the pipeline derives:

```python
glp1_response_class     = 'poor_responder' if glp1r_risk_alleles >= 2 else 'average'
metformin_response_class = 'poor_responder' if oct1_loss_of_function else 'average'
```

These are written as a `genomic` observation. Module 2b's NN applies modifiers:

```python
# Inside intervention_response.py forward pass:
if glp1_pgx_poor:  delta_hba1c[glp1_intervention] *= 0.70   # 30% attenuated response
if metformin_pgx_poor: delta_hba1c[metformin_intervention] *= 0.60
```

---

## 14. Frontend Architecture

### Route Tree

```
/ (App.tsx)
├── /login                         Login.tsx (public)
│
├── (ProtectedRoute — JWT required)
│   ├── /                          PatientsList.tsx (clinician) | PatientShell.tsx (patient)
│   ├── /patients/:id              PatientDetail.tsx
│   ├── /patients/:id/module2      Module2.tsx
│   ├── /patients/:id/recommendation  Recommendation.tsx
│   ├── /studies                   Studies.tsx
│   │
│   └── (PatientShell — role === 'patient')
│       ├── /my                    Home.tsx
│       ├── /my/data               MyData.tsx
│       ├── /my/plan               MyPlan.tsx
│       └── /my/upload             MyUpload.tsx
```

### State Management

| Concern | Tool |
|---|---|
| Auth (JWT, user role) | Zustand store + localStorage |
| Patient list | React Query `useQuery(['patients'])` |
| Observations | React Query `useQuery(['observations', patientId])` |
| Predictions | React Query `useQuery(['predict', patientId])` |
| Recommendation | React Query `useQuery(['recommendation', patientId])` |
| UI state (collapsed panels, etc.) | Local `useState` |

### Role Branching

`AuthProvider.tsx` stores `{ token, role, patient_id }`. `App.tsx` renders `PatientShell` when `role === 'patient'`. There is no shared layout between HCP and patient views.

### Lay-Language Labels

`frontend/src/patient/lib/labels.ts` maps clinical field names to patient-friendly descriptions:

```typescript
export const METRIC_LABELS: Record<string, string> = {
  hba1c_pct:           "Blood sugar control (HbA1c)",
  fasting_glucose_mgdl:"Fasting blood sugar",
  bmi:                 "Body mass index (BMI)",
  egfr:                "Kidney function",
  // ...
};
```

In `MyPlan.tsx`, intervention probabilities are converted to lay-language likelihood bands:
- ≥ 0.65 → "Most likely to help"
- 0.35–0.65 → "Possibly helpful"
- < 0.35 → "Less likely to be the first choice"

---

## 15. Configuration & Environment Variables

Copy `backend/.env.example` to `backend/.env` before running.

### Core

```ini
DATABASE_URL=sqlite:///./data/metnav.db
JWT_SECRET=<generate with: python -c "import secrets; print(secrets.token_hex(32))">
JWT_EXPIRE_MINUTES=480
UPLOAD_DIR=./data/uploads
```

### LLM Provider

```ini
LLM_PROVIDER=stub                    # stub | openai | vllm | azure | azure_responses

# OpenAI / vLLM:
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1

# Azure:
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
AZURE_API_VERSION=2025-01-01-preview

# Per-role model selection (all optional; fall back to a sensible default):
MODEL_CLINICAL_REASONING=gpt-4.1
MODEL_RAG_SYNTHESIS=gpt-4.1
MODEL_PLANNING=gpt-4.1
MODEL_DDI=gpt-4.1
MODEL_PATIENT_EXPLANATION=gpt-4.1
MODEL_RESEARCH=gpt-4.1
MODEL_VISION_EXTRACTION=gpt-4.1
```

### Secondary LLM Provider (optional)

```ini
LLM_PROVIDER_2=azure_responses
OPENAI_API_KEY_2=<key>
OPENAI_BASE_URL_2=https://your-resource.openai.azure.com
AZURE_API_VERSION_2=2025-01-01-preview
MODEL_PATIENT_EXPLANATION_2=gpt-5.4-pro
ROLE_PROVIDER_PATIENT_EXPLANATION=secondary
```

### Embeddings

```ini
EMBEDDING_PROVIDER=stub              # stub | openai | azure | biobert
EMBEDDING_MODEL=text-embedding-3-small
VECTOR_STORE_DIR=./data/vector_store
```

### Marker (Study PDF Parsing)

```ini
MARKER_ENABLED=true
MARKER_USE_LLM=true                  # false = layout only, no Gemini table correction
GEMINI_API_KEY=<key>
GEMINI_MODEL_NAME=gemini-2.5-flash
GEMINI_MAX_RETRIES=4
GEMINI_TIMEOUT=120
GEMINI_RETRY_WAIT_TIME=5
```

### PharmCAT

```ini
PHARMCAT_MODE=disabled               # jar | docker | disabled
PHARMCAT_JAR=./tools/pharmcat-3.2.0-all.jar
PHARMCAT_JAVA=./tools/jdk-21.0.11+10/bin/java
PHARMCAT_POSITIONS=./tools/pharmcat_positions_3.2.0.vcf
PHARMCAT_PREPROCESS=true             # fill missing positions to ref-hom
```

### CORS

```ini
FRONTEND_ORIGIN=http://localhost:5173
EXTRA_CORS_ORIGINS=http://192.168.1.100:17326
```

---

## 16. Setup & Quick Start

### Prerequisites

- Python 3.11+
- Node.js 20+
- Java 17+ (only if `PHARMCAT_MODE=jar`; JDK bundled in `tools/`)
- Docker (optional; for containerized run or `PHARMCAT_MODE=docker`)

### First Run (Development)

#### 1. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Configure environment
Copy-Item .env.example .env
# Edit .env — at minimum set JWT_SECRET

# Seed: creates tables, loads guideline corpus, creates 4 demo users
python -m app.knowledge_base.seed

# Start API server
uvicorn app.main:app --reload --port 8000
```

#### 2. Frontend

```powershell
# In a separate terminal:
cd frontend
npm install
npm run dev      # Vite dev server on http://localhost:5173
```

#### 3. Open in Browser

Navigate to `http://localhost:5173`

**Demo Accounts:**

| Email | Password | Role |
|---|---|---|
| `clinician@metnav.dev` | `metnav-demo` | Clinician — full access |
| `patient@metnav.dev` | `metnav-demo` | Patient — own record only |

#### 4. (Optional) Add Demo Patient with PGx

```powershell
cd backend
python -m _smoke.seed_patient5
```

This adds a 5th patient with homozygous GLP1R Ser/Ser variant, pre-seeded observations, and a processed VCF, demonstrating the full PGx bridge to Module 2.

#### 5. Train Models

The seed script auto-trains models if they don't exist. To explicitly retrain:

```powershell
cd backend
python -m app.ml.train
```

This generates ~10,000 synthetic patients and fits all four model artifacts.

---

### Docker (All-in-One)

```bash
# Copy and edit .env first
cp backend/.env.example backend/.env

docker-compose up
# Backend: http://localhost:8000
# Frontend: http://localhost:5173
```

---

## 17. Testing & Demo Data

### Automated Tests

```powershell
cd backend
pytest tests/
```

`tests/test_smoke.py` covers:
- API health check
- Auth flow (login → JWT → /me)
- Patient CRUD
- Observation create + retrieve
- Prediction endpoint (Module 1)
- Agent recommendation (stub LLM)

### Hallucination Audit

Verifies the agent never inserts synthetic/default data into the patient brief:

```powershell
python -m _smoke.audit
```

### Test Data Generators

```powershell
# Generate a synthetic VCF for testing
python -m _smoke.make_vcf

# Generate a synthetic study PDF for testing
python -m _smoke.make_study_pdf
```

### PharmCAT Validation Fixtures

`backend/_smoke/pharmcat_check/`, `baseline_check/`, `iso_check/` contain reference VCFs and expected PharmCAT output for regression testing the PGx pipeline.

---

## 18. Deployment

### Production Checklist

1. **Database:** Replace SQLite with PostgreSQL. Change `DATABASE_URL` in `.env`.
2. **LLM Provider:** Set `LLM_PROVIDER=azure` or `openai` with real API keys.
3. **Embeddings:** Set `EMBEDDING_PROVIDER=openai` or `biobert` (stub not suitable for production).
4. **JWT Secret:** Generate a strong random secret.
5. **CORS:** Set `FRONTEND_ORIGIN` to production domain.
6. **Gunicorn:** Replace `uvicorn --reload` with `gunicorn -w 4 -k uvicorn.workers.UvicornWorker app.main:app`.
7. **Document storage:** Replace local `UPLOAD_DIR` with S3 or equivalent.
8. **Async extraction:** Move document extraction to a task queue (Celery + Redis recommended).

### Environment-Specific Notes

See `docs/deploying.md` for:
- Nginx reverse proxy configuration
- SSL/TLS setup
- PostgreSQL migration from SQLite
- Gunicorn worker configuration
- Systemd service files

---

## 19. Design Patterns & Conventions

### Authorization Model

Three roles: `clinician`, `patient`, `admin`. Enforced at router level via dependency injection (`deps.py`):

```python
# Clinician-only endpoint:
@router.post("/patients")
async def create_patient(
    data: PatientCreate,
    current_user: User = Depends(require_clinician),
    db: Session = Depends(get_db)
): ...

# Patient can see their own record; clinician can see their panel:
@router.get("/patients/{patient_id}")
async def get_patient(
    patient: Patient = Depends(get_patient_or_403),
    ...
): ...
```

### No Hallucination in Patient Brief

The agent's `brief` node builds the patient summary from **real DB observations only**. It does not use `DEFAULTS` from `features.py`. Missing categories are explicitly listed as "not recorded." This ensures the agent never invents clinical data.

### Validation-First Extraction

LLM extractions are not trusted blindly. Each extracted observation goes through full Pydantic validation. Invalid entries are discarded; a warning is logged. Extraction never fails entirely on a bad field.

### Feature Imputation Transparency

Module 1 imputes missing features with population means (`DEFAULTS`). The `present_mask` dict is always returned alongside predictions, letting the UI surface a data-completeness indicator and warn when recommendations rest heavily on defaults.

### Per-Feature Explainability

Every Module 1 prediction includes SHAP contributions — signed, per-feature values. These are displayed in `ExplainabilityPanel.tsx` as a waterfall chart. Clinicians can see exactly which features drove the recommendation.

### Thin Routers, Fat Services

Routers do only: parse request, call service, return response. All business logic lives in `services/`. ML logic lives in `ml/`. This makes components independently testable.

### Pluggable LLM + Embeddings

The `LLM_PROVIDER=stub` setting enables a fully offline development experience — no API keys, no downloads. The stub returns deterministic fixed-length responses and passes through to all 10 agent nodes. The system can be demonstrated, extended, and tested without any cloud dependency.

---

## 20. Limitations & Roadmap

### Current Limitations

| Area | Limitation |
|---|---|
| Training data | All ML models trained on **synthetic data** only; no clinical validation |
| Guideline corpus | Hand-curated ~50 snippets; not comprehensive; needs licensed full-text pipeline |
| Document extraction | Synchronous; will block under load; needs async worker queue |
| Privacy / compliance | No HIPAA/GDPR controls: no encryption at rest, no audit log, no consent flow |
| PharmCAT | Optional; requires Java or Docker; not available in minimal dev setup |
| Scalability | SQLite; single-process; suitable for single-user demo only |
| LLM quality | Stub responses for dev; real LLM quality depends on provider + model selection |
| Study corpus | Empty until PDFs are manually uploaded; no automated PubMed ingest |

### Production Roadmap

1. **Clinical validation:** Collect real de-identified data; retrain and validate Module 1 + 2 on NHANES/MIMIC/UCI-130
2. **Guideline corpus:** Automate PubMed API + full-text PDF ingest with Marker; license ADA/EASD/NICE PDFs
3. **Async pipeline:** Celery + Redis for document extraction and study ingestion
4. **Compliance:** AES-256 at rest, TLS in transit, RBAC scoping, audit log, patient consent workflow
5. **EHR integration:** FHIR R4 export; HL7 SMART on FHIR app authorization
6. **Multi-tenancy:** Per-organization data isolation; admin console
7. **Real data loaders:** NHANES, UCI-130, MIMIC-III/IV loaders replacing synthetic `train.py`
8. **PharmCAT automation:** Auto-trigger on VCF upload without manual mode config

---

*End of specification. For questions, see `docs/` or open an issue on the repository.*
