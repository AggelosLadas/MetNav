# Clinical study RAG + patient-aware matching

A second RAG pipeline, alongside the existing guideline corpus, that
ingests clinical studies and matches them to each patient's profile.
Architecture follows the report at
`backend/_smoke/rag_spec.txt` (the original Clinical RAG Architecture).

## What it does

**Ingestion** (per study upload):
1. PDF → text + (optional) table blocks. Pure `pypdf` by default; flip
   `MARKER_ENABLED=true` to use Marker with `use_llm=True` for clinical
   tables.
2. Text is chunked at 512 tokens with 64-token overlap. Tables stay
   atomic — their HTML is preserved as `full_content`, but their
   *embedding text* is a 2-3 sentence natural-language summary generated
   by the LLM (the two-representation design from the spec).
3. The LLM also extracts a **structured cohort profile** per study:
   `intervention_class`, BMI range, HbA1c range, age range, sex, cohort
   size, primary outcome, duration. This is what powers patient
   matching.
4. Chunks are embedded with the configured provider (BioBERT / OpenAI /
   Azure / stub) and indexed into the Chroma collection
   `metnav_studies` with metadata (`study_id`, `chunk_type`, `page`,
   `section`, `intervention_class`) so retrieval can be filtered.

**Query** (per patient):
1. The patient's profile is rendered into a query string (BMI, HbA1c,
   waist, BP, LDL, eGFR, PRS).
2. BioBERT similarity search retrieves top-k chunks across studies.
3. Each study gets a **hybrid fit score** = 0.6 × cohort fit + 0.4 ×
   retrieval similarity. Cohort fit checks whether the patient's BMI,
   HbA1c, age, and sex lie inside the study's eligibility ranges; falls
   off linearly when outside (over 5 BMI, 1.5 HbA1c, 10 years).
4. The agent automatically picks the top 3 patient-matched studies for
   the recommended intervention class and includes them in the response
   citations + clinician summary + patient explanation.

## Architecture vs the spec

The Clinical RAG report listed:

| Spec component | This implementation | Why |
| --- | --- | --- |
| Marker (`use_llm=True`) | **Default ON** (`MARKER_ENABLED=true`); pypdf fallback only if Marker isn't importable | Verified on RTX 5070 Ti, non-commercial use confirmed. ~10-30 s per study warm; 4-7 s when models are cached. |
| BioBERT (dmis-lab/biobert-v1.1) | Same. Wired as `EMBEDDING_PROVIDER=biobert`. CPU-OK; uses CUDA if available. | Matches the spec. ~400 MB one-time download via HuggingFace. |
| Qdrant | Chroma (existing dep) with metadata filtering | Same retrieval semantics, no Docker requirement. Both libs interchangeable behind `get_studies_collection()`. |
| Qwen3.7-Max (Dashscope) | Existing LLM provider (Azure GPT-4.1) | Dashscope is an OpenAI-compatible endpoint — swap `OPENAI_BASE_URL` / `OPENAI_API_KEY` and set `LLM_PROVIDER=openai` to use it directly. |

## Configuration

```
# Embeddings
EMBEDDING_PROVIDER=biobert      # stub | openai | azure | biobert
# Marker (default ON — clinical-grade table extraction)
MARKER_ENABLED=true
MARKER_USE_LLM=true             # 5th-stage LLM correction on tables
```

### How Marker is wired

* Singleton `PdfConverter` is built once per process via
  `_get_marker_converter()`. Layout/text/OCR/table models load ~1-2 s
  on first call; weights are cached to
  `%LOCALAPPDATA%\datalab\datalab\Cache\models\` on Windows.
* `JSONRenderer` returns a `Document → Pages → blocks` tree with each
  block tagged by `block_type`. Our walker maps:
  * `SectionHeader`/`Heading` → text + becomes the current section
  * `Text`/`ListItem`/`Caption`/`Footnote`/`Code`/`Equation` → text
  * `Table`/`Form`/`TableOfContents` → table (full HTML preserved as
    `full_content`; the embedding text is an LLM-generated NL summary)
  * `Figure`/`Picture`/`PageHeader`/`PageFooter` → skipped
* Consecutive text blocks in the same page+section are merged so the
  512-token splitter sees logical paragraphs, not individual lines.

If `marker-pdf` import fails (e.g. running on a different machine), the
service falls back to pypdf automatically and logs a warning. To
disable Marker explicitly: `MARKER_ENABLED=false`.

### Hardware

Tested on RTX 5070 Ti (16 GB VRAM). 

## API

| Endpoint | Description |
| --- | --- |
| `POST /api/studies/upload` | Multipart `file=<pdf>` — ingests, persists chunks + vectors. Returns study + extracted cohort. |
| `GET  /api/studies` | List the corpus with cohort metadata. |
| `GET  /api/studies/{id}` | Single study + status. |
| `POST /api/studies/{id}/reingest` | Re-run the pipeline (after schema changes). |
| `DELETE /api/studies/{id}` | Removes vectors + chunks + the PDF. |
| `GET  /api/patients/{id}/matched-studies?intervention=<class>&k=5` | Top-k patient-aware matches. |

The agent recommendation (`POST /api/patients/{id}/agent/recommendation`)
now includes a `matched_studies` array.

## Frontend

- Top-nav **Studies** route → upload + corpus view with extracted cohort chips.
- **Patient-matched studies** panel on the recommendation page,
  rendering each match with its fit score and the structured
  explanation (which patient attribute lies inside / outside the cohort
  range).

## Verified live

Three synthetic studies (STEP-1, UKPDS-34, PREDIMED) ingested in
2-3 s each. The Azure GPT-4.1 cohort extractor correctly produced:

| Study | Intervention | BMI range | Age range |
| --- | --- | --- | --- |
| STEP-1 | `pharmacotherapy_glp1` | 27–50 | 18–75 |
| UKPDS-34 | `pharmacotherapy_metformin` | 25–48 | 25–65 |
| PREDIMED | `mediterranean_diet` | 24–40 | 55–80 |

Patient matches for Marcus Bauer (53y, BMI 35.6, GLP-1 candidate) ranked
the GLP-1 study at 57% fit (with the in-range explanation surfaced in
the UI), and the matched study flowed all the way into the agent's
final response citation list.

## Switching to BioBERT

```
EMBEDDING_PROVIDER=biobert
```

Restart the backend. First call loads `dmis-lab/biobert-v1.1` (~400 MB
download) and pins it to CPU (or CUDA if available). Re-ingest studies
to refresh vectors with BioBERT embeddings:

```
POST /api/studies/{id}/reingest
```

## Switching synthesis to Qwen3.7-Max (Dashscope)

```
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
OPENAI_API_KEY=<your-dashscope-key>
MODEL_RAG_SYNTHESIS=qwen-max
MODEL_VISION_EXTRACTION=qwen-max
```

The provider abstraction is unchanged — Dashscope speaks the OpenAI
chat-completions wire format.
