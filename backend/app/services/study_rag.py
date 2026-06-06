"""Clinical study RAG pipeline.

Implements the two-phase architecture from the Clinical RAG report:

* **Ingestion**: PDF → text + table extraction → 512-token chunks
  (table chunks kept atomic, summarized via LLM) → BioBERT embeddings
  → Chroma collection ``metnav_studies`` with rich metadata.
* **Query**: BioBERT-embed the query → top-k retrieval with metadata
  filters → return chunk text (and the *original* HTML for tables) →
  LLM (Azure GPT-4.1 / Qwen3.7-Max) synthesises the answer.

In addition to plain RAG, we extract a structured *cohort profile* per
study (intervention class, BMI range, HbA1c range, age range, primary
outcome, duration). This is what powers patient-to-study matching at
recommendation time.

Notes on substitutions vs the spec (Windows / no-Docker / no GPU):
- Marker → ``pypdf`` for text extraction. The architecture leaves room
  for Marker by exposing ``parse_pdf()`` as a swap point.
- Qdrant → Chroma with metadata filtering. Same retrieval semantics
  (cosine + ``where`` filters); both can be wrapped behind the same
  ``get_studies_collection()`` interface.
- BioBERT runs locally via transformers + torch (CPU-OK).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import date as date_t
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from app.config import get_settings
from app.ml.profile import PatientProfile
from app.models.study import Study, StudyChunk
from app.services import rag as rag_lib
from app.services.llm_provider import ChatMessage, get_provider

logger = logging.getLogger(__name__)


CHUNK_TOKENS = 512   # per spec
CHUNK_OVERLAP = 64   # per spec
APPROX_TOKEN_CHARS = 4  # ~4 chars per English token — adequate for chunking


# ---------------------------------------------------------------------------
# PDF parsing (Marker substitute)
# ---------------------------------------------------------------------------

@dataclass
class ExtractedBlock:
    type: str  # "text" | "table"
    text: str
    full_content: str | None  # for tables: the HTML representation
    page: int | None
    section: str | None = None


def parse_pdf(path: Path) -> list[ExtractedBlock]:
    """Extract content blocks from a PDF.

    Default: pypdf text-only. If ``marker-pdf`` is installed and
    ``MARKER_ENABLED=true``, we use Marker with ``use_llm=True`` per
    the spec.
    """
    settings = get_settings()
    if getattr(settings, "marker_enabled", False):
        try:
            return _parse_with_marker(path)
        except Exception as e:
            logger.warning("Marker parse failed (%s) — falling back to pypdf", e)
    return _parse_with_pypdf(path)


def _parse_with_pypdf(path: Path) -> list[ExtractedBlock]:
    reader = PdfReader(str(path))
    blocks: list[ExtractedBlock] = []
    for i, page in enumerate(reader.pages):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if not text:
            continue
        # Naive section detection: lines that are short, all-caps-ish, no period
        section = None
        for line in text.split("\n")[:5]:
            ln = line.strip()
            if 3 < len(ln) < 80 and ln[:1].isupper() and not ln.endswith("."):
                section = ln
                break
        blocks.append(ExtractedBlock(type="text", text=text, full_content=None, page=i + 1, section=section))
    return blocks


_MARKER_CONVERTER = None  # cached singleton — models load once per process


def _get_marker_converter():
    """Lazily build a Marker PdfConverter using the JSON renderer.

    Models are loaded once and the converter is reused across requests.
    The JSON renderer gives us per-block ``block_type`` (Page,
    SectionHeader, Text, Table, …) so we can cleanly split text from
    tables for the two-representation design.
    """
    global _MARKER_CONVERTER
    if _MARKER_CONVERTER is not None:
        return _MARKER_CONVERTER
    from marker.converters.pdf import PdfConverter  # type: ignore
    from marker.models import create_model_dict  # type: ignore

    s = get_settings()
    use_llm = bool(getattr(s, "marker_use_llm", True))
    gemini_key = getattr(s, "gemini_api_key", "") or ""
    gemini_model = getattr(s, "gemini_model_name", "") or "gemini-2.5-flash"
    max_retries = int(getattr(s, "gemini_max_retries", 4))
    timeout = int(getattr(s, "gemini_timeout", 120))
    retry_wait = int(getattr(s, "gemini_retry_wait_time", 5))
    # Marker's GoogleGeminiService reads gemini_api_key from the config
    # dict; some submodules also peek at the GEMINI_API_KEY env var, so
    # mirror it there too as defense in depth.
    if gemini_key:
        import os
        os.environ.setdefault("GEMINI_API_KEY", gemini_key)
    config: dict = {"use_llm": use_llm}
    if gemini_key:
        config["gemini_api_key"] = gemini_key
    # Override Marker's default ("gemini-2.0-flash" — retired for new
    # projects). Safe current pick: "gemini-2.5-flash".
    config["gemini_model_name"] = gemini_model
    # Robustness knobs (BaseService config keys, inherited by GoogleGeminiService).
    config["max_retries"] = max_retries
    config["timeout"] = timeout
    config["retry_wait_time"] = retry_wait
    # Swap in our patched service which retries on 5xx too — see marker_patch.py.
    _MARKER_CONVERTER = PdfConverter(
        artifact_dict=create_model_dict(),
        renderer="marker.renderers.json.JSONRenderer",
        llm_service="app.services.marker_patch.RetryingGoogleGeminiService",
        config=config,
    )
    logger.info(
        "Marker JSONRenderer pipeline ready (use_llm=%s, gemini_key=%s, "
        "gemini_model=%s, max_retries=%d, timeout=%ds, retry_wait=%ds)",
        use_llm,
        "set" if gemini_key else "missing",
        gemini_model,
        max_retries,
        timeout,
        retry_wait,
    )
    return _MARKER_CONVERTER


_TABLE_TYPES = {"Table", "Form", "TableOfContents"}
_FIGURE_TYPES = {"Figure", "Picture", "FigureGroup", "PictureGroup"}
_HEADER_TYPES = {"SectionHeader", "Heading"}
_SKIPPABLE = {"PageHeader", "PageFooter"}


def _strip_html_inline(s: str) -> str:
    return re.sub(r"<[^>]+>", " ", s or "").strip()


def _walk_marker_tree(node, page: int, section: str | None, sink: list[ExtractedBlock]) -> None:
    """Depth-first walk that emits ExtractedBlock items for one Page tree."""
    block_type = (getattr(node, "block_type", None) or "").strip()
    html = getattr(node, "html", None) or ""

    if block_type == "Document":
        for c in (getattr(node, "children", None) or []):
            _walk_marker_tree(c, page, section, sink)
        return

    if block_type == "Page":
        for c in (getattr(node, "children", None) or []):
            _walk_marker_tree(c, page, section, sink)
        return

    if block_type in _SKIPPABLE or block_type in _FIGURE_TYPES:
        return

    if block_type in _HEADER_TYPES:
        sec = _strip_html_inline(html)[:160]
        if sec:
            sink.append(ExtractedBlock(type="text", text=sec, full_content=None, page=page, section=sec))
            section = sec
        for c in (getattr(node, "children", None) or []):
            _walk_marker_tree(c, page, section, sink)
        return

    if block_type in _TABLE_TYPES:
        if html:
            sink.append(ExtractedBlock(type="table", text=html, full_content=html, page=page, section=section))
        return

    # Text-like blocks: Text, TextInlineMath, ListItem, Caption, Footnote,
    # Equation, Code, BlockQuote, ...
    text = _strip_html_inline(html)
    if text:
        sink.append(ExtractedBlock(type="text", text=text, full_content=None, page=page, section=section))
    for c in (getattr(node, "children", None) or []):
        _walk_marker_tree(c, page, section, sink)


def _parse_with_marker(path: Path) -> list[ExtractedBlock]:  # pragma: no cover (heavy dep)
    """Marker pipeline per the Clinical RAG spec.

    Marker's 5-stage pipeline (layout → text → table → post-process →
    LLM correction) emits tagged blocks; we map them to text vs table
    while preserving the original HTML for tables (two-representation
    design). On RTX-class GPUs this typically runs in ~10-30 s per
    document; on CPU it works but is slower.
    """
    converter = _get_marker_converter()
    rendered = converter(str(path))

    blocks: list[ExtractedBlock] = []
    # Document → Pages → blocks. The walker handles the Document wrapper.
    _walk_marker_tree(rendered, page=0, section=None, sink=blocks)

    # Without explicit page numbers (page=0 in the walk), reassign per
    # the order pages appeared in the document.
    page_no = 0
    last_section = None
    for b in blocks:
        if b.page == 0:
            # Heuristic: each new SectionHeader implies we may have crossed a
            # page boundary; use a monotonic counter so chunks have *some*
            # page metadata.
            if b.section != last_section:
                page_no = max(page_no, 1)
                last_section = b.section
            b.page = page_no

    # Merge consecutive text blocks on the same page+section so each
    # logical paragraph isn't fragmented.
    merged: list[ExtractedBlock] = []
    for b in blocks:
        if (
            b.type == "text"
            and merged
            and merged[-1].type == "text"
            and merged[-1].page == b.page
            and merged[-1].section == b.section
        ):
            merged[-1].text = (merged[-1].text + "\n" + b.text).strip()
        else:
            merged.append(b)
    return merged


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _split_to_chunks(text: str, max_tokens: int = CHUNK_TOKENS, overlap_tokens: int = CHUNK_OVERLAP) -> list[str]:
    """Token-approximated chunker (4 chars/token).

    Tables are kept atomic; this only applies to text blocks.
    """
    if not text.strip():
        return []
    max_chars = max_tokens * APPROX_TOKEN_CHARS
    overlap_chars = overlap_tokens * APPROX_TOKEN_CHARS
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        # Try to break on a sentence boundary near the chunk end
        if end < n:
            window = text[max(start, end - 200):end]
            m = list(re.finditer(r"[.!?]\s+", window))
            if m:
                end = max(start, end - 200) + m[-1].end()
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap_chars, end - max_chars + 1)
    return chunks


# ---------------------------------------------------------------------------
# LLM: table summary + cohort extraction
# ---------------------------------------------------------------------------

TABLE_SUMMARY_SYSTEM = (
    "You are a biomedical analyst. Given an HTML table from a clinical "
    "study, write a 2-3 sentence natural-language summary describing "
    "what the table shows. Mention the variables, the comparison groups, "
    "and the key magnitudes. Be concise. Output plain text only."
)


def summarize_table(html: str) -> str:
    """Two-representation step: NL summary for embedding (full HTML kept for synthesis)."""
    provider = get_provider()
    try:
        out = provider.chat(
            "rag_synthesis",
            [
                ChatMessage("system", TABLE_SUMMARY_SYSTEM),
                ChatMessage("user", html[:6000]),
            ],
            temperature=0.1,
        )
        return out.strip()[:1500]
    except Exception as e:
        logger.warning("Table summary failed (%s) — using truncated fallback", e)
        return _html_to_plain(html)[:600]


def _html_to_plain(html: str) -> str:
    return re.sub(r"<[^>]+>", " ", html or "").strip()


COHORT_EXTRACTION_SYSTEM = """You are a biomedical study analyst. Given the
first few pages of a clinical study (abstract + methods + cohort tables),
extract a STRUCTURED JSON describing the study's patient cohort and
intervention. Return ONLY this JSON object:

{
  "title": str,
  "authors": str | null,
  "journal": str | null,
  "year": int | null,
  "doi": str | null,
  "pmid": str | null,
  "intervention_class": one of [lifestyle, pharmacotherapy_glp1, pharmacotherapy_metformin,
                                pharmacotherapy_sglt2, mediterranean_diet,
                                behavioural_coaching, combination, surgery, other] | null,
  "population_summary": str,
  "cohort_size": int | null,
  "cohort_min_age": int | null,
  "cohort_max_age": int | null,
  "cohort_min_bmi": float | null,
  "cohort_max_bmi": float | null,
  "cohort_min_hba1c": float | null,
  "cohort_max_hba1c": float | null,
  "cohort_sex": "M" | "F" | "mixed" | null,
  "primary_outcome": str | null,
  "duration_months": int | null,
  "eligibility_keywords": [str, ...]
}

If a field cannot be determined, set it to null. For ranges, infer from
inclusion criteria or baseline characteristic tables; e.g. "BMI 27-40"
maps to cohort_min_bmi=27, cohort_max_bmi=40.
"""


def extract_cohort_attributes(blocks: list[ExtractedBlock]) -> dict:
    """LLM-extract structured cohort attributes from a study."""
    # Use the first ~12K characters of text content — typically covers
    # abstract + methods + first table.
    head = ""
    for b in blocks:
        head += "\n\n" + (b.text or "")
        if len(head) > 14_000:
            head = head[:14_000]
            break

    provider = get_provider()
    try:
        raw = provider.chat(
            "rag_synthesis",
            [
                ChatMessage("system", COHORT_EXTRACTION_SYSTEM),
                ChatMessage("user", head),
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        m = re.search(r"\{[\s\S]*\}", raw)
        data = json.loads(m.group(0) if m else raw)
        return data
    except Exception as e:
        logger.warning("Cohort extraction failed: %s", e)
        return {}


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

@dataclass
class IngestResult:
    cohort: dict
    chunks_indexed: int


def ingest_study(db, study: Study) -> IngestResult:
    """Run the full ingestion pipeline for one study record."""
    path = Path(study.storage_path)
    if not path.exists():
        raise FileNotFoundError(f"Study file not on disk: {path}")

    study.status = "parsing"
    db.commit()
    blocks = parse_pdf(path)
    logger.info("Parsed %s -> %d blocks", path.name, len(blocks))

    study.status = "chunking"
    db.commit()

    # Cohort extraction (uses the head of the document)
    cohort = extract_cohort_attributes(blocks)

    # Apply cohort attrs to the Study row
    for k in (
        "title", "authors", "journal", "year", "doi", "pmid",
        "intervention_class", "population_summary",
        "cohort_size", "cohort_min_age", "cohort_max_age",
        "cohort_min_bmi", "cohort_max_bmi",
        "cohort_min_hba1c", "cohort_max_hba1c",
        "cohort_sex", "primary_outcome", "duration_months",
    ):
        v = cohort.get(k)
        if v is not None and getattr(study, k) in (None, "", 0):
            setattr(study, k, v)
    if isinstance(cohort.get("eligibility_keywords"), list):
        study.eligibility_keywords = ", ".join(str(x) for x in cohort["eligibility_keywords"])[:2000]
    study.metadata_json = cohort

    # Build chunks
    db_chunks: list[StudyChunk] = []
    chunks_for_index: list[dict] = []
    chunk_idx = 0
    for blk in blocks:
        if blk.type == "table" and blk.full_content:
            summary = summarize_table(blk.full_content)
            emb_id = f"study{study.id}-c{chunk_idx}"
            db_chunks.append(StudyChunk(
                study_id=study.id, chunk_idx=chunk_idx,
                chunk_type="table_summary",
                text=summary,
                full_content=blk.full_content,
                page=blk.page, section=blk.section,
                embedding_id=emb_id,
            ))
            chunks_for_index.append({
                "id": emb_id, "text": summary,
                "metadata": {
                    "study_id": study.id, "study_title": study.title,
                    "chunk_idx": chunk_idx, "chunk_type": "table_summary",
                    "page": blk.page or 0, "section": blk.section or "",
                    "intervention_class": study.intervention_class or "",
                },
            })
            chunk_idx += 1
        else:
            for piece in _split_to_chunks(blk.text or ""):
                emb_id = f"study{study.id}-c{chunk_idx}"
                db_chunks.append(StudyChunk(
                    study_id=study.id, chunk_idx=chunk_idx,
                    chunk_type="text",
                    text=piece,
                    full_content=None,
                    page=blk.page, section=blk.section,
                    embedding_id=emb_id,
                ))
                chunks_for_index.append({
                    "id": emb_id, "text": piece,
                    "metadata": {
                        "study_id": study.id, "study_title": study.title,
                        "chunk_idx": chunk_idx, "chunk_type": "text",
                        "page": blk.page or 0, "section": blk.section or "",
                        "intervention_class": study.intervention_class or "",
                    },
                })
                chunk_idx += 1

    for c in db_chunks:
        db.add(c)
    db.commit()

    # Index into Chroma (studies collection)
    study.status = "embedding"
    db.commit()
    collection = rag_lib.get_studies_collection()
    if chunks_for_index:
        ids = [c["id"] for c in chunks_for_index]
        docs = [c["text"] for c in chunks_for_index]
        metas = [c["metadata"] for c in chunks_for_index]
        collection.upsert(ids=ids, documents=docs, metadatas=metas)

    study.chunk_count = len(db_chunks)
    study.status = "ready"
    db.commit()
    return IngestResult(cohort=cohort, chunks_indexed=len(db_chunks))


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

@dataclass
class StudyChunkHit:
    study_id: int
    study_title: str
    chunk_idx: int
    chunk_type: str
    page: int | None
    section: str | None
    text: str
    full_content: str | None
    score: float


def search_studies(
    query: str, k: int = 5, *,
    intervention_class: str | None = None,
    study_id: int | None = None,
    chunk_type: str | None = None,
    db=None,
) -> list[StudyChunkHit]:
    """BioBERT (or fallback) similarity search across the studies corpus."""
    collection = rag_lib.get_studies_collection()
    if collection.count() == 0:
        return []

    where: dict | None = None
    filters: list[dict] = []
    if intervention_class:
        filters.append({"intervention_class": intervention_class})
    if study_id is not None:
        filters.append({"study_id": study_id})
    if chunk_type:
        filters.append({"chunk_type": chunk_type})
    if len(filters) == 1:
        where = filters[0]
    elif len(filters) > 1:
        where = {"$and": filters}

    res = collection.query(query_texts=[query], n_results=k, where=where)
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[None] * len(ids)])[0]

    # For table chunks, swap NL summary for the full HTML at synthesis time
    full_content_by_id: dict[str, str | None] = {}
    if db is not None and ids:
        rows = db.query(StudyChunk).filter(StudyChunk.embedding_id.in_(ids)).all()
        full_content_by_id = {r.embedding_id: r.full_content for r in rows}

    hits: list[StudyChunkHit] = []
    for emb_id, doc, meta, dist in zip(ids, docs, metas, dists):
        full = full_content_by_id.get(emb_id)
        hits.append(StudyChunkHit(
            study_id=int(meta.get("study_id", 0)),
            study_title=str(meta.get("study_title", "")),
            chunk_idx=int(meta.get("chunk_idx", 0)),
            chunk_type=str(meta.get("chunk_type", "text")),
            page=int(meta["page"]) if meta.get("page") else None,
            section=str(meta.get("section") or "") or None,
            text=str(doc or ""),
            full_content=full,
            # Squared-L2 distance → cosine-equivalent relevance in [0, 1].
            # See rag.py:retrieve for the derivation.
            score=(
                max(0.0, min(1.0, 1.0 - float(dist) / 2.0))
                if dist is not None
                else 0.0
            ),
        ))
    return hits


# ---------------------------------------------------------------------------
# Patient → Study matching
# ---------------------------------------------------------------------------

def _age_from_dob(dob: date_t | None) -> int | None:
    if not dob:
        return None
    today = date_t.today()
    return int((today - dob).days / 365.25)


def _cohort_fit(study: Study, profile: PatientProfile, patient_age: int | None) -> tuple[float, dict[str, float], list[str]]:
    """Score how well the patient profile fits the study cohort (0..1).

    Components: BMI, HbA1c, age. Each component is in [0, 1]:
    - 1.0 if patient value is INSIDE the cohort range
    - falls off linearly outside (over 5 BMI / 1.5 HbA1c / 10 years)
    - 0.5 (neutral) when either side is unknown
    """
    explanations: list[str] = []
    components: dict[str, float] = {}
    feature_map = profile.as_dict()

    def fit_range(label: str, value: float | None, lo: float | None, hi: float | None, tol: float) -> float:
        if value is None:
            return 0.5
        if lo is None and hi is None:
            return 0.5
        if lo is not None and value < lo:
            score = max(0.0, 1.0 - (lo - value) / tol)
            explanations.append(f"{label} {value:.1f} below cohort min {lo}")
            return score
        if hi is not None and value > hi:
            score = max(0.0, 1.0 - (value - hi) / tol)
            explanations.append(f"{label} {value:.1f} above cohort max {hi}")
            return score
        if lo is not None and hi is not None:
            explanations.append(f"{label} {value:.1f} in cohort range [{lo},{hi}]")
        return 1.0

    components["bmi"] = fit_range(
        "BMI", feature_map.get("bmi"),
        study.cohort_min_bmi, study.cohort_max_bmi, tol=5.0,
    )
    components["hba1c"] = fit_range(
        "HbA1c", feature_map.get("hba1c_pct"),
        study.cohort_min_hba1c, study.cohort_max_hba1c, tol=1.5,
    )
    components["age"] = fit_range(
        "Age", float(patient_age) if patient_age is not None else None,
        float(study.cohort_min_age) if study.cohort_min_age else None,
        float(study.cohort_max_age) if study.cohort_max_age else None,
        tol=10.0,
    )
    # Sex match (only if cohort is single-sex)
    sex_score = 1.0
    if study.cohort_sex and study.cohort_sex in ("M", "F"):
        sex_feat = "sex_male" if study.cohort_sex == "M" else "sex_female"
        sex_score = 1.0 if feature_map.get(sex_feat, 0) >= 0.5 else 0.2
        explanations.append(f"cohort restricted to {study.cohort_sex}")
    components["sex"] = sex_score

    avg = sum(components.values()) / len(components)
    return avg, components, explanations


def match_studies_for_patient(
    db,
    patient,
    profile: PatientProfile,
    intervention_class: str | None = None,
    k: int = 5,
) -> list[dict]:
    """Hybrid match: BioBERT similarity on a profile prompt + structured fit."""
    # Build a query string that captures the patient's salient phenotype.
    fm = profile.as_dict()
    parts = [
        f"Patient with BMI {fm.get('bmi', 0):.1f}",
        f"HbA1c {fm.get('hba1c_pct', 0):.1f}%",
        f"waist {fm.get('waist_cm', 0):.0f} cm",
        f"systolic {fm.get('systolic_bp', 0):.0f} mmHg",
    ]
    if fm.get("ldl"):
        parts.append(f"LDL {fm.get('ldl'):.0f} mg/dL")
    if fm.get("egfr"):
        parts.append(f"eGFR {fm.get('egfr'):.0f}")
    if fm.get("t2d_prs_z") and abs(fm["t2d_prs_z"]) > 0.5:
        parts.append(f"T2D PRS z={fm['t2d_prs_z']:.1f}")
    query = ". ".join(parts) + "."
    if intervention_class:
        query += f" Considering {intervention_class.replace('_', ' ')}."

    # Retrieve top text/table chunks. Cast a wider net (k*4) and aggregate per study.
    hits = search_studies(
        query, k=max(k * 4, 16),
        intervention_class=intervention_class,
        db=db,
    )
    # Fallback: if the strict filter excluded everything (e.g. recommended
    # "combination" but no studies are tagged that class), retry without
    # the filter so the clinician still sees relevant literature.
    if not hits and intervention_class:
        hits = search_studies(query, k=max(k * 4, 16), db=db)

    by_study: dict[int, list[StudyChunkHit]] = {}
    for h in hits:
        by_study.setdefault(h.study_id, []).append(h)

    studies = db.query(Study).filter(Study.id.in_(list(by_study.keys()))).all()
    studies_by_id = {s.id: s for s in studies}

    patient_age = _age_from_dob(getattr(patient, "date_of_birth", None))

    results: list[dict] = []
    for study_id, study_hits in by_study.items():
        study = studies_by_id.get(study_id)
        if not study:
            continue
        # Aggregate retrieval similarity = mean of top-3 chunks
        top3 = sorted(study_hits, key=lambda h: -h.score)[:3]
        sim = sum(h.score for h in top3) / max(len(top3), 1)
        sim = max(0.0, min(1.0, sim))  # clamp

        cohort_score, components, explanations = _cohort_fit(study, profile, patient_age)
        # Combined: 60% cohort fit, 40% retrieval similarity
        fit_score = 0.6 * cohort_score + 0.4 * sim
        components["retrieval_similarity"] = round(sim, 3)
        components["cohort_fit"] = round(cohort_score, 3)
        if intervention_class and study.intervention_class == intervention_class:
            fit_score = min(1.0, fit_score + 0.05)
            explanations.append("intervention class matches recommended plan")

        results.append({
            "study_id": study.id,
            "title": study.title,
            "authors": study.authors,
            "year": study.year,
            "journal": study.journal,
            "intervention_class": study.intervention_class,
            "population_summary": study.population_summary,
            "primary_outcome": study.primary_outcome,
            "fit_score": round(fit_score, 3),
            "fit_components": {k: round(float(v), 3) for k, v in components.items()},
            "fit_explanation": explanations,
            "top_chunks": [
                {
                    "study_id": h.study_id,
                    "study_title": h.study_title,
                    "chunk_idx": h.chunk_idx,
                    "chunk_type": h.chunk_type,
                    "page": h.page,
                    "section": h.section,
                    "text": h.text[:600],
                    "full_content": h.full_content if h.chunk_type == "table_summary" else None,
                    "score": round(h.score, 3),
                }
                for h in top3
            ],
        })

    results.sort(key=lambda r: -r["fit_score"])
    return results[:k]
