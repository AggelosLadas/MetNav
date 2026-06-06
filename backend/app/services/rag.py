"""Lightweight RAG over a seeded guideline corpus.

We deliberately don't pull live PubMed / WHO content here — the corpus is
seeded from ``app.knowledge_base.seed`` with curated snippets (ADA/EASD,
NICE, drug labels, evidence summaries). Swap the seed for a real ingest
pipeline (PubMed E-utils, guideline PDFs, drug SmPC) in production.

The vector index uses :mod:`chromadb` in persistent mode at
``settings.vector_store_dir``. The embedding function defaults to a
hashing-based stub when ``EMBEDDING_PROVIDER=stub`` so the prototype runs
without network access. Set ``EMBEDDING_PROVIDER=openai`` to use a real
embedding endpoint.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Iterable

import chromadb
from chromadb.api.types import EmbeddingFunction
from chromadb.config import Settings as ChromaSettings

from app.config import get_settings

logger = logging.getLogger(__name__)

# Chroma 0.5.5 + posthog 7.x emit harmless telemetry errors on every call.
# Silence them — telemetry is already opted out by ChromaSettings below.
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

_COLLECTION = "metnav_guidelines"


@dataclass
class GuidelineDoc:
    source: str  # ADA, EASD, NICE, SmPC, PubMed, WHO
    title: str
    text: str
    metadata: dict | None = None


class StubEmbedder(EmbeddingFunction):
    """Deterministic, content-derived embedding for offline demos.

    Hash-based — does not capture semantic meaning, but supports
    exact-match retrieval and is stable across runs. Good enough to wire
    up the pipeline end-to-end without a network dependency.
    """

    DIM = 256

    def __call__(self, input: list[str]) -> list[list[float]]:  # type: ignore[override]
        out = []
        for text in input:
            h = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [0.0] * self.DIM
            for i, b in enumerate(h * (self.DIM // len(h) + 1)):
                if i >= self.DIM:
                    break
                vec[i] = (b - 128) / 128.0
            # Add bag-of-words bumps for stable keyword overlap
            for token in set(text.lower().split()):
                idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.DIM
                vec[idx] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return out


class OpenAIEmbedder(EmbeddingFunction):
    def __init__(self) -> None:
        import httpx

        s = get_settings()
        self.client = httpx.Client(
            base_url=s.openai_base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {s.openai_api_key}"},
            timeout=60.0,
        )
        self.model = s.embedding_model

    def __call__(self, input: list[str]) -> list[list[float]]:  # type: ignore[override]
        r = self.client.post("/embeddings", json={"model": self.model, "input": input})
        r.raise_for_status()
        return [item["embedding"] for item in r.json()["data"]]


class AzureOpenAIEmbedder(EmbeddingFunction):
    """Azure OpenAI embeddings — supports v1 and deployment URL styles."""

    def __init__(self) -> None:
        import httpx

        s = get_settings()
        self.base = s.openai_base_url.rstrip("/")
        self._v1_style = self.base.endswith("/openai/v1")
        self.client = httpx.Client(
            base_url=self.base,
            headers={"api-key": s.openai_api_key},
            params={"api-version": s.azure_api_version},
            timeout=60.0,
        )
        self.model = s.embedding_model

    def _path(self) -> str:
        return "/embeddings" if self._v1_style else f"/openai/deployments/{self.model}/embeddings"

    def __call__(self, input: list[str]) -> list[list[float]]:  # type: ignore[override]
        payload = {"input": input}
        if self._v1_style:
            payload["model"] = self.model
        r = self.client.post(self._path(), json=payload)
        if r.status_code >= 400:
            logger.error("Azure embedding error %s: %s", r.status_code, r.text[:500])
        r.raise_for_status()
        return [item["embedding"] for item in r.json()["data"]]


class BioBertEmbedder(EmbeddingFunction):
    """Medical-domain embeddings (``dmis-lab/biobert-v1.1``).

    Per the Clinical RAG Architecture spec: 110M-parameter encoder-only
    BERT pretrained on PubMed abstracts + PMC full-text. 768-dim output,
    mean-pooled across non-pad tokens. Runs on CPU; uses CUDA when
    available. Tokenizer + model are loaded once and cached as class
    attributes so repeated calls are fast.
    """

    DIM = 768
    _tokenizer = None
    _model = None
    _device = None

    @classmethod
    def _ensure_loaded(cls):
        if cls._model is not None:
            return
        import torch  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore

        logger.info("Loading BioBERT (dmis-lab/biobert-v1.1) — first call may download weights")
        cls._tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-v1.1")
        cls._model = AutoModel.from_pretrained("dmis-lab/biobert-v1.1")
        cls._device = "cuda" if torch.cuda.is_available() else "cpu"
        cls._model.to(cls._device).eval()
        logger.info("BioBERT ready on %s", cls._device)

    def __call__(self, input: list[str]) -> list[list[float]]:  # type: ignore[override]
        import torch  # type: ignore

        self._ensure_loaded()
        out: list[list[float]] = []
        # Encode in batches of 16 to keep memory steady on CPU
        BATCH = 16
        for i in range(0, len(input), BATCH):
            batch = [t if t else " " for t in input[i:i + BATCH]]
            tokens = type(self)._tokenizer(
                batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            tokens = {k: v.to(type(self)._device) for k, v in tokens.items()}
            with torch.no_grad():
                outputs = type(self)._model(**tokens)
            last = outputs.last_hidden_state  # (B, L, 768)
            mask = tokens["attention_mask"].unsqueeze(-1).float()
            summed = (last * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            mean = (summed / counts).cpu().numpy()
            # L2-normalize for cosine
            norms = (mean ** 2).sum(axis=1, keepdims=True) ** 0.5
            norms[norms == 0] = 1.0
            mean = mean / norms
            out.extend(mean.tolist())
        return out


def _embedder() -> EmbeddingFunction:
    s = get_settings()
    if s.embedding_provider == "azure":
        return AzureOpenAIEmbedder()
    if s.embedding_provider == "openai":
        return OpenAIEmbedder()
    if s.embedding_provider == "biobert":
        try:
            return BioBertEmbedder()
        except Exception as e:
            logger.warning("BioBERT init failed (%s) — falling back to stub embedder.", e)
    return StubEmbedder()


# ---------------------------------------------------------------------------
# Studies collection (separate from the guideline RAG store)
# ---------------------------------------------------------------------------

_STUDIES_COLLECTION = "metnav_studies"


def get_studies_collection():
    client = _client()
    return client.get_or_create_collection(
        name=_STUDIES_COLLECTION, embedding_function=_embedder()
    )


def reset_studies() -> None:
    client = _client()
    try:
        client.delete_collection(_STUDIES_COLLECTION)
    except Exception:
        pass


@dataclass
class StudyHit:
    embedding_id: str
    text: str
    score: float
    metadata: dict


def _client() -> chromadb.ClientAPI:
    s = get_settings()
    path = str(s.vector_store_path())
    return chromadb.PersistentClient(
        path=path,
        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
    )


def get_collection():
    client = _client()
    return client.get_or_create_collection(name=_COLLECTION, embedding_function=_embedder())


def ingest(docs: Iterable[GuidelineDoc]) -> int:
    coll = get_collection()
    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict] = []
    for d in docs:
        digest = hashlib.sha1(f"{d.source}|{d.title}|{d.text}".encode("utf-8")).hexdigest()[:16]
        ids.append(digest)
        texts.append(d.text)
        metadatas.append({"source": d.source, "title": d.title, **(d.metadata or {})})
    # Upsert
    coll.upsert(ids=ids, documents=texts, metadatas=metadatas)
    return len(ids)


@dataclass
class RetrievedSnippet:
    source: str
    title: str
    snippet: str
    score: float


def retrieve(query: str, k: int = 4) -> list[RetrievedSnippet]:
    coll = get_collection()
    if coll.count() == 0:
        return []
    res = coll.query(query_texts=[query], n_results=k)
    out: list[RetrievedSnippet] = []
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[None] * len(docs)])[0]
    for doc, meta, dist in zip(docs, metas, dists):
        # Chroma's default "l2" is squared Euclidean distance. For
        # unit-normalized embeddings (our stub, BioBERT, and OpenAI/Azure
        # all normalize), L2² = 2·(1 − cos_sim), so cos_sim = 1 − dist/2.
        # That's the right mapping to a [0, 1] relevance score; using
        # `1 − dist` directly (the old code) produced negatives whenever
        # the embedded query was nearly orthogonal to the doc.
        if dist is None:
            score = 0.0
        else:
            score = max(0.0, min(1.0, 1.0 - float(dist) / 2.0))
        out.append(
            RetrievedSnippet(
                source=str(meta.get("source", "?")),
                title=str(meta.get("title", "?")),
                snippet=doc,
                score=score,
            )
        )
    return out


def reset() -> None:
    client = _client()
    try:
        client.delete_collection(_COLLECTION)
    except Exception:
        pass
