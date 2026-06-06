import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db import init_db
from app.routers import agent, auth, documents, genomics, module2, observations, patients, predictions, studies, users

logging.basicConfig(level=logging.INFO)

settings = get_settings()

app = FastAPI(
    title="MetNav — Metabolic Intervention Navigator",
    version="0.1.0",
    description=(
        "Decision-support API: patient data service, document → observation "
        "extraction, intervention-response prediction, and a LangGraph-orchestrated "
        "agent that grounds recommendations in clinical guidelines."
    ),
)

_origins = [
    settings.frontend_origin,
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
_origins += [o.strip() for o in settings.extra_cors_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys(_origins)),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": app.version, "llm_provider": settings.llm_provider}


app.include_router(auth.router)
app.include_router(users.router)
app.include_router(patients.router)
app.include_router(observations.router)
app.include_router(documents.router)
app.include_router(predictions.router)
app.include_router(module2.router)
app.include_router(genomics.router)
app.include_router(studies.router)
app.include_router(studies.matching_router)
app.include_router(agent.router)
