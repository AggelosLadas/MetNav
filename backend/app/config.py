from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    database_url: str = "sqlite:///./data/metnav.db"
    jwt_secret: str = "replace-me"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 720
    upload_dir: str = "./data/uploads"

    llm_provider: str = "stub"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    # Azure-only knobs (used when llm_provider="azure" or embedding_provider="azure")
    azure_api_version: str = "preview"
    azure_project_url: str = ""  # AI Foundry projects endpoint, optional
    # Used when llm_provider="azure_responses" (GPT-5 Pro / o-series reasoning models)
    azure_responses_max_output_tokens: int = 4000
    azure_responses_reasoning_effort: str = "low"  # minimal|low|medium|high|xhigh

    # --- Secondary provider (optional) ---
    # Two endpoints at once: route reasoning-heavy roles (e.g. patient_explanation)
    # to a slow-but-deep model while keeping the rest on a fast chat model.
    llm_provider_2: str = ""  # blank = secondary disabled
    openai_api_key_2: str = ""
    openai_base_url_2: str = ""
    azure_api_version_2: str = "preview"
    azure_responses_max_output_tokens_2: int = 4000
    azure_responses_reasoning_effort_2: str = "low"
    # Floor for adaptive downgrade. GPT-5.4 Pro only accepts
    # medium / high / xhigh, so on that model the provider will
    # auto-bump "low" up to the first supported level on first use.
    # Set this to a higher value (e.g. "medium") if you want a hard
    # minimum for non-Pro models too.
    azure_responses_min_effort_2: str = "low"

    # Adaptive watchdog: when a secondary-provider call exceeds this many
    # seconds, the routed provider downgrades reasoning_effort one notch
    # along (xhigh → high → medium → low → minimal), stopping at the
    # floor above. Set to 0 to disable.
    azure_responses_slow_threshold_seconds: float = 60.0

    # Per-role provider routing ("primary" | "secondary")
    role_provider_clinical_reasoning: str = "primary"
    role_provider_rag_synthesis: str = "primary"
    role_provider_planning: str = "primary"
    role_provider_ddi: str = "primary"
    role_provider_patient_explanation: str = "primary"
    role_provider_research: str = "primary"
    role_provider_vision_extraction: str = "primary"

    # Per-role model name on the secondary provider. If blank, the
    # primary's MODEL_<ROLE> value is used for the secondary as well.
    model_clinical_reasoning_2: str = ""
    model_rag_synthesis_2: str = ""
    model_planning_2: str = ""
    model_ddi_2: str = ""
    model_patient_explanation_2: str = ""
    model_research_2: str = ""
    model_vision_extraction_2: str = ""

    model_clinical_reasoning: str = "qwen3-vl-8b-instruct"
    model_rag_synthesis: str = "gemma-3-27b"
    model_planning: str = "gpt-5"
    model_ddi: str = "drug-interaction-llm"
    model_patient_explanation: str = "gpt-5"
    model_research: str = "med-r1-deep-research"
    model_vision_extraction: str = "gpt-5"

    embedding_provider: str = "stub"
    embedding_model: str = "text-embedding-3-small"
    vector_store_dir: str = "./data/vector_store"

    frontend_origin: str = "http://localhost:5173"
    extra_cors_origins: str = ""  # comma-separated; e.g. "http://203.0.113.1:17326"

    # PharmCAT (optional)
    pharmcat_mode: str = "disabled"  # disabled | jar | docker
    pharmcat_jar: str = ""
    pharmcat_java: str = "java"
    pharmcat_docker_image: str = "pgkb/pharmcat:latest"
    pharmcat_positions: str = ""  # path to pharmcat_positions_X.Y.Z.vcf
    pharmcat_preprocess: bool = True  # fill missing positions as ref-homozygous before calling

    # Marker (clinical-grade PDF parsing for the study RAG)
    marker_enabled: bool = True
    marker_use_llm: bool = True  # 5th-stage LLM correction on tables
    # Google Gemini key used by Marker's GoogleGeminiService for the
    # table-correction LLM stage. If blank with marker_use_llm=True,
    # Marker raises at converter init and study_rag falls back to pypdf.
    gemini_api_key: str = ""
    # Marker defaults to "gemini-2.0-flash" which Google has retired for
    # new projects. Override here. Safe current pick: "gemini-2.5-flash".
    gemini_model_name: str = "gemini-2.5-flash"
    # Marker's default Gemini retry budget is stingy (2 retries, 30s timeout,
    # and the upstream retry set excludes 5xx — see marker_patch.py for the
    # extended retry codes). Bump these for clinical-study PDFs where one
    # transient 504 from Google leaves a table un-LLM-corrected.
    gemini_max_retries: int = 4
    gemini_timeout: int = 120
    gemini_retry_wait_time: int = 5

    def upload_path(self) -> Path:
        p = Path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def vector_store_path(self) -> Path:
        p = Path(self.vector_store_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()
