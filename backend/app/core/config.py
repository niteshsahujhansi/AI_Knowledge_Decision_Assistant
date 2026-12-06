"""Application settings using Pydantic BaseSettings."""

from __future__ import annotations

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


# Repository root: AI_Knowledge_Decision_Assistant/
REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[str(REPO_ROOT / ".env"), str(REPO_ROOT / "backend" / ".env")],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_secret_key: str = "dev-only-insecure-secret-change-in-production-32chars"
    app_base_url: str = "http://localhost:3000"
    backend_base_url: str = "http://127.0.0.1:8000"

    # SQLAlchemy ORM URL
    database_url: str = f"sqlite:///{(REPO_ROOT / 'data' / 'app.db').as_posix()}"
    upload_dir: str = str(REPO_ROOT / "data" / "uploads")

    # Qdrant Vector DB
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_path: str = str(REPO_ROOT / "data" / "qdrant")
    qdrant_collection: str = "org_knowledge_chunks"

    # Local Fallback & Decision Model Switches
    allow_local_fallback: bool = True
    enable_decision_model: bool = True

    # LLM (System 2) settings
    llm_provider: str = "auto"  # auto | openai | gemini | openai_compatible | local_fallback
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    openai_compat_base_url: str = ""
    openai_compat_api_key: str = ""
    openai_compat_model: str = "llama-3.1-8b-instant"

    # System 1 Decision Model settings
    system1_provider: str = "auto"  # auto | typesafe_jev | laya_cloud | laya | local_system1
    typesafe_api_key: str = ""
    typesafe_api_url: str = "https://api.typesafe.ai/v1/decide"
    laya_api_url: str = ""  # Optional hosted Laya HTTP endpoint (e.g. your free HF Docker Space URL)
    laya_api_key: str = ""
    enable_laya_local: bool = False
    laya_model_name: str = "convaiinnovations/laya-typed-decisions"

    # Mandatory Knowledge Base limits
    max_docs_per_org: int = 10
    max_pages_per_pdf: int = 20
    max_pdf_size_mb: int = 10

    # Retrieval & Grounding tuning
    chunk_size_chars: int = 900
    chunk_overlap_chars: int = 150
    top_k_chunks: int = 6
    grounding_min_relevance: float = 0.24

    # Demo seeding & logging
    auto_seed_demo: bool = True
    log_level: str = "INFO"
    log_format: str = "text"  # text | json

    @property
    def max_pdf_size_bytes(self) -> int:
        return self.max_pdf_size_mb * 1024 * 1024

    def resolved_llm_provider(self) -> str:
        pref = (self.llm_provider or "auto").lower().strip()
        if pref == "local_fallback":
            return "local_fallback" if self.allow_local_fallback else "unconfigured"
        if pref != "auto":
            return pref
        if self.openai_api_key.strip():
            return "openai"
        if self.gemini_api_key.strip():
            return "gemini"
        if self.openai_compat_base_url.strip():
            return "openai_compatible"
        return "local_fallback" if self.allow_local_fallback else "unconfigured"

    def resolved_system1_provider(self) -> str:
        if not self.enable_decision_model:
            return "disabled"
        pref = (self.system1_provider or "auto").lower().strip()
        if pref == "local_system1":
            return "local_system1" if self.allow_local_fallback else "unconfigured"
        if pref != "auto":
            return pref
        if self.typesafe_api_key.strip():
            return "typesafe_jev"
        if self.laya_api_url.strip():
            return "laya_cloud"
        if self.enable_laya_local:
            return "laya"
        return "local_system1" if self.allow_local_fallback else "unconfigured"


settings = Settings()
os.makedirs(REPO_ROOT / "data", exist_ok=True)
os.makedirs(settings.upload_dir, exist_ok=True)
