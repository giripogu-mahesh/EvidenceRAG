"""Central settings. Override any field with an EVIDENCERAG_ environment variable."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EVIDENCERAG_", env_file=".env", extra="ignore")

    pdf_dir: Path = Path("data/raw_pdfs")
    processed_dir: Path = Path("data/processed")

    chunk_max_tokens: int = Field(default=350, ge=50, le=480)
    chunk_overlap_tokens: int = Field(default=60, ge=0)
    include_references: bool = False

    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"

    qdrant_path: Path = Path("data/index/qdrant")
    qdrant_collection: str = "evidencerag_chunks"

    embedding_batch_size: int = Field(default=32, ge=1)
    query_instruction: str = "Represent this sentence for searching relevant passages: "

    dense_top_k: int = Field(default=30, ge=1)
    sparse_top_k: int = Field(default=30, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    rerank_candidates: int = Field(default=20, ge=1)
    final_top_k: int = Field(default=5, ge=1)
    min_rerank_score: float = Field(default=0.3, ge=0, le=1)  # uncalibrated starting point

    rerank_paper_context: bool = True
    query_rewrite: bool = False  # extra search queries written by the LLM
    verify_claims: bool = False  # LLM check that each quote supports its claim

    eval_dataset_path: Path = Path("data/eval/dataset.json")
    mlflow_tracking_uri: str = "sqlite:///data/eval/mlflow.db"
    mlflow_experiment: str = "evidencerag"
    judge_model: str | None = None  # Ollama model for RAGAS and DeepEval; defaults to ollama_model
    synthetic_dir: Path = Path("data/synthetic")

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    ollama_think: bool | None = None  # False turns off Qwen3-style thinking; None leaves the default
    ollama_num_ctx: int = Field(default=8192, ge=2048)  # small windows truncate evidence
    llm_temperature: float = Field(default=0.0, ge=0, le=2)
    llm_max_tokens: int = Field(default=1024, ge=128)
    llm_provider: Literal["ollama", "openai", "gguf"] = "ollama"
    gguf_path: Path | None = None
    openai_base_url: str | None = None  # any OpenAI-compatible server
    openai_api_key: SecretStr | None = None
    openai_model: str | None = None

    def for_corpus(self, corpus: str) -> Settings:
        """Settings pointing at the real corpus or at the synthetic evaluation corpus."""
        if corpus == "real":
            return self
        root = self.synthetic_dir
        return self.model_copy(
            update={
                "pdf_dir": root / "pdfs",
                "processed_dir": root / "processed",
                "qdrant_path": root / "index" / "qdrant",
            }
        )

    @property
    def index_meta_path(self) -> Path:
        return self.qdrant_path.parent / "index_meta.json"

    @model_validator(mode="after")
    def _check_overlap(self) -> Self:
        if self.chunk_overlap_tokens >= self.chunk_max_tokens // 2:
            raise ValueError("chunk_overlap_tokens must be under half of chunk_max_tokens")
        return self
