"""LLM back ends that return JSON constrained to a schema."""

from __future__ import annotations

import logging
from typing import Any, Protocol

from src.config import Settings

logger = logging.getLogger(__name__)


class GenerationError(RuntimeError):
    """The model could not be reached or returned unusable output. Not an abstention."""


class LLMClient(Protocol):
    model_name: str

    def generate(self, system: str, user: str, schema: dict[str, Any]) -> str: ...


def _messages(system: str, user: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class OllamaClient:
    def __init__(
        self,
        host: str,
        model: str,
        num_ctx: int,
        temperature: float,
        max_tokens: int,
        think: bool | None = None,
    ) -> None:
        import ollama

        self.client = ollama.Client(host=host, timeout=300)
        self.model_name = model
        self.num_ctx = num_ctx
        self.extra: dict[str, Any] = {} if think is None else {"think": think}
        self.options = {
            "num_ctx": num_ctx,
            "temperature": temperature,
            "num_predict": max_tokens,
            "seed": 0,
        }

    def generate(self, system: str, user: str, schema: dict[str, Any]) -> str:
        try:
            response = self.client.chat(
                model=self.model_name,
                messages=_messages(system, user),
                format=schema,
                options=self.options,
                **self.extra,
            )
        except Exception as exc:  # the library raises its own and httpx's error types
            raise GenerationError(f"Ollama request failed: {exc}") from exc
        if response.done_reason == "length":
            raise GenerationError("answer was cut off; raise EVIDENCERAG_LLM_MAX_TOKENS")
        # Ollama drops the start of an over-long prompt without an error.
        if (response.prompt_eval_count or 0) >= self.num_ctx - self.options["num_predict"]:
            logger.warning("prompt is close to the context limit; evidence may be truncated")
        return response.message.content or ""


class OpenAICompatibleClient:
    def __init__(
        self, model: str, api_key: str, base_url: str | None, temperature: float, max_tokens: int
    ) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=300)
        self.model_name = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, system: str, user: str, schema: dict[str, Any]) -> str:
        try:
            response = self.client.chat.completions.create(  # type: ignore[call-overload]
                model=self.model_name,
                messages=_messages(system, user),
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "strict": True, "schema": schema},
                },
            )
        except Exception as exc:
            raise GenerationError(f"LLM request failed: {exc}") from exc
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise GenerationError("answer was cut off; raise EVIDENCERAG_LLM_MAX_TOKENS")
        return choice.message.content or ""


class GGUFClient:
    """Optional local CPU generation from one chat-tuned GGUF file."""
    def __init__(self, settings: Settings):
        if not settings.gguf_path or not settings.gguf_path.is_file():
            raise GenerationError("Set EVIDENCERAG_GGUF_PATH to a local chat model file.")
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise GenerationError("Install llama-cpp-python for GGUF generation.") from exc
        self.model_name = settings.gguf_path.name
        self.model = Llama(model_path=str(settings.gguf_path), n_ctx=settings.ollama_num_ctx,
                           n_threads=4, n_threads_batch=4, seed=0, verbose=False)
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens

    def generate(self, system: str, user: str, schema: dict[str, Any]) -> str:
        try:
            result = self.model.create_chat_completion(
                messages=_messages(system, user), temperature=self.temperature,
                max_tokens=self.max_tokens, response_format={"type": "json_object", "schema": schema},
            )
            choice = result["choices"][0]
            if choice["finish_reason"] == "length":
                raise ValueError("Model output truncated")
            return choice["message"]["content"] or ""
        except Exception as exc:
            raise GenerationError(f"Local GGUF generation failed: {exc}") from exc


def create_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "gguf":
        return GGUFClient(settings)
    if settings.llm_provider == "ollama":
        return OllamaClient(
            settings.ollama_host,
            settings.ollama_model,
            settings.ollama_num_ctx,
            settings.llm_temperature,
            settings.llm_max_tokens,
            settings.ollama_think,
        )
    if not (settings.openai_model and settings.openai_api_key):
        raise GenerationError("set EVIDENCERAG_OPENAI_MODEL and EVIDENCERAG_OPENAI_API_KEY")
    return OpenAICompatibleClient(
        settings.openai_model,
        settings.openai_api_key.get_secret_value(),
        settings.openai_base_url,
        settings.llm_temperature,
        settings.llm_max_tokens,
    )
