"""LLM judges for faithfulness, answer relevancy, context precision and context recall.

Both libraries are driven through Ollama's native structured output (a JSON schema enforced
during decoding), which is far more reliable with small local models than free-form JSON.
A judge never crashes a run: a metric that fails is recorded as None and counted.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from src.config import Settings

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # before deepeval is imported

logger = logging.getLogger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)


@dataclass
class JudgeResult:
    scores: dict[str, float | None] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


class Judge(Protocol):
    name: str

    def score(
        self, question: str, answer: str, contexts: list[str], reference: str | None
    ) -> JudgeResult: ...


def _clean(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


class StructuredOllama:
    """Ask Ollama for an instance of a pydantic model, with the schema also in the prompt."""

    def __init__(
        self, host: str, model: str, num_ctx: int, max_tokens: int = 2048, think: bool | None = None
    ) -> None:
        import ollama

        self.client = ollama.Client(host=host, timeout=600)
        self.model = model
        self.extra: dict[str, Any] = {} if think is None else {"think": think}
        self.options = {"num_ctx": num_ctx, "temperature": 0.0, "num_predict": max_tokens, "seed": 0}

    def ask(self, prompt: str, response_model: type[ModelT]) -> ModelT:
        schema = response_model.model_json_schema()
        full_prompt = f"{prompt}\n\nRespond only with JSON that matches this schema:\n{json.dumps(schema)}"
        last_error: Exception | None = None
        for _ in range(2):
            response = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": full_prompt}],
                format=schema,
                options=self.options,
                **self.extra,
            )
            try:
                return response_model.model_validate_json(response.message.content or "")
            except ValidationError as exc:
                last_error = exc
        raise ValueError(f"judge returned invalid JSON twice: {last_error}")


# --- RAGAS -------------------------------------------------------------------


class RagasJudge:
    name = "ragas"

    def __init__(self, ollama: StructuredOllama, embeddings: Any) -> None:
        from ragas.llms.base import InstructorBaseRagasLLM
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )

        class OllamaRagasLLM(InstructorBaseRagasLLM):
            def generate(self, prompt: str, response_model: type[ModelT]) -> ModelT:
                return ollama.ask(prompt, response_model)

            async def agenerate(self, prompt: str, response_model: type[ModelT]) -> ModelT:
                return await asyncio.to_thread(ollama.ask, prompt, response_model)

        llm = OllamaRagasLLM()
        self.faithfulness = Faithfulness(llm=llm)
        self.answer_relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)
        self.context_precision = ContextPrecision(llm=llm)
        self.context_recall = ContextRecall(llm=llm)

    def score(
        self, question: str, answer: str, contexts: list[str], reference: str | None
    ) -> JudgeResult:
        calls: dict[str, Any] = {
            "faithfulness": lambda: self.faithfulness.ascore(
                user_input=question, response=answer, retrieved_contexts=contexts
            ),
            "answer_relevancy": lambda: self.answer_relevancy.ascore(
                user_input=question, response=answer
            ),
        }
        if reference:
            calls["context_precision"] = lambda: self.context_precision.ascore(
                user_input=question, reference=reference, retrieved_contexts=contexts
            )
            calls["context_recall"] = lambda: self.context_recall.ascore(
                user_input=question, retrieved_contexts=contexts, reference=reference
            )
        result = JudgeResult()
        for metric, call in calls.items():
            try:
                result.scores[metric] = _clean(asyncio.run(call()).value)
            except Exception as exc:  # a judge failure must not stop the run
                logger.warning("ragas %s failed: %s", metric, exc)
                result.scores[metric] = None
                result.errors.append(f"ragas.{metric}: {exc}")
        return result


# --- DeepEval ----------------------------------------------------------------


def _deepeval_model(ollama: StructuredOllama) -> Any:
    from deepeval.models import DeepEvalBaseLLM

    class OllamaDeepEvalModel(DeepEvalBaseLLM):
        def __init__(self) -> None:
            super().__init__(ollama.model)

        def load_model(self) -> Any:
            return ollama

        def generate(self, prompt: str, schema: type[BaseModel] | None = None, **_: Any) -> Any:
            if schema is None:
                return ollama.client.chat(
                    model=ollama.model,
                    messages=[{"role": "user", "content": prompt}],
                    options=ollama.options,
                ).message.content
            return ollama.ask(prompt, schema)

        async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None, **_: Any) -> Any:
            return await asyncio.to_thread(self.generate, prompt, schema)

        def get_model_name(self) -> str:
            return f"ollama/{ollama.model}"

    return OllamaDeepEvalModel()


class DeepEvalJudge:
    name = "deepeval"

    def __init__(self, ollama: StructuredOllama) -> None:
        self.model = _deepeval_model(ollama)

    def score(
        self, question: str, answer: str, contexts: list[str], reference: str | None
    ) -> JudgeResult:
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            FaithfulnessMetric,
        )
        from deepeval.test_case import LLMTestCase

        case = LLMTestCase(
            input=question,
            actual_output=answer,
            expected_output=reference,
            retrieval_context=list(contexts),  # type: ignore[arg-type]
        )
        metrics: dict[str, Any] = {
            "faithfulness": FaithfulnessMetric,
            "answer_relevancy": AnswerRelevancyMetric,
        }
        if reference:
            metrics["context_precision"] = ContextualPrecisionMetric
            metrics["context_recall"] = ContextualRecallMetric
        result = JudgeResult()
        for name, metric_class in metrics.items():
            try:
                metric = metric_class(model=self.model, async_mode=False, include_reason=False)
                result.scores[name] = _clean(metric.measure(case, _show_indicator=False))
            except Exception as exc:
                logger.warning("deepeval %s failed: %s", name, exc)
                result.scores[name] = None
                result.errors.append(f"deepeval.{name}: {exc}")
        return result


def create_judges(names: list[str], settings: Settings) -> list[Judge]:
    """Build the requested judges. All share one Ollama judge model."""
    if not names:
        return []
    ollama = StructuredOllama(
        settings.ollama_host,
        settings.judge_model or settings.ollama_model,
        settings.ollama_num_ctx,
        think=settings.ollama_think,
    )
    judges: list[Judge] = []
    for name in names:
        if name == "ragas":
            judges.append(RagasJudge(ollama, _ragas_embeddings(settings)))
        elif name == "deepeval":
            judges.append(DeepEvalJudge(ollama))
        else:
            raise ValueError(f"unknown judge {name!r}")
    return judges


def _ragas_embeddings(settings: Settings) -> Any:
    from ragas.embeddings import BaseRagasEmbedding

    from src.retrieval.embedder import SentenceTransformerEmbedder

    embedder = SentenceTransformerEmbedder(settings.embedding_model, "", settings.embedding_batch_size)

    class LocalEmbeddings(BaseRagasEmbedding):
        def embed_text(self, text: str, **_: Any) -> list[float]:
            return embedder.embed_query(text)

        async def aembed_text(self, text: str, **_: Any) -> list[float]:
            return await asyncio.to_thread(embedder.embed_query, text)

    return LocalEmbeddings()
