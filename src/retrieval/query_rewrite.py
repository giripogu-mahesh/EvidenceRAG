"""Rewrite a question into several search queries.

Papers rarely use the asker's words ("learning algorithm" vs "optimizer"), and a question
with two parts needs evidence for each part. The original question is always kept.
"""

from __future__ import annotations

import json
import logging
from typing import Protocol

from pydantic import ValidationError

from src.generation.llm_client import GenerationError, LLMClient
from src.schemas import StrictModel

logger = logging.getLogger(__name__)

SYSTEM = """You write search queries for a collection of research papers.

Given a question, write up to 3 short queries:
- one that restates the question with the terminology a paper would use (for example "optimizer"
  for "learning algorithm", "hardware" for "computing setup");
- if the question has several parts, one query per part.
Each query must stay within the question's topic. Do not answer the question."""


class Queries(StrictModel):
    queries: list[str]


class QueryRewriter(Protocol):
    def rewrite(self, question: str) -> list[str]: ...


class LLMQueryRewriter:
    def __init__(self, llm: LLMClient, max_queries: int = 3) -> None:
        self.llm = llm
        self.max_queries = max_queries
        schema = Queries.model_json_schema()
        self.schema = schema
        self.system = f"{SYSTEM}\n\nRespond only with JSON that matches this schema:\n{json.dumps(schema)}"

    def rewrite(self, question: str) -> list[str]:
        """Extra queries beyond the question. Any failure just means searching with the question."""
        try:
            queries = Queries.model_validate_json(self.llm.generate(self.system, question, self.schema))
        except (GenerationError, ValidationError) as exc:
            logger.warning("query rewriting failed, using the original question: %s", exc)
            return []
        seen = {question.strip().lower()}
        extra = []
        for query in (q.strip() for q in queries.queries):
            if len(query) >= 4 and query.lower() not in seen:
                seen.add(query.lower())
                extra.append(query)
        return extra[: self.max_queries]
