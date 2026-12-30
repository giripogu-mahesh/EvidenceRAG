"""An LLM check of each claim against the exact quotes cited for it.

The verifier proves that quotes exist. This asks the harder question: does the quote say what
the claim says, and does the claim help answer the question? It is a small yes/no task, which
suits a small model better than writing the answer did.
"""

from __future__ import annotations

import json
import logging

from pydantic import ValidationError

from src.generation.llm_client import LLMClient
from src.schemas import Claim, StrictModel

logger = logging.getLogger(__name__)

SYSTEM = """You check whether quotes support a claim.

supported: true only if the quotes, taken together, state everything the claim says. Answer
false if the claim adds a detail that the quotes do not contain, such as a model, dataset,
matrix, number or condition.
relevant: true only if the claim helps answer the question that was asked."""


class SupportVerdict(StrictModel):
    supported: bool
    relevant: bool


class ClaimChecker:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
        self.schema = SupportVerdict.model_json_schema()
        instructions = "Respond only with JSON that matches this schema:"
        self.system = f"{SYSTEM}\n\n{instructions}\n{json.dumps(self.schema)}"

    def keep(self, question: str, claim: Claim) -> bool:
        quotes = "\n".join(f'- "{c.snippet}"' for c in claim.citations)
        user = f"QUESTION: {question}\n\nCLAIM: {claim.text}\n\nQUOTES:\n{quotes}"
        for _ in range(2):
            raw = self.llm.generate(self.system, user, self.schema)
            try:
                verdict = SupportVerdict.model_validate_json(raw)
            except ValidationError:
                continue
            if not (verdict.supported and verdict.relevant):
                logger.info("claim dropped (%s): %s", verdict.model_dump(), claim.text)
            return verdict.supported and verdict.relevant
        return False  # an unreadable verdict is not evidence of support
