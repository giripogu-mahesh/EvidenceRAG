"""Compare prompt designs on two cases: python -m scripts.probe_llm

Prints the raw model output for each design, so a failure can be traced to the prompt,
the output format or the model.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

from scripts.check_conflict import PAPER_A, QUESTION, FixedRetriever
from src.config import Settings
from src.generation.llm_client import OllamaClient, create_llm_client
from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt, system_prompt
from src.logging_config import configure_logging
from src.retrieval.retriever import load_retriever
from src.schemas import LLMAnswer, RetrievedPassage

SHORT = (
    "Answer the question using only the evidence blocks. For each fact, copy an exact quote "
    "from a block and state the fact in one sentence. If the blocks do not answer the question, "
    "return no claims."
)
EXTRACT = (
    "From the evidence blocks, copy the exact sentences that help answer the question. "
    "If none do, return an empty list."
)
PLAIN = (
    "Answer the question in one sentence using only the evidence blocks, "
    "then copy the exact sentence that supports your answer."
)
STRING = {"type": "string"}
FLAT = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"source_id": STRING, "quote": STRING, "claim": STRING},
                "required": ["source_id", "quote", "claim"],
            },
        }
    },
    "required": ["claims"],
}
QUOTES = {
    "type": "object",
    "properties": {
        "quotes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"source_id": STRING, "quote": STRING},
                "required": ["source_id", "quote"],
            },
        }
    },
    "required": ["quotes"],
}


def variants() -> list[tuple[str, str, dict[str, Any] | None]]:
    full = LLMAnswer.model_json_schema()
    return [
        ("A. current rules, schema not in prompt", SYSTEM_PROMPT, full),
        ("B. current rules, schema in prompt (main code)", system_prompt(full), full),
        ("C. short rules, schema in prompt", system_prompt_for(SHORT, full), full),
        ("D. short rules, flat schema", system_prompt_for(SHORT, FLAT), FLAT),
        ("E. quote extraction only", system_prompt_for(EXTRACT, QUOTES), QUOTES),
        ("F. plain text, no JSON", PLAIN, None),
    ]


def system_prompt_for(rules: str, schema: dict[str, Any]) -> str:
    import json

    return f"{rules}\n\nRespond only with JSON that matches this schema:\n{json.dumps(schema)}"


def run(llm: OllamaClient, label: str, passages: list[RetrievedPassage], question: str) -> None:
    user = build_user_prompt(question, passages)
    for name, system, schema in variants():
        try:
            response = llm.client.chat(
                model=llm.model_name,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                format=schema,
                options=llm.options,
            )
            text = " ".join((response.message.content or "").split())
        except Exception as exc:
            text = f"ERROR {exc}"
        print(f"\n[{label}] {name}\n  {text[:600]}")


def main() -> int:
    configure_logging(logging.WARNING)
    settings = Settings()
    llm = create_llm_client(settings)
    if not isinstance(llm, OllamaClient):
        print("this probe needs the Ollama provider")
        return 1

    simple = FixedRetriever([PAPER_A, "On ImageNet with ResNet-50, dropout reduced accuracy."])
    run(llm, "dropout", simple.passages[:1], QUESTION)

    retriever = load_retriever(settings)
    try:
        question = "What optimizer was used to train the Transformer?"
        run(llm, "optimizer", retriever.retrieve(question).passages, question)
    finally:
        retriever.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
