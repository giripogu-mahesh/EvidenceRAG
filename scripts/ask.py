"""Answer a question from the indexed papers: python -m scripts.ask "your question" [--json]"""

from __future__ import annotations

import argparse
import io
import logging
import sys

from src.config import Settings
from src.generation.llm_client import create_llm_client
from src.generation.pipeline import create_pipeline
from src.logging_config import configure_logging
from src.retrieval.query_rewrite import LLMQueryRewriter
from src.retrieval.retriever import load_retriever
from src.schemas import RAGResponse

logger = logging.getLogger("ask")


def show(response: RAGResponse) -> None:
    seconds = (response.latency_ms or 0) / 1000
    if response.insufficient_evidence:
        reason = response.abstention_reason.value if response.abstention_reason else "unknown"
        print(f"\nINSUFFICIENT EVIDENCE ({reason})\n{response.answer}")
    else:
        print("\nANSWER")
        for claim in response.claims:
            print(f"- {claim.render()}")
        for conflict in response.conflicts:
            print(f"\nCONFLICTING FINDINGS: {conflict.topic}")
            for position in conflict.positions:
                print(f"- {position.render()}")
        print("\nSOURCES")
        for citation in response.citations:
            print(f'{citation.marker}\n    "{citation.snippet}"')
    print(f"\n({seconds:.1f}s, {response.dropped_claims} claims dropped by verification)")


def main() -> int:
    configure_logging(logging.WARNING)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="print the full response as JSON")
    parser.add_argument("--debug", action="store_true", help="show the evidence and raw model output")
    args = parser.parse_args()

    if args.debug:
        logging.getLogger("src.generation").setLevel(logging.DEBUG)
    settings = Settings()
    try:
        llm = create_llm_client(settings)
        retriever = load_retriever(settings, LLMQueryRewriter(llm) if settings.query_rewrite else None)
        try:
            response = create_pipeline(settings, retriever, llm).answer(args.question)
        finally:
            retriever.close()
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(response.model_dump_json(indent=2))
    else:
        show(response)
    return 0


if __name__ == "__main__":
    sys.exit(main())
