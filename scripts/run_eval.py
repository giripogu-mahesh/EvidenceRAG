"""Run the evaluation: python -m scripts.run_eval [--judge ragas|deepeval|both|none] [options]"""

from __future__ import annotations

import argparse
import io
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from src.config import Settings
from src.evaluation.dataset import EvalCase, Scenario, dataset_sha256, load_dataset
from src.evaluation.harness import Evaluator
from src.evaluation.judges import create_judges
from src.evaluation.report import EvalReport, describe_misses, summarize
from src.evaluation.tracking import git_commit, log_report, prompt_fingerprint
from src.generation.llm_client import create_llm_client
from src.generation.pipeline import create_pipeline
from src.logging_config import configure_logging
from src.retrieval.query_rewrite import LLMQueryRewriter
from src.retrieval.retriever import load_retriever
from src.schemas import EvalResult

logger = logging.getLogger("run_eval")


def progress(done: int, total: int, result: EvalResult) -> None:
    response = result.response
    outcome = "ERROR" if response is None else ("abstained" if response.insufficient_evidence else "answered")
    print(f"[{done}/{total}] {result.question_id:<22} {outcome}", flush=True)


def main() -> int:
    configure_logging(logging.WARNING)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", choices=["ragas", "deepeval", "both", "none"], default="ragas")
    parser.add_argument("--scenario", action="append", choices=[s.value for s in Scenario])
    parser.add_argument("--case", action="append", help="run only this case id (repeatable)")
    parser.add_argument("--limit", type=int, help="run only the first N selected cases")
    parser.add_argument("--run-name")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--debug", action="store_true", help="show evidence and raw model output")
    args = parser.parse_args()

    if args.debug:
        logging.getLogger("src.generation").setLevel(logging.DEBUG)
    settings = Settings()
    dataset = load_dataset(settings.eval_dataset_path)
    cases: list[EvalCase] = [
        c
        for c in dataset.cases
        if (not args.scenario or c.scenario.value in args.scenario) and (not args.case or c.id in args.case)
    ][: args.limit]
    if not cases:
        logger.error("no cases selected")
        return 2

    judge_names = {"both": ["ragas", "deepeval"], "none": []}.get(args.judge, [args.judge])
    started = datetime.now(UTC)
    results: list[EvalResult] = []
    try:
        judges = create_judges(judge_names, settings)
        llm = create_llm_client(settings)
        for corpus in ("real", "synthetic"):
            subset = [c for c in cases if c.corpus == corpus]
            if not subset:
                continue
            print(f"\n== {corpus} corpus: {len(subset)} cases")
            rewriter = LLMQueryRewriter(llm) if settings.query_rewrite else None
            retriever = load_retriever(settings.for_corpus(corpus), rewriter)
            try:
                evaluator = Evaluator(create_pipeline(settings, retriever, llm), judges)
                results += evaluator.run(subset, progress)
            finally:
                retriever.close()
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1

    summary, by_scenario = summarize(results, dataset, judge_names)
    report = EvalReport(
        run_name=args.run_name or f"eval-{started:%Y%m%d-%H%M%S}",
        started_at=started,
        dataset_sha256=dataset_sha256(settings.eval_dataset_path),
        primary_judge=judge_names[0] if judge_names else None,
        results=results,
        summary=summary,
        by_scenario=by_scenario,
        params={
            "n_cases": str(len(results)),
            "judges": ",".join(judge_names) or "none",
            "judge_model": settings.judge_model or settings.ollama_model,
            "answer_model": llm.model_name,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "min_rerank_score": str(settings.min_rerank_score),
            "rerank_paper_context": str(settings.rerank_paper_context),
            "final_top_k": str(settings.final_top_k),
            "rerank_candidates": str(settings.rerank_candidates),
            "query_rewrite": str(settings.query_rewrite),
            "verify_claims": str(settings.verify_claims),
            "chunk_max_tokens": str(settings.chunk_max_tokens),
            "prompt_sha": prompt_fingerprint(),
            "git_commit": git_commit(),
        },
    )

    print("\n== summary")
    for name, value in sorted(summary.items()):
        print(f"  {name:<28} {value:.3f}")
    misses = describe_misses(results)
    if misses:
        print("\n== cases that missed expectations")
        print("\n".join(misses))
    path = Path("data/eval/runs") / f"{started:%Y%m%d-%H%M%S-%f}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(f"Full results saved to {path}")
    if not args.no_mlflow:
        run_id = log_report(
            report,
            settings.mlflow_tracking_uri,
            settings.mlflow_experiment,
            Path("data/eval/mlartifacts"),
            settings.eval_dataset_path,
        )
        print(f"\nlogged to MLflow run {run_id}")
        print(f"view: mlflow ui --backend-store-uri {settings.mlflow_tracking_uri}")
    return int(any(r.response is None for r in results))


if __name__ == "__main__":
    sys.exit(main())
