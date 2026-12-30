"""Rescore stored runs with the current dataset and compare them.

    python -m scripts.rescore --run-name baseline-v2 --run-name qwen14b
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.config import Settings
from src.evaluation.dataset import dataset_sha256, load_dataset
from src.evaluation.rescore import rescore
from src.evaluation.tracking import load_report, log_report
from src.logging_config import configure_logging

logger = logging.getLogger("rescore")
COLUMNS = [
    "abstention_accuracy",
    "false_abstention_rate",
    "unsafe_answer_rate",
    "answer_correctness",
    "citation_correctness",
    "retrieval_recall",
    "conflict_accuracy",
    "paraphrase_consistency",
    "mean_latency_s",
]


def main() -> int:
    configure_logging(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", action="append", required=True)
    parser.add_argument("--no-mlflow", action="store_true", help="only print the comparison")
    args = parser.parse_args()

    settings = Settings()
    dataset = load_dataset(settings.eval_dataset_path)
    sha = dataset_sha256(settings.eval_dataset_path)
    rows: dict[str, dict[str, float]] = {}
    try:
        for name in args.run_name:
            run_id, report = load_report(name, settings.mlflow_tracking_uri, settings.mlflow_experiment)
            fresh = rescore(report, dataset, sha)
            rows[name] = fresh.summary
            if not args.no_mlflow:
                log_report(
                    fresh,
                    settings.mlflow_tracking_uri,
                    settings.mlflow_experiment,
                    Path("data/eval/mlartifacts"),
                    settings.eval_dataset_path,
                )
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    width = max(len(n) for n in rows) + 2
    print(" " * width + " ".join(f"{c[:14]:>14}" for c in COLUMNS))
    for name, summary in rows.items():
        cells = [f"{summary[c]:>14.3f}" if c in summary else f"{'-':>14}" for c in COLUMNS]
        print(f"{name:<{width}}" + " ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
