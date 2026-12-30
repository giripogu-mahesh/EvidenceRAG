"""Log an evaluation run to MLflow."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from src.evaluation.report import EvalReport
from src.generation.prompts import SYSTEM_PROMPT
from src.schemas import EvalResult


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def prompt_fingerprint() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12]


def _case_rows(results: list[EvalResult], primary: str | None) -> list[dict[str, object]]:
    rows = []
    for r in results:
        response = r.response
        reason = response.abstention_reason.value if response and response.abstention_reason else ""
        row: dict[str, object] = {
            "id": r.question_id,
            "scenario": r.scenario,
            "question": r.question,
            "abstained": None if response is None else response.insufficient_evidence,
            "abstention_reason": reason,
            "abstention_correct": r.abstention_correct,
            "conflicts_found": None if response is None else len(response.conflicts),
            "conflict_correct": r.conflict_correct,
            "answer": "" if response is None else response.answer,
            "retrieval_recall": r.retrieval_recall,
            "citation_correctness": r.citation_correctness,
            "errors": "; ".join(r.errors),
        }
        row.update({f"judge_{k}": v for k, v in (r.judge_scores.get(primary or "", {})).items()})
        rows.append(row)
    return rows


def log_report(
    report: EvalReport, tracking_uri: str, experiment: str, artifact_dir: Path, dataset_path: Path
) -> str:
    """Log params, metrics and artifacts; return the MLflow run id."""
    import mlflow
    import pandas as pd  # type: ignore[import-untyped]

    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(experiment, artifact_location=artifact_dir.resolve().as_uri())
    mlflow.set_experiment(experiment)

    with mlflow.start_run(run_name=report.run_name) as run:
        mlflow.log_params(report.params)
        mlflow.log_metrics(report.summary)
        for scenario, metrics in report.by_scenario.items():
            mlflow.log_metrics({f"scenario.{scenario}.{name}": v for name, v in metrics.items()})
        mlflow.log_dict(report.model_dump(mode="json"), "report.json")
        mlflow.log_table(pd.DataFrame(_case_rows(report.results, report.primary_judge)), "cases.json")
        mlflow.log_artifact(str(dataset_path))
        return str(run.info.run_id)


def load_report(run_name: str, tracking_uri: str, experiment: str) -> tuple[str, EvalReport]:
    """The newest run with this name: its id and the report stored with it."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=f"attributes.run_name = '{run_name}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )
    if not runs:
        raise ValueError(f"no run named {run_name!r} in experiment {experiment!r}")
    run_id = str(runs[0].info.run_id)
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="report.json")
    return run_id, EvalReport.model_validate_json(Path(path).read_text(encoding="utf-8"))
