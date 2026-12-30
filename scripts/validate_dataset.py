"""Check that every gold evidence phrase exists in your corpus: python -m scripts.validate_dataset

Run this before an evaluation. A phrase that no chunk contains would make the metrics look
worse than the system really is.
"""

from __future__ import annotations

import sys

from src.config import Settings
from src.evaluation.dataset import load_dataset, unmatched_groups
from src.ingestion.pipeline import load_chunks


def main() -> int:
    settings = Settings()
    dataset = load_dataset(settings.eval_dataset_path)
    print(f"{len(dataset.cases)} cases; scenarios missing: {[s.value for s in dataset.missing_scenarios()]}")
    problems = 0
    for corpus in ("real", "synthetic"):
        path = settings.for_corpus(corpus).processed_dir / "chunks.jsonl"
        cases = [c for c in dataset.cases if c.corpus == corpus]
        if not path.exists():
            print(f"[{corpus}] {len(cases)} cases, but no chunks at {path} (build the corpus first)")
            problems += 1
            continue
        missing = unmatched_groups(cases, load_chunks(path))
        print(f"[{corpus}] {len(cases)} cases checked, {len(missing)} evidence groups not found")
        for line in missing:
            print(f"  - {line}")
        problems += len(missing)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
