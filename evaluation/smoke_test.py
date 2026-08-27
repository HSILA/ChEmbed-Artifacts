#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import mteb
from datasets import Dataset, DatasetDict
from mteb.abstasks import AbsTaskSTS
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.cache import ResultCache
from mteb.models.model_implementations.random_baseline import (
    random_encoder_baseline,
)


EVALUATION_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = EVALUATION_DIR.parent
SMOKE_ROOT = REPOSITORY_ROOT / "results" / "_smoke"


class PathSmokeSTS(AbsTaskSTS):
    metadata = TaskMetadata(
        name="ChEmbedPathSmokeSTS",
        dataset={
            "path": "local/chembed-path-smoke",
            "revision": "0000000000000000000000000000000000000000",
        },
        description="In-memory data for checking the local MTEB result path.",
        type="STS",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="cosine_spearman",
        date=("2026-01-01", "2026-01-01"),
        domains=["Constructed"],
        task_subtypes=None,
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="created",
        bibtex_citation="",
    )

    def load_data(self, **kwargs) -> None:
        self.dataset = DatasetDict(
            {
                "test": Dataset.from_dict(
                    {
                        "sentence1": [
                            "water is a liquid",
                            "sodium chloride is a salt",
                            "benzene is aromatic",
                            "ethanol contains oxygen",
                            "iron is a metal",
                            "helium is a noble gas",
                        ],
                        "sentence2": [
                            "liquid water",
                            "common salt is sodium chloride",
                            "an aromatic benzene ring",
                            "oxygen is present in ethanol",
                            "metallic iron",
                            "helium belongs to the noble gases",
                        ],
                        "score": [5.0, 4.5, 4.0, 3.5, 3.0, 2.5],
                    }
                )
            }
        )
        self.data_loaded = True


def parse_args() -> argparse.Namespace:
    default_run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    parser = argparse.ArgumentParser(
        description="Run an in-memory MTEB task and verify the repository result path."
    )
    parser.add_argument("--run-id", default=default_run_id)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_id):
        raise ValueError("--run-id may contain only letters, numbers, dots, underscores and hyphens")

    run_dir = SMOKE_ROOT / args.run_id
    if run_dir.exists():
        raise FileExistsError(f"refusing to reuse existing smoke directory: {run_dir}")

    cache = ResultCache(cache_path=run_dir)
    task = PathSmokeSTS()
    mteb.evaluate(
        random_encoder_baseline,
        tasks=[task],
        cache=cache,
        overwrite_strategy="only-missing",
        show_progress_bar=False,
        num_proc=1,
    )

    result_path = cache.get_task_result_path(
        task.metadata.name,
        random_encoder_baseline,
    )
    if not result_path.is_file():
        raise RuntimeError(f"MTEB did not write the expected result: {result_path}")
    if REPOSITORY_ROOT not in result_path.parents or SMOKE_ROOT not in result_path.parents:
        raise RuntimeError(f"MTEB wrote outside the smoke result root: {result_path}")

    print(result_path.relative_to(REPOSITORY_ROOT))


if __name__ == "__main__":
    main()
