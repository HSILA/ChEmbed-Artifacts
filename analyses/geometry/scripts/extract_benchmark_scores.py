#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATASETS, MODELS, REPOSITORY_ROOT, RESULT_DIR


MODEL_PATHS = {
    "base": "nomic-ai__nomic-embed-text-v1/0759316f275aa0cb93a5b830973843ca66babcf5",
    "vanilla": "BASF-AI__ChEmbed-vanilla/07e70156973b50b2caf483d6455b819697957cdb",
    "progressive": "BASF-AI__ChEmbed-prog/2cac1b6e7f9c5a419fcde18dac57efcde0f0da54",
}

TASK_FILES = {
    "chemrxiv": "ChemRxivRetrieval.json",
    "chemnq": "ChemNQRetrieval.json",
    "chemhotpot": "ChemHotpotQARetrieval.json",
}


def main() -> None:
    source = REPOSITORY_ROOT / "results" / "ChEmbed" / "chemteb" / "results"
    rows = []
    for model_key, model_path in MODEL_PATHS.items():
        for corpus_name, task_file in TASK_FILES.items():
            path = source / model_path / task_file
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload["dataset_revision"] != DATASETS[corpus_name]["revision"]:
                raise AssertionError(f"dataset revision mismatch in {path}")
            if MODELS[model_key]["revision"] not in str(path):
                raise AssertionError(f"model revision mismatch in {path}")
            score = payload["scores"]["test"][0]
            rows.append(
                {
                    "model": model_key,
                    "corpus": corpus_name,
                    "mrr_at_10": score["mrr_at_10"],
                    "ndcg_at_10": score["ndcg_at_10"],
                    "recall_at_10": score["recall_at_10"],
                }
            )

    frame = pd.DataFrame(rows)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    rounded = frame.round(3)
    rounded.to_csv(RESULT_DIR / "benchmark_scores.csv", index=False)
    print(rounded.to_string(index=False))


if __name__ == "__main__":
    main()
