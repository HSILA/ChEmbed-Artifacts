#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import EMBEDDING_DIR, RESULT_DIR, SEED, TASK_DIR


CORPORA = ("chemnq", "chemhotpot")
MODELS = ("base", "vanilla", "progressive")
BOOTSTRAPS = 20_000


def load_vectors(model: str, corpus: str, role: str) -> tuple[np.ndarray, dict]:
    path = EMBEDDING_DIR / model / "retrieval" / f"{corpus}_{role}.npy"
    return np.load(path), json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


def reciprocal_ranks_at_10(
    corpus_vectors: np.ndarray, query_vectors: np.ndarray, relevant_indices: list[list[int]]
) -> np.ndarray:
    similarities = query_vectors @ corpus_vectors.T
    reciprocal_ranks = np.zeros(len(query_vectors), dtype=float)
    for query_index, relevant in enumerate(relevant_indices):
        best_relevant_score = float(similarities[query_index, relevant].max())
        rank = 1 + int(np.sum(similarities[query_index] > best_relevant_score))
        reciprocal_ranks[query_index] = 1.0 / rank if rank <= 10 else 0.0
    return reciprocal_ranks


def paired_inference(
    differences: np.ndarray, seed: int, confidence_interval: bool, exact_sign_flip: bool
) -> dict:
    rng = np.random.default_rng(seed)
    observed = float(differences.mean())
    result = {"mean_difference": observed, "n_queries": len(differences)}

    if confidence_interval:
        bootstrap_indices = rng.integers(0, len(differences), size=(BOOTSTRAPS, len(differences)))
        bootstrap = differences[bootstrap_indices].mean(axis=1)
        low, high = np.quantile(bootstrap, [0.025, 0.975])
        result.update({"ci_low": float(low), "ci_high": float(high), "n_bootstraps": BOOTSTRAPS})

    if exact_sign_flip:
        if len(differences) > 20:
            raise ValueError("exact sign-flip enumeration is restricted to at most 20 paired observations")
        assignment_count = 1 << len(differences)
        codes = np.arange(assignment_count, dtype=np.uint32)[:, None]
        bits = (codes >> np.arange(len(differences), dtype=np.uint32)) & 1
        signs = bits.astype(np.float64) * 2.0 - 1.0
        null = (signs * differences).mean(axis=1)
        p_value = float(np.mean(np.abs(null) >= abs(observed)))
        result.update(
            {
                "paired_sign_flip_p_value_two_sided": p_value,
                "n_sign_assignments": assignment_count,
                "sign_flip_mode": "exact_enumeration",
            }
        )
    return result


def scores_for_corpus(corpus: str) -> pd.DataFrame:
    corpus_frame = pd.read_parquet(TASK_DIR / f"{corpus}_corpus.parquet")
    query_frame = pd.read_parquet(TASK_DIR / f"{corpus}_queries.parquet")
    qrels = pd.read_parquet(TASK_DIR / f"{corpus}_qrels.parquet")
    qrels = qrels[qrels["split"] == "test"].copy()
    test_query_ids = qrels["query-id"].drop_duplicates().astype(str).tolist()
    relevant_ids = qrels.groupby("query-id", sort=False)["corpus-id"].apply(lambda values: values.astype(str).tolist()).to_dict()

    rows = []
    expected_scores = pd.read_csv(RESULT_DIR / "benchmark_scores.csv")
    for model in MODELS:
        corpus_vectors, corpus_metadata = load_vectors(model, corpus, "corpus")
        query_vectors, query_metadata = load_vectors(model, corpus, "queries")
        if corpus_metadata["prompt"] != "search_document: " or query_metadata["prompt"] != "search_query: ":
            raise AssertionError(f"prompt mismatch for {model}/{corpus}")
        corpus_ids = corpus_frame["_id"].astype(str).tolist()
        query_ids = query_frame["_id"].astype(str).tolist()
        if corpus_metadata["ids"] != corpus_ids or query_metadata["ids"] != query_ids:
            raise AssertionError(f"ID alignment mismatch for {model}/{corpus}")
        corpus_hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in corpus_frame["embedding_text"].astype(str)]
        query_hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in query_frame["text"].astype(str)]
        if corpus_metadata["text_hashes"] != corpus_hashes or query_metadata["text_hashes"] != query_hashes:
            raise AssertionError(f"text alignment mismatch for {model}/{corpus}")

        corpus_index = {identifier: index for index, identifier in enumerate(corpus_ids)}
        query_index = {identifier: index for index, identifier in enumerate(query_ids)}
        selected_queries = [query_index[identifier] for identifier in test_query_ids]
        selected_relevant = [[corpus_index[value] for value in relevant_ids[query_id]] for query_id in test_query_ids]
        values = reciprocal_ranks_at_10(corpus_vectors, query_vectors[selected_queries], selected_relevant)

        expected = float(
            expected_scores.loc[
                (expected_scores["model"] == model) & (expected_scores["corpus"] == corpus), "mrr_at_10"
            ].iloc[0]
        )
        if round(float(values.mean()), 3) != round(expected, 3):
            raise AssertionError(f"computed MRR@10 does not reproduce the saved result for {model}/{corpus}")
        for query_id, value in zip(test_query_ids, values):
            rows.append({"query_id": query_id, "model": model, "reciprocal_rank_at_10": value})
    return pd.DataFrame(rows)


def main() -> None:
    rows = []
    for corpus_number, corpus in enumerate(CORPORA):
        per_query = scores_for_corpus(corpus).pivot(
            index="query_id", columns="model", values="reciprocal_rank_at_10"
        )
        for model_number, model in enumerate(("vanilla", "progressive")):
            rows.append(
                {
                    "corpus": corpus,
                    "comparison": f"{model}_minus_base",
                    **paired_inference(
                        (per_query[model] - per_query["base"]).to_numpy(),
                        SEED + 100 * corpus_number + model_number,
                        confidence_interval=corpus == "chemnq",
                        exact_sign_flip=corpus == "chemhotpot",
                    ),
                }
            )
    result = pd.DataFrame(rows)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    rounded = result.round(3)
    rounded.to_csv(RESULT_DIR / "retrieval_inference.csv", index=False)
    print(rounded.to_string(index=False))


if __name__ == "__main__":
    main()
