#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATASETS, DATA_DIR, SEED, TASK_DIR


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def group_ids(frame: pd.DataFrame, kind: str) -> pd.Series:
    if kind == "chemrxiv_paper_id":
        return frame["_id"].astype(str).str.rsplit("_", n=1).str[0]
    if kind == "title":
        title = frame["title"].fillna("").astype(str)
        return title.where(title.str.len() > 0, frame["_id"].astype(str))
    raise ValueError(f"unknown group kind: {kind}")


def one_passage_per_group(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = frame["group_id"].drop_duplicates().to_numpy()
    selected_groups = rng.choice(groups, size=min(n, len(groups)), replace=False)
    selected_rows = []
    for group in selected_groups:
        candidates = frame.index[frame["group_id"] == group].to_numpy()
        selected_rows.append(int(rng.choice(candidates)))
    remaining_count = min(n, len(frame)) - len(selected_rows)
    if remaining_count > 0:
        remaining = frame.index.difference(pd.Index(selected_rows)).to_numpy()
        selected_rows.extend(rng.choice(remaining, size=remaining_count, replace=False).astype(int).tolist())
    result = frame.loc[selected_rows].copy().reset_index(drop=True)
    result["initial_sample_order"] = np.arange(len(result), dtype=int)
    return result


def prepare_corpus(source: Path, corpus_name: str, group_kind: str) -> pd.DataFrame:
    corpus = pd.read_parquet(source).copy()
    corpus["_id"] = corpus["_id"].astype(str)
    corpus["text"] = corpus["text"].fillna("").astype(str)
    if "title" not in corpus:
        corpus["title"] = ""
    corpus["title"] = corpus["title"].fillna("").astype(str)
    if corpus["_id"].duplicated().any():
        raise ValueError(f"duplicate corpus IDs in {corpus_name}")

    corpus["embedding_text"] = corpus["text"].str.strip()
    has_title = corpus["title"].str.len() > 0
    corpus.loc[has_title, "embedding_text"] = (
        corpus.loc[has_title, "title"] + " " + corpus.loc[has_title, "text"]
    ).str.strip()
    corpus["corpus"] = corpus_name
    corpus["group_id"] = group_ids(corpus, group_kind)
    corpus["text_sha256"] = corpus["embedding_text"].map(sha256_text)
    corpus["word_count"] = corpus["embedding_text"].str.split().str.len().astype(int)
    corpus["char_count"] = corpus["embedding_text"].str.len().astype(int)
    return corpus[
        [
            "corpus",
            "_id",
            "title",
            "text",
            "embedding_text",
            "group_id",
            "text_sha256",
            "word_count",
            "char_count",
        ]
    ]


def select_analysis_sample(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    balanced = {}
    for corpus_name, sample in samples.items():
        # The validated analysis first aggregated the initial 2,000 rows to one
        # representative passage per source group, in sorted group-ID order.
        first_2_000 = sample.head(2_000).reset_index(drop=True)
        representatives = []
        for _, indices in first_2_000.groupby("group_id", sort=True).indices.items():
            representatives.append(first_2_000.iloc[int(np.asarray(indices)[0])].to_dict())
        independent = pd.DataFrame(representatives).reset_index(drop=True)
        if len(independent) < 800:
            raise ValueError(f"only {len(independent)} independent source groups are available for {corpus_name}")
        selected = rng.choice(independent.index.to_numpy(), size=800, replace=False)
        balanced[corpus_name] = independent.loc[selected].copy()

    pool_rng = np.random.default_rng(SEED + 17)
    chemnq = balanced["chemnq"]
    chemhotpot = balanced["chemhotpot"]
    selected_nq = pool_rng.choice(chemnq.index.to_numpy(), size=400, replace=False)
    selected_hotpot = pool_rng.choice(chemhotpot.index.to_numpy(), size=400, replace=False)
    final = pd.concat(
        [balanced["chemrxiv"], chemnq.loc[selected_nq], chemhotpot.loc[selected_hotpot]],
        ignore_index=True,
    )
    final["source_class"] = np.where(final["corpus"] == "chemrxiv", "literature", "encyclopedic")
    final["analysis_order"] = np.arange(len(final), dtype=int)
    return final


def assert_committed_sample(reconstructed: pd.DataFrame) -> None:
    columns = ["corpus", "_id", "group_id", "text_sha256", "source_class", "analysis_order"]
    committed = pd.read_csv(DATA_DIR / "analysis_sample.csv", dtype=str)
    expected = reconstructed[columns].copy()
    expected["analysis_order"] = expected["analysis_order"].astype(str)
    if not committed[columns].equals(expected):
        raise AssertionError("the reconstructed sample does not match data/analysis_sample.csv")


def main() -> None:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    geometry_samples: dict[str, pd.DataFrame] = {}

    for offset, (corpus_name, dataset) in enumerate(DATASETS.items()):
        required_files = [
            dataset["corpus_relpath"],
            dataset["queries_relpath"],
            *dataset["qrels_relpaths"],
        ]
        snapshot = Path(
            snapshot_download(
                repo_id=dataset["repo_id"],
                repo_type="dataset",
                revision=dataset["revision"],
                allow_patterns=required_files,
            )
        )
        corpus = prepare_corpus(snapshot / dataset["corpus_relpath"], corpus_name, dataset["group_kind"])
        corpus.to_parquet(TASK_DIR / f"{corpus_name}_corpus.parquet", index=False)

        queries = pd.read_parquet(snapshot / dataset["queries_relpath"]).copy()
        queries["_id"] = queries["_id"].astype(str)
        queries["text"] = queries["text"].fillna("").astype(str)
        queries[["_id", "text"]].to_parquet(TASK_DIR / f"{corpus_name}_queries.parquet", index=False)

        qrels_parts = []
        for relpath in dataset["qrels_relpaths"]:
            part = pd.read_parquet(snapshot / relpath).copy()
            part["split"] = Path(relpath).stem.split("-")[0]
            qrels_parts.append(part)
        qrels = pd.concat(qrels_parts, ignore_index=True)
        qrels["query-id"] = qrels["query-id"].astype(str)
        qrels["corpus-id"] = qrels["corpus-id"].astype(str)
        qrels.to_parquet(TASK_DIR / f"{corpus_name}_qrels.parquet", index=False)

        geometry_samples[corpus_name] = one_passage_per_group(corpus, 5_000, SEED + offset)

    analysis_sample = select_analysis_sample(geometry_samples)
    assert_committed_sample(analysis_sample)
    analysis_sample.to_parquet(TASK_DIR.parent / "analysis_sample.parquet", index=False)
    print("Verified the committed 1,600-passage sample and prepared the three retrieval tasks.")


if __name__ == "__main__":
    main()
