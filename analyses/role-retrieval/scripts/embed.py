#!/usr/bin/env python3
"""Encode the corpus, the masked control documents and the role queries."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    DOCUMENT_PROMPT,
    EMBEDDING_DIR,
    GENERATED_DIR,
    MAX_SEQUENCE_LENGTH,
    MODELS,
    MODEL_ORDER,
    QUERY_PROMPT,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_hash(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def load_model(model_key: str, device: str) -> SentenceTransformer:
    snapshot = snapshot_download(
        repo_id=MODELS[model_key]["repo_id"],
        repo_type="model",
        revision=MODELS[model_key]["revision"],
    )
    model = SentenceTransformer(snapshot, device=device, trust_remote_code=True)
    model.max_seq_length = MAX_SEQUENCE_LENGTH
    return model


def encode(model: SentenceTransformer, texts: list[str], batch_size: int) -> np.ndarray:
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    if not np.isfinite(vectors).all():
        raise ValueError("non-finite embedding detected")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=2e-4):
        raise ValueError("embeddings are not L2-normalized")
    return vectors


def save(path: Path, vectors: np.ndarray, ids: list[str], texts: list[str], metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    sidecar = {
        **metadata,
        "shape": list(vectors.shape),
        "dtype": str(vectors.dtype),
        "ordered_id_sha256": ordered_hash(ids),
        "ordered_text_sha256": ordered_hash(texts),
        "embedding_sha256": sha256_file(path),
        "rows": len(ids),
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")


def parts() -> dict[str, tuple[list[str], list[str], str]]:
    corpus = pd.read_parquet(GENERATED_DIR / "corpus.parquet")
    masked = pd.read_parquet(GENERATED_DIR / "masked_documents.parquet")
    queries = pd.read_parquet(GENERATED_DIR / "queries.parquet")
    return {
        "documents": (
            corpus["description"].astype(str).tolist(),
            corpus["cid"].astype(str).tolist(),
            DOCUMENT_PROMPT,
        ),
        "masked_documents": (
            masked["masked_description"].astype(str).tolist(),
            (masked["parent_chebi_id"].astype(str) + "|" + masked["cid"].astype(str)).tolist(),
            DOCUMENT_PROMPT,
        ),
        "queries": (
            queries["query_text"].astype(str).tolist(),
            queries["query_id"].astype(str).tolist(),
            QUERY_PROMPT,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate embeddings for the role-retrieval analysis.")
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--part", choices=["documents", "masked_documents", "queries", "all"], default="all")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    parser.add_argument("--batch-size", type=int, default=16)
    arguments = parser.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(max(1, min(10, os.cpu_count() or 1)))
    selected_parts = list(parts()) if arguments.part == "all" else [arguments.part]
    payload = parts()
    selected_models = list(MODEL_ORDER) if arguments.model == "all" else [arguments.model]

    for model_key in selected_models:
        model = load_model(model_key, arguments.device)
        for part in selected_parts:
            texts, ids, prompt = payload[part]
            vectors = encode(model, [prompt + text for text in texts], arguments.batch_size)
            save(
                EMBEDDING_DIR / model_key / f"{part}.npy",
                vectors,
                ids,
                texts,
                {
                    "model": model_key,
                    "repo_id": MODELS[model_key]["repo_id"],
                    "revision": MODELS[model_key]["revision"],
                    "part": part,
                    "prompt": prompt,
                    "device": arguments.device,
                },
            )
            print(f"Completed {model_key}/{part}: {vectors.shape}")
        del model
        gc.collect()


if __name__ == "__main__":
    main()
