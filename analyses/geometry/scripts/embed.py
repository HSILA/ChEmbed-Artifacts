#!/usr/bin/env python3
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
from config import DOCUMENT_PROMPT, EMBEDDING_DIR, GENERATED_DIR, MODELS, QUERY_PROMPT, TASK_DIR


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_hash(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def load_model(model_key: str) -> SentenceTransformer:
    model_config = MODELS[model_key]
    snapshot = snapshot_download(
        repo_id=model_config["repo_id"],
        repo_type="model",
        revision=model_config["revision"],
    )
    model = SentenceTransformer(snapshot, device="cpu", trust_remote_code=True)
    model.max_seq_length = 2048
    if str(model.device) != "cpu":
        raise RuntimeError(f"expected CPU inference, found {model.device}")
    return model


def encode(model: SentenceTransformer, texts: list[str], prefix: str, batch_size: int) -> np.ndarray:
    vectors = model.encode(
        [prefix + text for text in texts],
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        device="cpu",
    ).astype(np.float32)
    if not np.isfinite(vectors).all():
        raise ValueError("non-finite embedding detected")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=2e-4):
        raise ValueError("embeddings are not L2-normalized")
    return vectors


def save_vectors(path: Path, vectors: np.ndarray, ids: list[str], text_hashes: list[str], metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    sidecar = {
        **metadata,
        "shape": list(vectors.shape),
        "dtype": str(vectors.dtype),
        "ordered_id_sha256": ordered_hash(ids),
        "ordered_text_sha256": ordered_hash(text_hashes),
        "embedding_sha256": sha256_file(path),
        "ids": ids,
        "text_hashes": text_hashes,
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")


def embed_geometry(model_key: str, model: SentenceTransformer, batch_size: int) -> None:
    sample = pd.read_parquet(GENERATED_DIR / "analysis_sample.parquet")
    texts = sample["embedding_text"].astype(str).tolist()
    save_vectors(
        EMBEDDING_DIR / model_key / "geometry.npy",
        encode(model, texts, DOCUMENT_PROMPT, batch_size),
        (sample["corpus"].astype(str) + ":" + sample["_id"].astype(str)).tolist(),
        sample["text_sha256"].astype(str).tolist(),
        {
            "model": model_key,
            "repo_id": MODELS[model_key]["repo_id"],
            "revision": MODELS[model_key]["revision"],
            "prompt": DOCUMENT_PROMPT,
        },
    )


def embed_retrieval(model_key: str, model: SentenceTransformer, batch_size: int) -> None:
    for corpus_name in ("chemnq", "chemhotpot"):
        for role, text_column, prompt in (
            ("corpus", "embedding_text", DOCUMENT_PROMPT),
            ("queries", "text", QUERY_PROMPT),
        ):
            frame = pd.read_parquet(TASK_DIR / f"{corpus_name}_{role}.parquet")
            texts = frame[text_column].astype(str).tolist()
            save_vectors(
                EMBEDDING_DIR / model_key / "retrieval" / f"{corpus_name}_{role}.npy",
                encode(model, texts, prompt, batch_size),
                frame["_id"].astype(str).tolist(),
                [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts],
                {
                    "model": model_key,
                    "repo_id": MODELS[model_key]["repo_id"],
                    "revision": MODELS[model_key]["revision"],
                    "corpus": corpus_name,
                    "role": role,
                    "prompt": prompt,
                },
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate embeddings for the geometry analysis and its ESI.")
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--mode", choices=["geometry", "retrieval", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(max(1, min(10, os.cpu_count() or 1)))
    selected_models = list(MODELS) if args.model == "all" else [args.model]
    for model_key in selected_models:
        model = load_model(model_key)
        if args.mode in ("geometry", "all"):
            embed_geometry(model_key, model, args.batch_size)
        if args.mode in ("retrieval", "all"):
            embed_retrieval(model_key, model, args.batch_size)
        print(f"Completed {model_key}.")
        del model
        gc.collect()


if __name__ == "__main__":
    main()
