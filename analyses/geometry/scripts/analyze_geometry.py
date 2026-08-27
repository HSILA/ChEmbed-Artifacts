#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import EMBEDDING_DIR, FIGURE_DIR, GENERATED_DIR, MODELS, RESULT_DIR, SEED


BOOTSTRAPS = 1_000
PERMUTATIONS = 999


def round_values(value):
    if isinstance(value, dict):
        return {key: round_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_values(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 3)
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(np.asarray(values, dtype=float), [0.025, 0.975])
    return float(low), float(high)


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    return interval(values[indices].mean(axis=1))


def classifier(n_components: int, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("pca", PCA(n_components=n_components, svd_solver="randomized", random_state=seed)),
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2_000, solver="lbfgs")),
        ]
    )


def splits(labels: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(labels)), labels))


def predictions(estimator: Pipeline, values: np.ndarray, labels: np.ndarray, folds: list) -> np.ndarray:
    predicted = np.empty_like(labels)
    for train, test in folds:
        predicted[test] = clone(estimator).fit(values[train], labels[train]).predict(values[test])
    return predicted


def probe(
    values: np.ndarray,
    labels: np.ndarray,
    n_components: int,
    seed: int,
    permutations: int = 0,
    confidence_interval: bool = False,
) -> dict:
    estimator = classifier(n_components, seed)
    folds = splits(labels, seed)
    predicted = predictions(estimator, values, labels, folds)
    result = {
        "n": len(labels),
        "n_components": n_components,
        "seed": seed,
        "accuracy": float(accuracy_score(labels, predicted)),
        "chance_accuracy": 0.5,
    }
    if confidence_interval:
        correct = (predicted == labels).astype(float)
        low, high = bootstrap_mean(correct, np.random.default_rng(seed + 91))
        result["accuracy_ci_low"] = low
        result["accuracy_ci_high"] = high
    if permutations:
        with parallel_backend("threading"):
            _, _, p_value = permutation_test_score(
                estimator,
                values,
                labels,
                scoring="accuracy",
                cv=folds,
                n_permutations=permutations,
                n_jobs=max(1, min(8, os.cpu_count() or 1)),
                random_state=seed + 7,
            )
        result["permutation_p_value"] = float(p_value)
        result["n_permutations"] = permutations
    return result


def length_probe(frame: pd.DataFrame, labels: np.ndarray, seed: int) -> dict:
    values = np.column_stack(
        [np.log1p(frame["word_count"].to_numpy()), np.log1p(frame["char_count"].to_numpy())]
    )
    estimator = Pipeline(
        [("scale", StandardScaler()), ("classifier", LogisticRegression(max_iter=2_000, solver="lbfgs"))]
    )
    predicted = predictions(estimator, values, labels, splits(labels, seed))
    return {
        "n": len(labels),
        "seed": seed,
        "accuracy": float(accuracy_score(labels, predicted)),
        "chance_accuracy": 0.5,
    }


def length_matched_indices(frame: pd.DataFrame, seed: int) -> np.ndarray:
    working = frame.copy()
    working["length_bin"] = pd.qcut(np.log1p(working["word_count"]), q=10, labels=False, duplicates="drop")
    rng = np.random.default_rng(seed)
    selected = []
    for _, part in working.groupby("length_bin", sort=True):
        counts = part.groupby("source_class").size()
        if not {"literature", "encyclopedic"}.issubset(counts.index):
            continue
        n = int(counts.min())
        for source_class in ("literature", "encyclopedic"):
            candidates = part.index[part["source_class"] == source_class].to_numpy()
            selected.extend(rng.choice(candidates, n, replace=False).tolist())
    return np.asarray(selected, dtype=int)


def nearest_neighbors(values: np.ndarray, k: int) -> np.ndarray:
    raw = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute", n_jobs=1).fit(values).kneighbors(
        values, return_distance=False
    )
    result = np.empty((len(values), k), dtype=np.int32)
    for index, row in enumerate(raw):
        result[index] = row[row != index][:k]
    return result


def source_knn(values: np.ndarray, labels: np.ndarray) -> dict:
    neighbors = nearest_neighbors(values, 10)
    per_passage = (labels[neighbors] == labels[:, None]).mean(axis=1)
    return {
        "k": 10,
        "same_source_rate": float(per_passage.mean()),
        "random_label_expectation": 0.5,
    }


def mean_pairwise_cosine(values: np.ndarray) -> float:
    total = values.sum(axis=0)
    return float((np.dot(total, total) - len(values)) / (len(values) * (len(values) - 1)))


def cosine_change_bootstrap(base: np.ndarray, adapted: np.ndarray, seed: int) -> tuple[float, np.ndarray]:
    observed = mean_pairwise_cosine(adapted) - mean_pairwise_cosine(base)
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAPS, dtype=float)
    for index in range(BOOTSTRAPS):
        selected = rng.integers(0, len(base), size=len(base))
        samples[index] = mean_pairwise_cosine(adapted[selected]) - mean_pairwise_cosine(base[selected])
    return observed, samples


def basic_interval(observed: float, bootstrap: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return float(2 * observed - high), float(2 * observed - low)


def linear_cka(first: np.ndarray, second: np.ndarray) -> float:
    first_centered = first - first.mean(axis=0)
    second_centered = second - second.mean(axis=0)
    cross = first_centered.T @ second_centered
    numerator = np.linalg.norm(cross, ord="fro") ** 2
    denominator = np.linalg.norm(first_centered.T @ first_centered, ord="fro") * np.linalg.norm(
        second_centered.T @ second_centered, ord="fro"
    )
    return float(numerator / denominator)


def representation_results(frame: pd.DataFrame, arrays: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    contrasts = []
    source_classes = ("literature", "encyclopedic")
    for model_number, model_key in enumerate(("vanilla", "progressive")):
        changes = {}
        for class_number, source_class in enumerate(source_classes):
            selected = frame.index[frame["source_class"] == source_class].to_numpy()
            base = arrays["base"][selected]
            adapted = arrays[model_key][selected]
            base_neighbors = nearest_neighbors(base, 50)
            adapted_neighbors = nearest_neighbors(adapted, 50)
            for k in (10, 50):
                overlap = np.asarray(
                    [len(set(left[:k]).intersection(right[:k])) / k for left, right in zip(base_neighbors, adapted_neighbors)]
                )
                rows.append(
                    {
                        "model": model_key,
                        "source_class": source_class,
                        "metric": f"neighbor_overlap@{k}",
                        "value": float(overlap.mean()),
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "n": len(selected),
                    }
                )

            rows.append(
                {
                    "model": model_key,
                    "source_class": source_class,
                    "metric": "linear_CKA",
                    "value": linear_cka(base, adapted),
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "n": len(selected),
                }
            )
            rows.extend(
                [
                    {
                        "model": model_key,
                        "source_class": source_class,
                        "metric": "base_mean_pairwise_cosine",
                        "value": mean_pairwise_cosine(base),
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "n": len(selected),
                    },
                    {
                        "model": model_key,
                        "source_class": source_class,
                        "metric": "adapted_mean_pairwise_cosine",
                        "value": mean_pairwise_cosine(adapted),
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "n": len(selected),
                    },
                ]
            )
            observed_change, bootstrap_change = cosine_change_bootstrap(
                base, adapted, SEED + 7_000 + 100 * model_number + class_number
            )
            changes[source_class] = (observed_change, bootstrap_change)

        # Report the magnitude used in the ESI: how much greater the cosine
        # decrease is for literature than for the encyclopedic pool.
        observed = changes["encyclopedic"][0] - changes["literature"][0]
        low, high = basic_interval(observed, changes["encyclopedic"][1] - changes["literature"][1])
        contrasts.append(
            {
                "model": model_key,
                "source_class": "literature_minus_encyclopedic",
                "metric": "additional_literature_decrease_in_mean_pairwise_cosine",
                "value": observed,
                "ci_low": low,
                "ci_high": high,
                "n": 800,
            }
        )
    return pd.DataFrame([*rows, *contrasts])


def pairwise_values(values: np.ndarray) -> np.ndarray:
    upper = np.triu_indices(len(values), k=1)
    return (values @ values.T)[upper]


def save_separation_figure(frame: pd.DataFrame, base: np.ndarray) -> None:
    pca = PCA(n_components=2)
    projected = pca.fit_transform(base)
    # PCA axis signs are arbitrary. Fix PC1 so the literature population is on
    # the left, matching the submitted ESI figure.
    if projected[frame["source_class"].to_numpy() == "literature", 0].mean() > 0:
        projected[:, 0] *= -1
    explained = pca.explained_variance_ratio_ * 100
    colors = {"literature": "#6d9fc7", "encyclopedic": "#d99160"}
    labels = {"literature": "Literature paragraphs", "encyclopedic": "Encyclopedic passages"}
    with plt.rc_context({"font.family": "serif", "font.size": 8}):
        fig, axis = plt.subplots(figsize=(3.7, 3.05))
        for source_class in ("literature", "encyclopedic"):
            selected = frame["source_class"].to_numpy() == source_class
            axis.scatter(
                projected[selected, 0],
                projected[selected, 1],
                s=4,
                alpha=0.7,
                color=colors[source_class],
                linewidths=0,
                label=labels[source_class],
            )
        axis.set_xlabel(f"PC1 ({explained[0]:.1f}% of variance)")
        axis.set_ylabel(f"PC2 ({explained[1]:.1f}% of variance)")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, markerscale=2)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "esi_separation.pdf", bbox_inches="tight")
        plt.close(fig)


def save_dispersion_figure(frame: pd.DataFrame, arrays: dict[str, np.ndarray]) -> None:
    colors = {
        ("literature", "base"): "#b7d1e5",
        ("literature", "vanilla"): "#4c82b3",
        ("encyclopedic", "base"): "#f1c9ad",
        ("encyclopedic", "vanilla"): "#d98349",
    }
    titles = {
        "literature": "Literature paragraphs (ChemRxiv)",
        "encyclopedic": "Encyclopedic passages (ChemNQ, ChemHotpotQA)",
    }
    with plt.rc_context({"font.family": "serif", "font.size": 8}):
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
        for axis, source_class in zip(axes, ("literature", "encyclopedic")):
            selected = frame.index[frame["source_class"] == source_class].to_numpy()
            for model_key, label in (("base", "Base model"), ("vanilla", r"ChEmbed$_{vanilla}$")):
                values = pairwise_values(arrays[model_key][selected])
                weights = np.ones_like(values) / len(values)
                axis.hist(
                    values,
                    bins=100,
                    range=(-0.4, 1.1),
                    weights=weights,
                    color=colors[(source_class, model_key)],
                    edgecolor=colors[(source_class, model_key)],
                    linewidth=0.25,
                    alpha=0.85,
                    label=label,
                )
                axis.axvline(values.mean(), color=colors[(source_class, model_key)], linestyle=":", linewidth=0.8)
            axis.set_title(titles[source_class], fontsize=8)
            axis.set_xlim(-0.4, 1.1)
            axis.set_xlabel("Similarity between two passages")
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.tick_params(axis="y", left=False, labelleft=False)
        axes[0].set_ylabel("Share of passage pairs")
        axes[0].legend(frameon=False, loc="upper left")
        fig.tight_layout(w_pad=0.8)
        fig.savefig(FIGURE_DIR / "esi_dispersion.pdf", bbox_inches="tight")
        plt.close(fig)


def load_inputs() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    frame = pd.read_parquet(GENERATED_DIR / "analysis_sample.parquet")
    expected_ids = (frame["corpus"].astype(str) + ":" + frame["_id"].astype(str)).tolist()
    expected_hashes = frame["text_sha256"].astype(str).tolist()
    arrays = {}
    for model_key in MODELS:
        path = EMBEDDING_DIR / model_key / "geometry.npy"
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if metadata["ids"] != expected_ids or metadata["text_hashes"] != expected_hashes:
            raise AssertionError(f"sample alignment mismatch for {model_key}")
        if metadata["prompt"] != "search_document: ":
            raise AssertionError(f"prompt mismatch for {model_key}")
        if sha256_file(path) != metadata["embedding_sha256"]:
            raise AssertionError(f"embedding checksum mismatch for {model_key}")
        vectors = np.load(path).astype(np.float64)
        arrays[model_key] = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return frame, arrays


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    frame, arrays = load_inputs()
    labels = (frame["source_class"] == "encyclopedic").astype(int).to_numpy()

    primary = probe(arrays["base"], labels, 64, SEED, PERMUTATIONS, confidence_interval=True)
    length_only = length_probe(frame, labels, SEED)
    matched = length_matched_indices(frame, SEED + 1)
    matched_frame = frame.loc[matched].reset_index(drop=True)
    matched_labels = (matched_frame["source_class"] == "encyclopedic").astype(int).to_numpy()
    matched_embedding = probe(arrays["base"][matched], matched_labels, 64, SEED + 1)
    matched_length = length_probe(matched_frame, matched_labels, SEED + 1)
    sensitivity = [
        probe(arrays["base"], labels, components, seed)
        for components in (32, 64, 128)
        for seed in (SEED, 2027, 8675309)
    ]
    separation = {
        "sample": {"n": len(frame), "literature": 800, "chemnq": 400, "chemhotpot": 400, "seed": SEED},
        "embedding_probe": primary,
        "length_only_probe": length_only,
        "length_matching": {"n": len(matched), "method": "matching within deciles of log word count"},
        "length_matched_embedding_probe": matched_embedding,
        "length_matched_length_only_probe": matched_length,
        "probe_sensitivity": sensitivity,
        "same_source_knn": source_knn(arrays["base"], labels),
    }
    rounded_separation = round_values(separation)
    (RESULT_DIR / "separation.json").write_text(json.dumps(rounded_separation, indent=2), encoding="utf-8")
    representation_results(frame, arrays).round(3).to_csv(RESULT_DIR / "representation_change.csv", index=False)
    save_separation_figure(frame, arrays["base"])
    save_dispersion_figure(frame, arrays)
    print(json.dumps({"embedding_probe": rounded_separation["embedding_probe"], "same_source_knn": rounded_separation["same_source_knn"]}, indent=2))


if __name__ == "__main__":
    main()
