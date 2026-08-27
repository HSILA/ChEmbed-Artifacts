#!/usr/bin/env python3
"""Score the role queries and write every value reported in Section 5.4."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    DATA_DIR,
    EMBEDDING_DIR,
    GENERATED_DIR,
    MODELS,
    MODEL_ORDER,
    PRIMARY_MAX_MEMBERS,
    PRIMARY_MIN_MEMBERS,
    RECALL_K,
    RESULT_DIR,
    SOURCE_DIR,
)

QUERY_BLOCK = 128
FACTOR_XA_ROLE = "EC 3.4.21.6 (coagulation factor Xa) inhibitor"
FACTOR_XA_TEMPLATE = "T3"


def average_precision(ranks: np.ndarray) -> float:
    ranks = np.sort(np.asarray(ranks, dtype=np.float64))
    return float(np.mean(np.arange(1, len(ranks) + 1, dtype=np.float64) / ranks))


def load_vectors(
    model_key: str, part: str, expected_ids: list[str], expected_texts: list[str]
) -> np.ndarray:
    """Load one embedding array after checking everything that can be checked.

    The vectors themselves are not compared against a canonical hash, because
    the same text and model revision produce slightly different floats on
    different platforms. What is checked is the model revision, the ordered
    identifiers, the ordered texts, the row count, and the array against the
    checksum written beside it, which catches a truncated or corrupted file
    without assuming any particular machine.
    """
    path = EMBEDDING_DIR / model_key / f"{part}.npy"
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata["revision"] != MODELS[model_key]["revision"]:
        raise AssertionError(f"model revision mismatch for {model_key}/{part}")
    if metadata["ordered_id_sha256"] != _ordered_hash(expected_ids):
        raise AssertionError(f"identifier alignment mismatch for {model_key}/{part}")
    if metadata["ordered_text_sha256"] != _ordered_hash(expected_texts):
        raise AssertionError(f"text alignment mismatch for {model_key}/{part}")
    if _sha256_file(path) != metadata["embedding_sha256"]:
        raise AssertionError(f"embedding checksum mismatch for {model_key}/{part}")
    vectors = np.load(path)
    if len(vectors) != len(expected_ids):
        raise AssertionError(f"row-count mismatch for {model_key}/{part}")
    return vectors


def _ordered_hash(values: list[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ranks_of(scores: np.ndarray, positions_buffer: np.ndarray, member_indices: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    positions_buffer[order] = np.arange(1, len(scores) + 1, dtype=np.int32)
    return positions_buffer[member_indices]


def member_ranks_for_model(
    model_key: str,
    documents: np.ndarray,
    query_vectors: np.ndarray,
    queries: pd.DataFrame,
    groups: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    buffer = np.empty(len(documents), dtype=np.int32)
    for left in range(0, len(queries), QUERY_BLOCK):
        block = queries.iloc[left : left + QUERY_BLOCK]
        scores_block = np.asarray(query_vectors[block.index.to_numpy()] @ documents.T, dtype=np.float32)
        for local, query in enumerate(block.itertuples(index=False)):
            member_indices = groups[query.parent_chebi_id]
            ranks = ranks_of(scores_block[local], buffer, member_indices)
            rows.append(
                {
                    "model": model_key,
                    "query_id": query.query_id,
                    "parent_chebi_id": query.parent_chebi_id,
                    "template_id": query.template_id,
                    "member_document_index": member_indices,
                    "member_rank": ranks.astype(np.int32),
                }
            )
        print(f"  {model_key}: {min(left + QUERY_BLOCK, len(queries))}/{len(queries)} queries", flush=True)
    return pd.DataFrame(rows).explode(["member_document_index", "member_rank"], ignore_index=True)


def masked_ranks_for_model(
    model_key: str,
    documents: np.ndarray,
    query_vectors: np.ndarray,
    queries: pd.DataFrame,
    groups: dict[str, np.ndarray],
    masked_vectors: np.ndarray,
    masked_lookup: dict[tuple[str, int], int],
) -> pd.DataFrame:
    rows = []
    buffer = np.empty(len(documents), dtype=np.int32)
    for vector_index, query in zip(queries.index.to_numpy(), queries.itertuples(index=False)):
        scores = np.asarray(query_vectors[vector_index] @ documents.T, dtype=np.float32)
        member_indices = groups[query.parent_chebi_id]
        for document_index in member_indices:
            replacement = masked_lookup.get((query.parent_chebi_id, int(document_index)))
            if replacement is not None:
                scores[document_index] = float(query_vectors[vector_index] @ masked_vectors[replacement])
        ranks = ranks_of(scores, buffer, member_indices)
        rows.append(
            {
                "model": model_key,
                "query_id": query.query_id,
                "parent_chebi_id": query.parent_chebi_id,
                "template_id": query.template_id,
                "member_document_index": member_indices,
                "member_rank": ranks.astype(np.int32),
            }
        )
    return pd.DataFrame(rows).explode(["member_document_index", "member_rank"], ignore_index=True)


def per_query_metrics(member_ranks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, group in member_ranks.groupby(
        ["model", "query_id", "parent_chebi_id", "template_id"], sort=True
    ):
        ranks = group["member_rank"].to_numpy(dtype=np.int32)
        rows.append(
            {
                "model": key[0],
                "query_id": key[1],
                "parent_chebi_id": key[2],
                "template_id": key[3],
                "member_count": len(ranks),
                "average_precision": average_precision(ranks),
                "recall_at_10": float(np.mean(ranks <= RECALL_K)),
            }
        )
    return pd.DataFrame(rows)


def per_group_metrics(per_query: pd.DataFrame) -> pd.DataFrame:
    return (
        per_query.groupby(["model", "parent_chebi_id", "member_count"], as_index=False, sort=True)[
            ["average_precision", "recall_at_10"]
        ]
        .mean()
    )


def paired_statistics(per_group: pd.DataFrame, condition: str) -> list[dict]:
    table = per_group.pivot_table(index="parent_chebi_id", columns="model", values="average_precision")
    rows = []
    for model_key in ("vanilla", "progressive"):
        delta = (table[model_key] - table["base"]).dropna()
        n = len(delta)
        test = stats.ttest_rel(table[model_key], table["base"])
        critical = stats.t.ppf(0.975, n - 1)
        error = delta.std(ddof=1) / np.sqrt(n)
        rows.append(
            {
                "condition": condition,
                "comparison": f"{model_key}_minus_base",
                "n_groups": n,
                "groups_improved": int((delta > 0).sum()),
                "groups_declined": int((delta < 0).sum()),
                "mean_ap_gain": round(float(delta.mean()), 3),
                "ci_low": round(float(delta.mean() - critical * error), 3),
                "ci_high": round(float(delta.mean() + critical * error), 3),
                "p_value_two_sided": float(f"{test.pvalue:.3g}"),
            }
        )
    return rows


def summarize(per_group: pd.DataFrame, condition: str) -> list[dict]:
    rows = []
    for model_key in MODEL_ORDER:
        group = per_group[per_group["model"] == model_key]
        rows.append(
            {
                "condition": condition,
                "model": MODELS[model_key]["label"],
                "key": model_key,
                "n_groups": int(group["parent_chebi_id"].nunique()),
                "average_precision": round(float(group["average_precision"].mean()), 3),
                "recall_at_10": round(float(group["recall_at_10"].mean()), 3),
            }
        )
    return rows


def verify_results(expected: dict) -> None:
    """Fail loudly if any manuscript-facing value has drifted.

    Embedding vectors are not bit-reproducible across platforms, so they are
    pinned by the ordered identifier and text hashes checked in `load_vectors`
    rather than by an output hash. The rounded values below are stable to that
    float difference, which was measured at 2e-7 per component.
    """
    problems: list[str] = []

    def compare(label: str, got, want) -> None:
        if got != want:
            problems.append(f"{label}: got {got}, expected {want}")

    summary = pd.read_csv(RESULT_DIR / "masking_summary.csv")
    for condition, block in (
        ("original", "model_summary"),
        ("role_phrase_masked", "masked_model_summary"),
    ):
        for model_key, values in expected[block].items():
            row = summary[(summary["condition"] == condition) & (summary["key"] == model_key)].iloc[0]
            for metric, want in values.items():
                compare(f"{condition}/{model_key}/{metric}", float(row[metric]), want)

    statistics = pd.read_csv(RESULT_DIR / "group_statistics.csv")
    for label, values in expected["group_statistics"].items():
        condition, comparison = label.split("|")
        row = statistics[
            (statistics["condition"] == condition) & (statistics["comparison"] == comparison)
        ].iloc[0]
        for metric, want in values.items():
            got = float(row[metric]) if isinstance(want, float) else int(row[metric])
            compare(f"{label}/{metric}", got, want)
    for label, ceiling in expected["maximum_p_value_two_sided"].items():
        condition, comparison = label.split("|")
        row = statistics[
            (statistics["condition"] == condition) & (statistics["comparison"] == comparison)
        ].iloc[0]
        if float(row["p_value_two_sided"]) >= ceiling:
            problems.append(f"{label}/p_value: {row['p_value_two_sided']} is not below {ceiling}")

    gains = pd.read_csv(RESULT_DIR / "template_gains.csv").set_index("template_id")
    for template_id, want in expected["template_gains"].items():
        compare(f"template {template_id}", float(gains.loc[template_id, "progressive_minus_base"]), want)

    cohorts = pd.read_csv(RESULT_DIR / "sensitivity.csv").set_index("cohort")
    for cohort, values in expected["sensitivity"].items():
        compare(f"{cohort}/n_groups", int(cohorts.loc[cohort, "n_groups"]), values["n_groups"])
        compare(
            f"{cohort}/progressive_minus_base",
            float(cohorts.loc[cohort, "progressive_minus_base"]),
            values["progressive_minus_base"],
        )

    example = pd.read_csv(RESULT_DIR / "factor_xa_ranks.csv")
    wanted = expected["factor_xa"]
    compare("factor_xa/records", len(example), wanted["records"])
    compare("factor_xa/nomic_in_top_ten", int((example["nomic_rank"] <= 10).sum()), wanted["nomic_in_top_ten"])
    compare(
        "factor_xa/progressive_in_top_ten",
        int((example["chembed_progressive_rank"] <= 10).sum()),
        wanted["progressive_in_top_ten"],
    )
    for cid, (nomic, progressive) in wanted["ranks"].items():
        row = example[example["cid"] == int(cid)].iloc[0]
        compare(f"factor_xa/{cid}", [int(row["nomic_rank"]), int(row["chembed_progressive_rank"])], [nomic, progressive])

    if problems:
        raise AssertionError(
            "reported results do not match data/expected.json:\n  " + "\n  ".join(problems)
        )
    print("All reported results match data/expected.json.")


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    corpus = pd.read_parquet(GENERATED_DIR / "corpus.parquet")
    queries = pd.read_parquet(GENERATED_DIR / "queries.parquet").reset_index(drop=True)
    masked = pd.read_parquet(GENERATED_DIR / "masked_documents.parquet")
    membership = pd.read_parquet(SOURCE_DIR / "role_membership.parquet")
    membership["ambiguity_reason"] = membership["ambiguity_reason"].fillna("")
    availability = pd.read_parquet(SOURCE_DIR / "role_availability.parquet")

    document_index = dict(zip(corpus["cid"].astype(int), corpus["document_index"].astype(int)))
    membership["document_index"] = membership["cid"].astype(int).map(document_index)
    if membership["document_index"].isna().any():
        raise AssertionError("a role member has no description in the corpus")
    membership["document_index"] = membership["document_index"].astype(int)

    groups = {
        parent: group.sort_values("cid")["document_index"].to_numpy(dtype=np.int32)
        for parent, group in membership.groupby("parent_chebi_id", sort=True)
    }
    corpus_ids = corpus["cid"].astype(str).tolist()
    corpus_texts = corpus["description"].astype(str).tolist()
    query_ids = queries["query_id"].astype(str).tolist()
    query_texts = queries["query_text"].astype(str).tolist()
    masked_ids = (masked["parent_chebi_id"].astype(str) + "|" + masked["cid"].astype(str)).tolist()
    masked_texts = masked["masked_description"].astype(str).tolist()
    masked_lookup = {
        (parent, int(index)): position
        for position, (parent, index) in enumerate(
            zip(masked["parent_chebi_id"], masked["document_index"].astype(int))
        )
    }

    primary_queries = queries[queries["is_primary"]].copy()
    all_member_ranks = []
    all_masked_ranks = []
    for model_key in MODEL_ORDER:
        documents = load_vectors(model_key, "documents", corpus_ids, corpus_texts)
        query_vectors = load_vectors(model_key, "queries", query_ids, query_texts)
        masked_vectors = load_vectors(model_key, "masked_documents", masked_ids, masked_texts)
        all_member_ranks.append(
            member_ranks_for_model(model_key, documents, query_vectors, queries, groups)
        )
        all_masked_ranks.append(
            masked_ranks_for_model(
                model_key,
                documents,
                query_vectors,
                primary_queries,
                groups,
                masked_vectors,
                masked_lookup,
            )
        )
        del documents, query_vectors, masked_vectors
    member_ranks = pd.concat(all_member_ranks, ignore_index=True)
    masked_ranks = pd.concat(all_masked_ranks, ignore_index=True)

    index_to_cid = dict(zip(corpus["document_index"].astype(int), corpus["cid"].astype(int)))
    member_ranks["cid"] = member_ranks["member_document_index"].astype(int).map(index_to_cid)
    masked_ranks["cid"] = masked_ranks["member_document_index"].astype(int).map(index_to_cid)

    primary = membership[membership["is_primary"]]
    primary_parents = set(primary["parent_chebi_id"])

    # Sensitivity cohort: start from the primary cohort, drop memberships whose
    # PubChem-to-ChEBI link is not one-to-one, then reapply the group-size rule.
    unambiguous = primary[primary["ambiguity_reason"].eq("")]
    unambiguous_sizes = unambiguous.groupby("parent_chebi_id")["cid"].nunique()
    unambiguous_parents = set(
        unambiguous_sizes[unambiguous_sizes.between(PRIMARY_MIN_MEMBERS, PRIMARY_MAX_MEMBERS)].index
    )
    unambiguous_pairs = set(zip(unambiguous["parent_chebi_id"], unambiguous["cid"].astype(int)))
    in_unambiguous = np.array(
        [
            parent in unambiguous_parents and (parent, int(cid)) in unambiguous_pairs
            for parent, cid in zip(member_ranks["parent_chebi_id"], member_ranks["cid"])
        ]
    )

    cohorts = {
        "primary_4_to_30": member_ranks[member_ranks["parent_chebi_id"].isin(primary_parents)],
        "unambiguous_mapping": member_ranks[in_unambiguous],
        "broad_no_upper_size_limit": member_ranks,
    }

    primary_per_query = per_query_metrics(cohorts["primary_4_to_30"])
    primary_per_group = per_group_metrics(primary_per_query)
    masked_per_group = per_group_metrics(per_query_metrics(masked_ranks))

    pd.DataFrame(summarize(primary_per_group, "original")).drop(columns=["condition"]).to_csv(
        RESULT_DIR / "model_summary.csv", index=False
    )
    pd.DataFrame(
        summarize(primary_per_group, "original") + summarize(masked_per_group, "role_phrase_masked")
    ).to_csv(RESULT_DIR / "masking_summary.csv", index=False)
    pd.DataFrame(
        paired_statistics(primary_per_group, "original")
        + paired_statistics(masked_per_group, "role_phrase_masked")
    ).to_csv(RESULT_DIR / "group_statistics.csv", index=False)

    template = (
        primary_per_query.groupby(["template_id", "model"])["average_precision"].mean().unstack()
    )
    pd.DataFrame(
        {
            "template_id": template.index,
            "base_ap": template["base"].round(3).values,
            "vanilla_ap": template["vanilla"].round(3).values,
            "progressive_ap": template["progressive"].round(3).values,
            "progressive_minus_base": (template["progressive"] - template["base"]).round(3).values,
        }
    ).to_csv(RESULT_DIR / "template_gains.csv", index=False)

    sensitivity = []
    for name, frame in cohorts.items():
        group = per_group_metrics(per_query_metrics(frame))
        row = {"cohort": name, "n_groups": int(group["parent_chebi_id"].nunique())}
        for model_key in MODEL_ORDER:
            row[f"{model_key}_ap"] = round(
                float(group.loc[group["model"] == model_key, "average_precision"].mean()), 3
            )
        row["progressive_minus_base"] = round(row["progressive_ap"] - row["base_ap"], 3)
        sensitivity.append(row)
    pd.DataFrame(sensitivity).to_csv(RESULT_DIR / "sensitivity.csv", index=False)

    names = availability.set_index("parent_chebi_id")["role_name"].to_dict()
    rows = []
    for condition, group_frame in (("original", primary_per_group), ("role_phrase_masked", masked_per_group)):
        frame = group_frame.copy()
        frame["condition"] = condition
        frame["role_name"] = frame["parent_chebi_id"].map(names)
        frame["average_precision"] = frame["average_precision"].round(6)
        rows.append(
            frame[["condition", "model", "parent_chebi_id", "role_name", "member_count", "average_precision"]]
        )
    pd.concat(rows, ignore_index=True).sort_values(
        ["condition", "model", "parent_chebi_id"]
    ).to_csv(RESULT_DIR / "per_group_average_precision.csv", index=False)

    structures = pd.read_csv(SOURCE_DIR / "factor_xa_structures.csv")
    parent = availability.loc[availability["role_name"].eq(FACTOR_XA_ROLE), "parent_chebi_id"].iloc[0]
    example = member_ranks[
        member_ranks["parent_chebi_id"].eq(parent)
        & member_ranks["template_id"].eq(FACTOR_XA_TEMPLATE)
        & member_ranks["model"].isin(["base", "progressive"])
    ]
    wide = example.pivot(index="cid", columns="model", values="member_rank").reset_index()
    wide = wide.rename(columns={"base": "nomic_rank", "progressive": "chembed_progressive_rank"})
    wide = structures[["cid", "title"]].merge(wide, on="cid", how="left")
    wide = wide.sort_values("chembed_progressive_rank")
    wide.to_csv(RESULT_DIR / "factor_xa_ranks.csv", index=False)

    print(pd.read_csv(RESULT_DIR / "model_summary.csv").to_string(index=False))
    verify_results(json.loads((DATA_DIR / "expected.json").read_text(encoding="utf-8"))["results"])


if __name__ == "__main__":
    main()
