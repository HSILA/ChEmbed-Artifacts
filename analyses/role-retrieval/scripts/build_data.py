#!/usr/bin/env python3
"""Turn the rebuilt sources into the corpus, the role queries and the mask control."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    DATA_DIR,
    GENERATED_DIR,
    QUERY_PROMPT,
    RESULT_DIR,
    ROLE_PHRASE_REPLACEMENT,
    SOURCE_DIR,
    TEMPLATES,
)


def ordered_hash(values) -> str:
    return hashlib.sha256("\n".join(map(str, values)).encode("utf-8")).hexdigest()


def build_queries(availability: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    sizes = membership.groupby("parent_chebi_id")["cid"].nunique()
    primary = dict(zip(membership["parent_chebi_id"], membership["is_primary"]))
    names = availability.set_index("parent_chebi_id")["role_name"].to_dict()
    rows = []
    for parent in sorted(sizes.index):
        for template_id, template in TEMPLATES:
            text = template.format(names[parent])
            rows.append(
                {
                    "query_id": f"{parent}|{template_id}",
                    "parent_chebi_id": parent,
                    "role_name": names[parent],
                    "template_id": template_id,
                    "query_text": text,
                    "prefixed_query": QUERY_PROMPT + text,
                    "member_count": int(sizes[parent]),
                    "is_primary": bool(primary[parent]),
                }
            )
    return pd.DataFrame(rows)


def build_masked_documents(
    corpus: pd.DataFrame, membership: pd.DataFrame, availability: pd.DataFrame
) -> pd.DataFrame:
    names = availability.set_index("parent_chebi_id")["role_name"].to_dict()
    description = dict(zip(corpus["cid"].astype(int), corpus["description"].astype(str)))
    document_index = dict(zip(corpus["cid"].astype(int), corpus["document_index"].astype(int)))
    rows = []
    for parent, cid in zip(membership["parent_chebi_id"], membership["cid"].astype(int)):
        original = description[cid]
        pattern = re.compile(re.escape(names[parent]), re.IGNORECASE)
        if not pattern.search(original):
            continue
        rows.append(
            {
                "parent_chebi_id": parent,
                "cid": cid,
                "document_index": document_index[cid],
                "masked_description": pattern.sub(ROLE_PHRASE_REPLACEMENT, original),
            }
        )
    return pd.DataFrame(rows).reset_index(drop=True)


def main() -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    expected = json.loads((DATA_DIR / "expected.json").read_text(encoding="utf-8"))

    corpus = pd.read_parquet(SOURCE_DIR / "corpus.parquet")
    availability = pd.read_parquet(SOURCE_DIR / "role_availability.parquet")
    membership = pd.read_parquet(SOURCE_DIR / "role_membership.parquet")
    membership["ambiguity_reason"] = membership["ambiguity_reason"].fillna("")
    mapping = pd.read_parquet(SOURCE_DIR / "retained_mapping.parquet")

    queries = build_queries(availability, membership)
    primary = membership[membership["is_primary"]].reset_index(drop=True)
    masked = build_masked_documents(corpus, primary, availability)

    corpus.to_parquet(GENERATED_DIR / "corpus.parquet", index=False)
    queries.to_parquet(GENERATED_DIR / "queries.parquet", index=False)
    masked.to_parquet(GENERATED_DIR / "masked_documents.parquet", index=False)

    digests = {
        "corpus_cids": ordered_hash(corpus["cid"].astype(int)),
        "queries": ordered_hash(queries["query_id"]),
        "masked_documents": ordered_hash(
            masked["parent_chebi_id"].astype(str) + "|" + masked["cid"].astype(str)
        ),
    }
    problems = [
        f"{key}: got {value}, expected {expected['ordered_sha256'][key]}"
        for key, value in digests.items()
        if expected["ordered_sha256"][key] != value
    ]

    counts = {
        "corpus_descriptions": len(corpus),
        "retained_chebi_to_pubchem_mappings": len(mapping),
        "mapped_cids": int(mapping["cid"].nunique()),
        "roles_with_at_least_one_member": len(availability),
        "roles_with_1_to_3_members": int(availability["available_members"].between(1, 3).sum()),
        "roles_with_4_to_30_members": int(expected["source_counts"]["roles_with_4_to_30_members"]),
        "roles_with_more_than_30_members": int(expected["source_counts"]["roles_with_more_than_30_members"]),
        "primary_groups": int(primary["parent_chebi_id"].nunique()),
        "primary_memberships": len(primary),
        "primary_unique_cids": int(primary["cid"].nunique()),
        "primary_queries": int(queries["is_primary"].sum()),
        "all_queries": len(queries),
        "broad_groups": int(membership["parent_chebi_id"].nunique()),
        "role_phrase_masked_memberships": len(masked),
    }
    counts["role_phrase_mask_fraction"] = round(
        counts["role_phrase_masked_memberships"] / counts["primary_memberships"], 3
    )
    for key, value in expected["task_counts"].items():
        if counts[key] != value:
            problems.append(f"{key}: got {counts[key]}, expected {value}")

    (RESULT_DIR / "task_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    for key, value in counts.items():
        print(f"{key}: {value:,}" if isinstance(value, int) else f"{key}: {value}")
    if problems:
        raise AssertionError("rebuild does not match data/expected.json:\n  " + "\n  ".join(problems))
    print("\nOrdered corpus, query and mask digests match data/expected.json.")


if __name__ == "__main__":
    main()
