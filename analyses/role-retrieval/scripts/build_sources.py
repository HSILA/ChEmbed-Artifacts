#!/usr/bin/env python3
"""Rebuild every derived input of the role-retrieval analysis from its sources.

Two sources, both pinned. PubChem comes from a Hugging Face dataset revision.
ChEBI comes from the EBI file server, and every file is checked against the
SHA-256 of the copy used for the manuscript, so a newer release fails loudly
instead of quietly changing the numbers.

This step produces the ChEBI-to-PubChem crosswalk, the retrieval corpus
selection, the role cohorts and the worked-example structures. Nothing it
writes is committed; `data/expected.json` records what it must produce.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    CHEBI,
    COMPOUNDS,
    DATA_DIR,
    DESCRIPTIONS,
    GENERATED_DIR,
    PRIMARY_MAX_MEMBERS,
    PRIMARY_MIN_MEMBERS,
    SOURCE_DIR,
    TRAINING_DESCRIPTIONS,
    WORD_COUNT_MAX,
    WORD_COUNT_MIN,
)

FACTOR_XA_ROLE = "EC 3.4.21.6 (coagulation factor Xa) inhibitor"
PROPERTY_PATTERN = re.compile(r'^property_value:\s+(\S+)\s+"((?:[^"\\]|\\.)*)"')
CHEBI_URL_PATTERN = re.compile(r"chebiId=(CHEBI:\d+)")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalized(value: object) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value))).strip()


def clean_name(value: object) -> str:
    import html

    text = re.sub(r"<[^>]+>", "", html.unescape(str(value)))
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise ValueError(f"empty ChEBI role name: {value!r}")
    return text


# --------------------------------------------------------------------------- ChEBI


def _verify(root: Path) -> list[str]:
    """Return the files under `root` that are missing or have the wrong hash."""
    problems = []
    for relpath, expected in CHEBI["files"].items():
        path = root / relpath
        if not path.exists():
            problems.append(f"{relpath}: missing")
        elif sha256_file(path) != expected:
            problems.append(f"{relpath}: sha256 {sha256_file(path)}, expected {expected}")
    return problems


def _fetch(source: dict, root: Path) -> None:
    for relpath in CHEBI["files"]:
        target = root / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        if source["kind"] == "huggingface":
            downloaded = hf_hub_download(
                source["repo_id"], relpath, repo_type="dataset", revision=source["revision"]
            )
            target.write_bytes(Path(downloaded).read_bytes())
        else:
            url = f"{source['base']}/{relpath}"
            print(f"  downloading {url}")
            urllib.request.urlretrieve(url, target)


def chebi_directory(local: Path | None) -> Path:
    """Fetch the pinned ChEBI release into this folder and verify every file.

    `local` is an escape hatch for an offline copy. The default keeps everything
    inside `generated/chebi/`, so the package needs nothing from outside it.
    """
    if local is not None:
        problems = _verify(local)
        if problems:
            raise AssertionError(f"{local} is not ChEBI release {CHEBI['release']}:\n  " + "\n  ".join(problems))
        return local

    root = GENERATED_DIR / "chebi" / f"release_{CHEBI['release']}"
    root.mkdir(parents=True, exist_ok=True)
    if not _verify(root):
        return root

    attempts = []
    for source in CHEBI["sources"]:
        if source["kind"] == "huggingface" and not source.get("repo_id"):
            continue
        label = source.get("repo_id") or source.get("base")
        print(f"Trying ChEBI source: {label}")
        try:
            _fetch(source, root)
        except Exception as error:  # noqa: BLE001 - report and try the next source
            attempts.append(f"{label}: {type(error).__name__}: {error}")
            continue
        problems = _verify(root)
        if not problems:
            return root
        attempts.append(f"{label}: wrong release\n      " + "\n      ".join(problems))

    raise AssertionError(
        f"could not obtain ChEBI release {CHEBI['release']}.\n  "
        + "\n  ".join(attempts)
        + "\n\nThe EBI ontology path serves whichever release is current, so it stops"
        "\nmatching once ChEBI publishes a newer one. Mirror the four files listed in"
        "\nconfig.CHEBI to a pinned dataset and fill in the huggingface source there."
    )


def parse_ontology(path: Path) -> pd.DataFrame:
    """Read the InChI string and the obsolete flag of every CHEBI term."""
    rows: list[dict] = []
    current: dict | None = None

    def flush() -> None:
        nonlocal current
        if current and current.get("chebi_id", "").startswith("CHEBI:"):
            rows.append(current)
        current = None

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line == "[Term]":
                flush()
                current = {"inchi": None, "is_obsolete": False}
                continue
            if current is None or not line:
                continue
            if line.startswith("id: "):
                current["chebi_id"] = line[4:].strip()
            elif line.startswith("is_obsolete: "):
                current["is_obsolete"] = line[13:].strip().lower() == "true"
            elif line.startswith("property_value: "):
                match = PROPERTY_PATTERN.match(line)
                if match and match.group(1) == "chemrof:inchi_string":
                    current["inchi"] = match.group(2).replace('\\"', '"').replace("\\\\", "\\")
    flush()
    return pd.DataFrame(rows)


def chebi_tables(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (terms, has_role edges)."""
    compounds = pd.read_csv(
        root / "flat_files" / "compounds.tsv.gz",
        sep="\t",
        compression="gzip",
        dtype=str,
        keep_default_na=False,
    )
    compounds["chebi_id"] = "CHEBI:" + compounds["id"].astype(str)
    terms = compounds[["chebi_id", "name", "stars"]].copy()
    terms["stars"] = pd.to_numeric(terms["stars"], errors="coerce").fillna(0).astype(int)
    terms = terms.merge(parse_ontology(root / "ontology" / "chebi.obo.gz"), on="chebi_id", how="left")
    terms["is_obsolete"] = terms["is_obsolete"].astype("boolean").fillna(False).astype(bool)
    terms["inchi"] = terms["inchi"].fillna("").astype(str)
    terms = terms.sort_values("chebi_id").reset_index(drop=True)

    relation_types = pd.read_csv(
        root / "flat_files" / "relation_type.tsv.gz", sep="\t", compression="gzip", dtype=str
    ).rename(columns={"code": "relation_code", "id": "relation_type_id"})
    edges = pd.read_csv(root / "flat_files" / "relation.tsv.gz", sep="\t", compression="gzip", dtype=str)
    edges["subject_chebi_id"] = "CHEBI:" + edges["init_id"].astype(str)
    edges["object_chebi_id"] = "CHEBI:" + edges["final_id"].astype(str)
    edges = edges.merge(
        relation_types[["relation_type_id", "relation_code"]], on="relation_type_id", how="left"
    )
    has_role = edges.loc[
        edges["relation_code"].eq("has_role"), ["subject_chebi_id", "object_chebi_id"]
    ].drop_duplicates()
    return terms, has_role


# --------------------------------------------------------------------------- PubChem


def pinned(source: dict, relpath: str) -> str:
    return hf_hub_download(
        source["repo_id"], relpath, repo_type="dataset", revision=source["revision"]
    )


def load_descriptions() -> pd.DataFrame:
    raw = pd.read_parquet(pinned(DESCRIPTIONS, DESCRIPTIONS["relpath"]))
    raw["CID"] = pd.to_numeric(raw["CID"], errors="coerce")
    raw = raw[raw["CID"].notna()].copy()
    raw["CID"] = raw["CID"].astype(int)
    raw["Description"] = raw["Description"].fillna("").astype(str)
    if len(raw) != DESCRIPTIONS["expected_rows"]:
        raise AssertionError(f"description-row count mismatch: {len(raw)}")
    if raw["CID"].nunique() != DESCRIPTIONS["expected_unique_cids"]:
        raise AssertionError(f"unique-CID count mismatch: {raw['CID'].nunique()}")
    raw["text_sha256"] = [text_hash(value) for value in raw["Description"]]
    raw["word_count"] = [len(normalized(value).split()) for value in raw["Description"]]
    raw["is_chebi_source"] = raw["SourceName"].fillna("").astype(str).str.contains("chebi", case=False)
    raw["eligible_text"] = raw["word_count"].between(WORD_COUNT_MIN, WORD_COUNT_MAX) & raw[
        "Description"
    ].str.strip().ne("")
    return raw


def training_hashes() -> set[str]:
    frame = pd.read_parquet(
        pinned(TRAINING_DESCRIPTIONS, TRAINING_DESCRIPTIONS["relpath"]), columns=["Description"]
    )
    return set(Counter(text_hash(str(value)) for value in frame["Description"].fillna("")))


def select_corpus(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep one description per compound.

    When a compound has several eligible descriptions the tie is broken first on
    whether that exact text carries a generated query in the training pair set,
    then on ChEBI provenance, length, reference number and text hash. The first
    key is why the pinned training pair set has to be read here: without it the
    choice differs for 56 compounds and the corpus loses one.
    """
    raw = raw.copy()
    raw["in_training_pairs"] = raw["text_sha256"].isin(training_hashes())
    eligible = raw[raw["eligible_text"]]
    ordered = eligible.sort_values(
        ["CID", "in_training_pairs", "is_chebi_source", "word_count", "ReferenceNumber", "text_sha256"],
        ascending=[True, False, False, False, True, True],
    )
    corpus = (
        ordered.drop_duplicates("CID", keep="first")
        .drop_duplicates("text_sha256", keep="first")
        .sort_values("CID")
        .reset_index(drop=True)
    )
    corpus["document_index"] = np.arange(len(corpus), dtype=int)
    return corpus.rename(columns={"CID": "cid", "Description": "description", "Title": "title"})[
        ["document_index", "cid", "title", "description", "ReferenceNumber", "word_count", "text_sha256"]
    ].rename(columns={"ReferenceNumber": "reference_number"})


def load_entities(cids: set[int]) -> pd.DataFrame:
    """Structures of the length-eligible compounds only.

    The InChI join is restricted to compounds that could enter the corpus. A
    wider join would add ChEBI links to compounds with no usable description and
    change the ambiguity counts.
    """
    parts = []
    for relpath in COMPOUNDS["relpaths"]:
        frame = pd.read_parquet(pinned(COMPOUNDS, relpath), columns=["CID", "InChI"])
        frame["CID"] = pd.to_numeric(frame["CID"], errors="coerce")
        parts.append(frame[frame["CID"].isin(cids)])
    entities = pd.concat(parts, ignore_index=True).drop_duplicates("CID")
    entities["CID"] = entities["CID"].astype(int)
    entities["InChI"] = entities["InChI"].fillna("").astype(str)
    return entities.sort_values("CID").reset_index(drop=True)


# --------------------------------------------------------------------------- joins


def build_crosswalk(raw: pd.DataFrame, entities: pd.DataFrame, terms: pd.DataFrame) -> pd.DataFrame:
    urls = raw["URL"].fillna("").astype(str).str.extract(CHEBI_URL_PATTERN, expand=False)
    explicit = pd.DataFrame({"CID": raw["CID"], "chebi_id": urls})
    explicit = explicit[explicit["chebi_id"].notna()].drop_duplicates()
    rows = [
        {"chebi_id": chebi, "CID": int(cid), "join_method": "explicit_chebi_url"}
        for cid, chebi in zip(explicit["CID"], explicit["chebi_id"])
    ]
    seen = {(row["chebi_id"], row["CID"]) for row in rows}
    matched = entities[entities["InChI"].str.startswith("InChI=")].merge(
        terms.loc[terms["inchi"].str.startswith("InChI="), ["chebi_id", "inchi"]],
        left_on="InChI",
        right_on="inchi",
        how="inner",
    )
    rows.extend(
        {"chebi_id": str(row.chebi_id), "CID": int(row.CID), "join_method": "exact_inchi"}
        for row in matched.itertuples(index=False)
        if (str(row.chebi_id), int(row.CID)) not in seen
    )
    crosswalk = (
        pd.DataFrame(rows)
        .drop_duplicates(["chebi_id", "CID", "join_method"])
        .sort_values(["chebi_id", "CID", "join_method"])
        .reset_index(drop=True)
    )
    per_chebi = crosswalk.groupby("chebi_id")["CID"].nunique().rename("cid_match_count")
    per_cid = crosswalk.groupby("CID")["chebi_id"].nunique().rename("chebi_match_count")
    crosswalk = crosswalk.join(per_chebi, on="chebi_id").join(per_cid, on="CID")
    crosswalk["ambiguity_reason"] = np.where(
        crosswalk["cid_match_count"].gt(1),
        "multiple_CIDs_for_ChEBI",
        np.where(crosswalk["chebi_match_count"].gt(1), "multiple_ChEBI_for_CID", ""),
    )
    return crosswalk


def retained_mapping(crosswalk: pd.DataFrame, terms: pd.DataFrame, corpus: pd.DataFrame) -> pd.DataFrame:
    """One CID per ChEBI entity, chosen after dropping CIDs with no usable text.

    Filtering first stops a ChEBI record being lost when its globally preferred
    CID has no retained description but another mapped CID does.
    """
    usable = set(corpus["cid"].astype(int))
    mapped = crosswalk[crosswalk["CID"].isin(usable)].merge(
        terms[["chebi_id", "is_obsolete", "stars"]], on="chebi_id", how="left"
    )
    mapped["stars"] = pd.to_numeric(mapped["stars"], errors="coerce").fillna(0)
    mapped["is_obsolete"] = mapped["is_obsolete"].astype("boolean").fillna(False).astype(bool)
    return (
        mapped.sort_values(
            ["chebi_id", "is_obsolete", "stars", "CID"], ascending=[True, True, False, True]
        )
        .drop_duplicates("chebi_id")
        .reset_index(drop=True)
        .rename(columns={"CID": "cid"})[["chebi_id", "cid", "ambiguity_reason"]]
    )


def role_tables(
    corpus: pd.DataFrame, mapping: pd.DataFrame, has_role: pd.DataFrame, terms: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    usable = set(corpus["cid"].astype(int))
    role = has_role.merge(
        mapping, left_on="subject_chebi_id", right_on="chebi_id", how="inner"
    )
    role = role[role["cid"].isin(usable)].copy()
    role["cid"] = role["cid"].astype(int)
    role = role.drop_duplicates(["object_chebi_id", "cid"])
    role = role.rename(columns={"object_chebi_id": "parent_chebi_id"})

    names = terms.set_index("chebi_id")["name"].to_dict()
    counts = role.groupby("parent_chebi_id")["cid"].nunique()
    availability = pd.DataFrame(
        {
            "parent_chebi_id": counts.index,
            "role_name": [clean_name(names[parent]) for parent in counts.index],
            "available_members": counts.to_numpy(),
        }
    ).sort_values("parent_chebi_id").reset_index(drop=True)

    keep = set(counts[counts >= PRIMARY_MIN_MEMBERS].index)
    membership = role[role["parent_chebi_id"].isin(keep)].copy()
    membership["is_primary"] = membership["parent_chebi_id"].map(
        lambda parent: PRIMARY_MIN_MEMBERS <= int(counts[parent]) <= PRIMARY_MAX_MEMBERS
    )
    membership["ambiguity_reason"] = membership["ambiguity_reason"].fillna("")
    membership = membership.sort_values(["parent_chebi_id", "cid"]).reset_index(drop=True)
    return availability, membership[["parent_chebi_id", "cid", "ambiguity_reason", "is_primary"]]


def factor_xa_structures(availability: pd.DataFrame, membership: pd.DataFrame, corpus: pd.DataFrame) -> pd.DataFrame:
    parent = availability.loc[availability["role_name"].eq(FACTOR_XA_ROLE), "parent_chebi_id"]
    if parent.empty:
        raise AssertionError("the worked-example role is missing from the cohort")
    members = membership.loc[membership["parent_chebi_id"].eq(parent.iloc[0]), "cid"].astype(int)
    frames = [
        pd.read_parquet(pinned(COMPOUNDS, relpath), columns=["CID", "Title", "MolecularFormula", "SMILES"])
        for relpath in COMPOUNDS["relpaths"]
    ]
    entities = pd.concat(frames, ignore_index=True)
    selected = entities[entities["CID"].astype(int).isin(set(members))].copy()
    titles = dict(zip(corpus["cid"].astype(int), corpus["title"].astype(str)))
    selected["title"] = selected["CID"].astype(int).map(titles).fillna(selected["Title"])
    selected = selected.rename(
        columns={"CID": "cid", "MolecularFormula": "molecular_formula", "SMILES": "smiles"}
    )
    return selected[["cid", "title", "molecular_formula", "smiles"]].sort_values("cid").reset_index(drop=True)


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chebi-dir",
        type=Path,
        default=None,
        help="directory holding an archived ChEBI release instead of downloading it",
    )
    arguments = parser.parse_args()

    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    root = chebi_directory(arguments.chebi_dir)
    print(f"ChEBI release {CHEBI['release']} verified at {root}")

    terms, has_role = chebi_tables(root)
    raw = load_descriptions()
    corpus = select_corpus(raw)
    eligible_cids = set(raw.loc[raw["eligible_text"], "CID"].astype(int))
    print(f"length-eligible compounds: {len(eligible_cids):,}")
    entities = load_entities(eligible_cids)
    crosswalk = build_crosswalk(raw, entities, terms)
    mapping = retained_mapping(crosswalk, terms, corpus)
    availability, membership = role_tables(corpus, mapping, has_role, terms)
    structures = factor_xa_structures(availability, membership, corpus)

    corpus.to_parquet(SOURCE_DIR / "corpus.parquet", index=False)
    mapping.to_parquet(SOURCE_DIR / "retained_mapping.parquet", index=False)
    availability.to_parquet(SOURCE_DIR / "role_availability.parquet", index=False)
    membership.to_parquet(SOURCE_DIR / "role_membership.parquet", index=False)
    structures.to_csv(SOURCE_DIR / "factor_xa_structures.csv", index=False)

    primary = membership[membership["is_primary"]]
    counts = {
        "explicit_chebi_url_links": int((crosswalk["join_method"] == "explicit_chebi_url").sum()),
        "exact_inchi_links": int((crosswalk["join_method"] == "exact_inchi").sum()),
        "corpus_descriptions": len(corpus),
        "retained_chebi_to_pubchem_mappings": len(mapping),
        "mapped_cids": int(mapping["cid"].nunique()),
        "roles_with_at_least_one_member": len(availability),
        "roles_with_1_to_3_members": int(availability["available_members"].between(1, 3).sum()),
        "roles_with_4_to_30_members": int(
            availability["available_members"].between(PRIMARY_MIN_MEMBERS, PRIMARY_MAX_MEMBERS).sum()
        ),
        "roles_with_more_than_30_members": int(
            (availability["available_members"] > PRIMARY_MAX_MEMBERS).sum()
        ),
        "primary_groups": int(primary["parent_chebi_id"].nunique()),
        "primary_memberships": len(primary),
        "primary_unique_cids": int(primary["cid"].nunique()),
        "worked_example_records": len(structures),
    }
    expected = json.loads((DATA_DIR / "expected.json").read_text(encoding="utf-8"))["source_counts"]
    problems = [f"{k}: got {v}, expected {expected[k]}" for k, v in counts.items() if expected.get(k) != v]
    for key, value in counts.items():
        print(f"{key}: {value:,}")
    if problems:
        raise AssertionError("source rebuild does not match data/expected.json:\n  " + "\n  ".join(problems))
    print("\nAll source counts match data/expected.json.")


if __name__ == "__main__":
    main()
