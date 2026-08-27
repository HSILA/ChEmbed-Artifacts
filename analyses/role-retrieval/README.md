# Chemical-role retrieval analysis

This folder reproduces the role-based retrieval analysis in Section 5.4, **Impact of
model fine-tuning on role-based retrieval**, and both of its figures. It ranks 44,887
PubChem compound descriptions against natural-language queries about ChEBI chemical
roles, with the base Nomic encoder and the vanilla and progressive ChEmbed variants.

## Task

ChEBI supplies the role annotations, PubChem supplies the descriptions. A role group
holds the distinct mapped CIDs that share one direct ChEBI `has_role` annotation. Each
role becomes three queries:

| Template | Text |
|---|---|
| T1 | Which compounds act as \{role\}? |
| T2 | Find chemical entities with the role of \{role\}. |
| T3 | What chemicals can function as \{role\}? |

Every query is ranked against the whole 44,887-description corpus. Average precision
summarises how early and how consistently the annotated members appear over the full
ranking; recall@10 is the share of members inside the first ten results. A group value
is the mean over its three templates, and a model value is the mean over groups.

## Workflow

`scripts/run_all.py` runs these steps in order:

| Step | Script | Main output |
|---|---|---|
| Rebuild the ChEBI-to-PubChem crosswalk, the corpus selection and the role cohorts from the pinned sources | `scripts/build_sources.py` | `generated/sources/` |
| Build the queries and the role-phrase masking control | `scripts/build_data.py` | `generated/corpus.parquet`, `generated/queries.parquet`, `generated/masked_documents.parquet`, `results/task_counts.json` |
| Encode documents, masked documents and queries with the three models | `scripts/embed.py` | `generated/embeddings/` |
| Rank every query, score the cohorts and the masking control, run the paired tests | `scripts/analyze.py` | everything else in `results/` |
| Draw both manuscript figures | `scripts/make_figures.py` | `figures/chebi_role_retrieval.pdf`, `figures/factor_xa_retrieval.pdf` |

Nothing under `generated/` is committed. The only committed input is
`data/expected.json`, which records what the rebuild must produce: the source
counts, the task counts, the SHA-256 of the ordered corpus, query and mask
lists, and every value reported in Section 5.4. Each step compares itself
against that file and fails if it disagrees, so a silent drift is not possible.

Embeddings are pinned by their inputs rather than by a canonical output hash.
Before scoring, `analyze.py` checks four things for every array: the model
revision, the SHA-256 of the ordered identifiers, the SHA-256 of the ordered
texts, and the array itself against the checksum `embed.py` wrote beside it.
The last one catches a truncated or corrupted file while staying
machine-independent.

There is deliberately no canonical hash of the vectors, because they are not
bit-reproducible: the same text and revision encoded on a different machine
differs by roughly 2e-7 per component, so a pinned output hash would reject
correct runs. The reported values are rounded well clear of that difference.

## Reported results

The primary cohort holds the 518 roles with 4 to 30 available members: 5,783
compound-to-role assignments over 4,494 distinct compounds, and 1,554 queries.

| Model | Average precision | Recall at 10 |
|---|---|---|
| Nomic | 0.176 | 20.4% |
| ChEmbed-vanilla | 0.203 | 22.7% |
| ChEmbed-progressive | 0.315 | 33.4% |

ChEmbed-progressive raised average precision in 435 of the 518 groups, with a mean gain
of +0.139 (paired *t*-test over the 518 groups, 95% CI 0.124 to 0.154). ChEmbed-vanilla
raised 298 groups by a much smaller margin. The gain held for all three templates:
+0.168, +0.112 and +0.137.

Removing the exact queried role phrase from the member descriptions lowered average
precision from 0.176 to 0.052 for Nomic and from 0.315 to 0.091 for ChEmbed-progressive.
The phrase occurred in 5,110 of the 5,783 assignments.

`results/group_statistics.csv` records the exact *t*-test p-values. The manuscript
reports `p < 0.001` instead, because role groups share member compounds and are
therefore not independent.

## Pinned inputs

| Input | Source | Pinned by |
|---|---|---|
| Compound descriptions | `BASF-AI/PubChem-Raw` | revision `b0f9b6e3…` |
| Compound structures | `BASF-AI/PubChem-Raw` | revision `b0f9b6e3…` |
| Training query descriptions | `BASF-AI/PubChem-v4` | revision `9b2d161f…` |
| Role annotations | ChEBI release 253, 2026-07-07 | SHA-256 per file |
| Base model | `nomic-ai/nomic-embed-text-v1` | revision `0759316f…` |
| ChEmbed vanilla | `BASF-AI/ChEmbed-vanilla` | revision `07e70156…` |
| ChEmbed progressive | `BASF-AI/ChEmbed-prog` | revision `2cac1b6e…` |

Every ChEBI file is checked against the SHA-256 of the copy used for the
manuscript, and the four files are downloaded into `generated/chebi/` inside
this folder. Nothing outside the folder is needed.

The script takes the four files from the EBI archive tree for release 253,
which is where a fixed release stays available. The live ontology path serves
whichever release is current, so it is only a fallback and matches only while
253 is current. If neither path carries release 253 any more, the download
fails the hash check and says so, rather than changing the numbers quietly. The
remedy is then to mirror the four files to a pinned dataset and fill in the
Hugging Face entry in `config.CHEBI["sources"]`.

An offline copy can be used with `--chebi-dir`, which is verified the same way:

```bash
uv run python scripts/run_all.py --chebi-dir /path/to/release_253
```

## How the role annotations are built

No web API is called. The ChEBI-to-PubChem link is two static joins:

| Join | Links | How |
|---|---:|---|
| Explicit ChEBI URL | 174,364 | PubChem's own description rows carry `chebiId=CHEBI:n` in the `URL` field |
| Exact InChI | 3,839 | ChEBI term InChI matched against the InChI of a length-eligible compound |

After keeping only links whose compound has a retained description, and one
compound per ChEBI entity, 42,068 links over 40,656 compounds remain. A role
group is the set of compounds sharing one direct `has_role` annotation.

The corpus selection needs one more pinned input. When a compound has several
eligible descriptions, the tie is broken first in favour of the description that
carries a generated query in the training pair set, so `BASF-AI/PubChem-v4` is
read for its description hashes only. Nothing else is taken from it and no
training text enters the repository. Removing this key changes the chosen
description for 56 compounds and drops one, so it is recorded rather than
dropped for tidiness.

## Run

From the repository root, run:

```bash
cd analyses/role-retrieval
uv sync
uv run python scripts/run_all.py
```

`uv sync` creates `.venv` and installs the exact versions recorded in `uv.lock`. The
reported values are written to `results/` and both figures to `figures/`.

Encoding is the slow step: 44,887 documents, 5,110 masked documents and 2,148
queries for each of the three models. On a laptop CPU that is about 30 minutes
per model. Pass `--device cuda` or `--device mps` to `embed.py` if you have an
accelerator. Ranking and scoring take under a minute, and the figures seconds.
