# Embedding geometry analysis

This folder reproduces the geometry analysis in Section 5.3, **Impact of Task and Domain Adaptation**, and the corresponding ESI results. It compares the base Nomic encoder with the vanilla and progressive ChEmbed variants on 800 ChemRxiv passages and 800 chemistry-related encyclopedic passages sampled from ChemNQ and ChemHotpotQA.

The same ordered passages are encoded as retrieval documents with each model. The analysis covers source separation and length controls, same-source neighbours, cosine-similarity dispersion, neighbourhood overlap, linear CKA, and the paired retrieval checks reported in the section.

## Workflow

`scripts/run_all.py` runs these steps in order:

| Step | Script | Main output |
|---|---|---|
| Prepare the pinned datasets and reconstruct the deterministic 1,600-passage sample | `scripts/build_data.py` | `generated/analysis_sample.parquet` and prepared retrieval tasks |
| Read the reported ChemRxiv, ChemNQ and ChemHotpotQA benchmark scores | `scripts/extract_benchmark_scores.py` | `results/benchmark_scores.csv` |
| Encode the geometry sample, retrieval corpora and queries with the three models | `scripts/embed.py` | Embeddings and alignment metadata under `generated/embeddings/` |
| Compute the source probe, length controls, nearest-neighbour statistics, cosine dispersion, neighbourhood overlap and linear CKA | `scripts/analyze_geometry.py` | `results/separation.json`, `results/representation_change.csv` and both ESI figures |
| Recompute per-query MRR@10 and the paired ChemNQ and ChemHotpotQA checks | `scripts/analyze_retrieval.py` | `results/retrieval_inference.csv` |

`data/analysis_sample.csv` records the exact sampled dataset IDs, source groups, text hashes and ordering. `config.py` defines the dataset and model revisions, seed, document/query prefixes and output paths.

## Reported source-separation findings

The analysis used 1,600 passages: 800 ChemRxiv literature passages and 800 chemistry-related encyclopedic passages (400 ChemNQ and 400 ChemHotpotQA), sampled with seed 1337.

A logistic-regression probe distinguished literature from encyclopedic passages with 95.6% out-of-fold accuracy (95% bootstrap interval: 94.6–96.6%; 999-label-permutation p = 0.001). Across PCA settings of 32, 64 and 128 components and three cross-validation seeds, accuracy ranged from 94.9% to 96.1%.

Passage length contributed to the distinction but did not account for it. A classifier using only word and character counts reached 76.1% accuracy. After matching passages within length bands, 766 passages remained; the length-only classifier then performed at 47.1%, while the embedding-based classifier remained at 93.6%.

Local neighbourhoods showed the same pattern: 86.4% of each passage’s ten nearest neighbours came from the same source class, compared with 50% expected for an even mixture. The detailed values, settings and sensitivity runs remain in `results/separation.json`.

## Run

From the repository root, run:

```bash
cd analyses/geometry
uv sync
uv run python scripts/run_all.py
```

`uv sync` creates `.venv` and installs the exact versions recorded in `uv.lock`. The reported values are written to `results/` and the ESI plots to `figures/`.
