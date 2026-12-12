# ChEmbed Artifacts

Supporting material for the ChEmbed manuscript. This repository brings together the data pipelines, evaluation code, benchmark results, manuscript analyses, table and figure reproduction, and expert review materials.

## Repository contents

- [Data pipeline](data/) — collection and processing workflows for ChemRxiv and PubChem, plus synthetic query generation.
- [Training configs](training-configs/): `nomic-ai/contrastors` training and dataset shard configurations for all four ChEmbed variants (`vanilla`, `full`, `plug`, and two-stage `progressive`).
- [Evaluation](evaluation/) — benchmark runners and model wrappers used to produce the reported evaluation results.
- [Results](results/) — raw benchmark outputs and their manifest.
- [Analyses](analyses/) — the geometry and role-retrieval analyses reported in the manuscript.
- [Tables and figures](paper/) — scripts and inputs for regenerating the manuscript tables and generated figures.
- [Expert review](expert-review/) — the review application, rating guide, and exported expert assessments.

Each section has its own README with the required setup, commands, inputs, and outputs. The data pipeline, individual analyses, paper reproduction, and expert-review application maintain their own pinned environments.

## Published resources

| Resource | Location |
|---|---|
| Model weights | [BASF-AI/chembed](https://huggingface.co/collections/BASF-AI/chembed) |
| ChemVocab tokenizer (`vocab.txt`, `tokenizer.json`, 900 tokens replacing `[unused0]`..`[unused899]`) | [BASF-AI/ChemVocab](https://huggingface.co/BASF-AI/ChemVocab) (also bundled in `ChEmbed-full`, `ChEmbed-plug`, and `ChEmbed-prog`) |
| A subset of the training data | [BASF-AI/ChEmbed-Training](https://huggingface.co/datasets/BASF-AI/ChEmbed-Training) |
| ChemRxiv retrieval benchmark | [BASF-AI/ChemRxivRetrieval](https://huggingface.co/datasets/BASF-AI/ChemRxivRetrieval) |
