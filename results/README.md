# Evaluation results

This folder contains the raw MTEB result files used in the ChEmbed manuscript.

| Evaluation | Result root |
|---|---|
| ChemRxiv retrieval across comparison models | `chemrxiv/results/` |
| ChEmbed models on ChemTEB | `ChEmbed/chemteb/results/` |
| ChEmbed models on English MTEB | `ChEmbed/mteb/results/` |

MTEB stores each task result under `<model>/<revision>/<task>.json`, with `model_meta.json` beside the task files. `manifest.json` records the expected roots and file counts for this import.

The scripts in `evaluation/` read from and write to these paths directly. Existing completed tasks are detected through MTEB's result cache.
