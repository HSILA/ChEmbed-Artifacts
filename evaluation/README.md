# Evaluation

This folder runs the ChemRxiv retrieval benchmark and the ChemTEB and English MTEB benchmarks. Results are written in MTEB's standard cache layout under the repository-level `results/` folder.

## Setup

```bash
cd evaluation
uv sync
```

OpenAI models require `OPENAI_API_KEY`. AWS models require a configured AWS profile and access to the selected model in the configured region. The variables used by the scripts are shown in `.env.example`.

The evaluated models and pinned revisions are listed in `models/models.json` and `models/ChEmbed.json`.

## Run

Run the ChemRxiv retrieval benchmark across the configured models:

```bash
uv run python chemrxiv_bench.py
```

Run the ChEmbed models on ChemTEB, English MTEB, or both:

```bash
uv run python nomic_bench.py --benchmark chemteb
uv run python nomic_bench.py --benchmark mteb
uv run python nomic_bench.py
```

Check the existing result coverage:

```bash
uv run python check_status.py
```

Run the local MTEB path smoke test:

```bash
uv run python smoke_test.py
```

The smoke test uses an in-memory task and deterministic dummy encoder. It downloads no model or dataset and writes to a new uniquely named directory under `results/_smoke/`.
