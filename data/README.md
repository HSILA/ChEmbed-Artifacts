# Data pipeline

This standalone project contains the data collection, parsing, and synthetic
query-generation utilities used for the ChEmbed manuscript.

## What is here

| Folder | Purpose | Main outputs |
|---|---|---|
| [`chemrxiv/`](chemrxiv/) | Collect ChemRxiv metadata and PDFs, convert PDFs to TEI XML with GROBID, and extract filtered paragraphs. | Metadata JSONL/CSV, PDFs, TEI XML, and per-document paragraph JSON. |
| [`pubchem/`](pubchem/) | Download PubChem PUGView compound records and extract structured compound and description tables. | Raw compound JSON, `compounds.csv`, and `descriptions.csv`. |
| [`query-generation/`](query-generation/) | Generate synthetic retrieval queries through OpenAI Batch or AWS Bedrock using the preserved manuscript configurations and prompts. | Request/response JSONL, batch metadata, caches, and final CSV files. |

Each folder has a detailed README describing its configuration, stages, and
output schema.

## Setup

Requirements:

- [UV](https://docs.astral.sh/uv/) for the locked Python 3.12 environment.
- [Docker](https://docs.docker.com/get-started/get-docker/) only for the GROBID PDF-parsing stage.

From the repository root:

```bash
cd data
uv sync --locked
```

Run the remaining commands from this `data/` directory. Relative input and
output paths are resolved from the module that owns them.

## Credentials

Copy the environment example if you plan to run query generation:

```bash
cp .env.example .env
```

- OpenAI Batch requires `OPENAI_API_KEY`.
- AWS Bedrock requires an authenticated AWS profile, a configured region, and
  access to the model named in the selected YAML configuration.

## ChemRxiv pipeline

Collect metadata and PDFs:

```bash
uv run python chemrxiv/chemrxiv.py \
  --config chemrxiv/configs/chemrxiv_default.yaml \
  --stage gather

uv run python chemrxiv/chemrxiv.py \
  --config chemrxiv/configs/chemrxiv_default.yaml \
  --stage download
```

Start GROBID and convert the downloaded PDFs:

```bash
docker run --rm --init -p 8070:8070 grobid/grobid:0.8.2

uv run grobid_client \
  --config chemrxiv/grobid_config.json \
  --input chemrxiv/files/papers \
  --output chemrxiv/files/tei \
  --n 8 \
  --teiCoordinates \
  --segmentSentences \
  processFulltextDocument
```

Extract filtered paragraphs:

```bash
uv run python chemrxiv/parse_grobid.py \
  --src files/tei \
  --concat-p
```

Outputs remain under `chemrxiv/files/`. See
[`chemrxiv/README.md`](chemrxiv/README.md) for configuration fields, schemas,
rate limiting, and troubleshooting.

## PubChem pipeline

Download records and build the output tables:

```bash
uv run python pubchem/pubchem.py \
  --config pubchem/configs/pubchem_default.yaml \
  --stage download

uv run python pubchem/pubchem.py \
  --config pubchem/configs/pubchem_default.yaml \
  --stage parse
```

Raw records remain under `pubchem/data/`; the two tables are written to
`pubchem/compounds.csv` and `pubchem/descriptions.csv`. See
[`pubchem/README.md`](pubchem/README.md) for configuration and schemas.

## Query generation

The included YAML files preserve the model settings and prompt templates used
for the manuscript. Select the configuration matching the dataset and provider.

OpenAI Batch:

```bash
uv run python query-generation/batch_query_generator.py \
  --config query-generation/configs/batch_generation_v1.yaml \
  --stage submit

uv run python query-generation/batch_query_generator.py \
  --config query-generation/configs/batch_generation_v1.yaml \
  --stage dl
```

AWS Bedrock:

```bash
uv run python query-generation/bedrock_query_generator.py \
  --config query-generation/configs/bedrock_generation_v1.yaml
```

Requests, responses, caches, and final outputs remain under
`query-generation/runs/`. See
[`query-generation/README.md`](query-generation/README.md) for all available
configurations and output fields.
