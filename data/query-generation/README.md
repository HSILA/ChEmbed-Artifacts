# Synthetic query generation

This module generates retrieval queries from input text using either OpenAI
Batch or AWS Bedrock. Run all commands from the parent `data/` project
directory, after completing the credential setup in `data/README.md`.

The YAML files under `query-generation/configs/` contain the preserved models,
generation settings, dataset identifiers, and prompt templates used for the
manuscript.

## OpenAI Batch

`batch_query_generator.py` creates request shards, submits batch jobs, downloads
completed responses, and joins the generated queries back to the input rows.

Submit a batch:

```bash
uv run python query-generation/batch_query_generator.py \
  --config query-generation/configs/batch_generation_v1.yaml \
  --stage submit
```

Download and assemble completed results:

```bash
uv run python query-generation/batch_query_generator.py \
  --config query-generation/configs/batch_generation_v1.yaml \
  --stage dl
```

## AWS Bedrock

`bedrock_query_generator.py` runs concurrent generation and writes progress to
an incremental cache:

```bash
uv run python query-generation/bedrock_query_generator.py \
  --config query-generation/configs/bedrock_generation_v1.yaml
```

## Configuration and outputs

Each configuration specifies the input dataset or CSV, model, text and ID
columns, output directory, and generation parameters. Relative output
directories are resolved from `query-generation/`.

| Flow | Outputs |
|---|---|
| OpenAI Batch | Request shards, batch metadata, responses, and a joined CSV under the configured `root_dir`. |
| AWS Bedrock | `cache_result.jsonl`, optional sampled IDs, and `results.csv` under the configured `root_dir`. |

The included configurations write beneath `query-generation/runs/`.
