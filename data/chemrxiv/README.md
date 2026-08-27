# ChemRxiv data pipeline

This module collects ChemRxiv metadata and PDFs, converts PDFs to TEI XML with
GROBID, and extracts filtered paragraphs. Run all commands from the parent
`data/` project directory.

## Collect metadata and PDFs

`chemrxiv.py` provides the `gather` and `download` stages:

```bash
uv run python chemrxiv/chemrxiv.py \
  --config chemrxiv/configs/chemrxiv_default.yaml \
  --stage gather

uv run python chemrxiv/chemrxiv.py \
  --config chemrxiv/configs/chemrxiv_default.yaml \
  --stage download
```

The default configuration writes metadata and PDFs under `chemrxiv/files/`.
Collection resumes from existing output and uses the delays and batch limits in
the YAML configuration.

## Configuration and resume behavior

Edit `chemrxiv/configs/chemrxiv_default.yaml` to change output paths or request
timing. Both stages define:

- `request_delay`: pause between requests.
- `batch_size` and `batch_delay`: longer pauses after each completed batch.

The download stage also uses `cooldown_time` after a connection error.

The gather stage reads existing identifiers from the metadata JSONL and appends
only new records. The download stage skips PDFs already present in its output
directory, so both stages can be restarted without recreating completed work.

The JSONL preserves the API response for each item. The CSV provides a flattened
view containing identifiers, DOI, title, abstract, dates, status, version,
keywords, authors, and the PDF URL.

## Convert PDFs with GROBID

Start the GROBID service:

```bash
docker run --rm --init -p 8070:8070 grobid/grobid:0.8.2
```

Convert the downloaded PDFs:

```bash
uv run grobid_client \
  --config chemrxiv/grobid_config.json \
  --input chemrxiv/files/papers \
  --output chemrxiv/files/tei \
  --n 8 \
  --teiCoordinates \
  --segmentSentences \
  processFulltextDocument
```

Before conversion, confirm that the service is ready:

```bash
curl http://localhost:8070/api/isalive
```

The client writes `*.grobid.tei.xml` files. If the service returns HTTP 503,
reduce `--n`; the configured client handles retry and backoff.

## Extract paragraphs

`parse_grobid.py` extracts body paragraphs, removes inline references, applies
the configured text filters, and writes one JSON file per document:

```bash
uv run python chemrxiv/parse_grobid.py \
  --src files/tei \
  --concat-p
```

The default destination is `chemrxiv/files/paragraphs/`. Relative `--src` and
`--dst` values are resolved from `chemrxiv/`.

For each XML document, the parser:

- extracts paragraphs from the TEI body while omitting inline references;
- normalizes whitespace and removes URLs and ChemRxiv page boilerplate;
- removes passages containing 50 words or fewer;
- removes low-likelihood text using public unigram frequency data, retaining
  passages with a score above `-20`;
- optionally joins the paragraphs within each TEI division when `--concat-p` is
  supplied.

Each output JSON contains the retained paragraph strings for one document. The
command reports the number of removed and retained passages when it finishes.

## Outputs

| Output | Location |
|---|---|
| Metadata | `chemrxiv/files/chemrxiv_metadata.jsonl` and `.csv` |
| Downloaded PDFs | `chemrxiv/files/papers/` |
| GROBID TEI XML | `chemrxiv/files/tei/` |
| Parsed paragraphs | `chemrxiv/files/paragraphs/` |
