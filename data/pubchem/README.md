# PubChem data pipeline

This module downloads PubChem PUGView compound records and converts them into
compound and description tables. Run all commands from the parent `data/`
project directory.

## Run

`pubchem.py` provides both stages:

```bash
uv run python pubchem/pubchem.py \
  --config pubchem/configs/pubchem_default.yaml \
  --stage download

uv run python pubchem/pubchem.py \
  --config pubchem/configs/pubchem_default.yaml \
  --stage parse
```

The downloader resumes from existing records. To download a fixed set instead,
set `download.predefined_cids_path` in the YAML configuration to a JSON list of
compound identifiers.

## Outputs

| Output | Location | Contents |
|---|---|---|
| Raw records | `pubchem/data/` | One PUGView JSON record per compound. |
| Compound table | `pubchem/compounds.csv` | CID, title, formula, IUPAC name, InChI, SMILES, and synonyms. |
| Description table | `pubchem/descriptions.csv` | Compound descriptions and their source references. |

Relative paths in `pubchem/configs/pubchem_default.yaml` are resolved from
`pubchem/`.
