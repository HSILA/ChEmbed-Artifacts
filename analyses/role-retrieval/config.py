from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
GENERATED_DIR = ROOT / "generated"
EMBEDDING_DIR = GENERATED_DIR / "embeddings"
RESULT_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures"

DOCUMENT_PROMPT = "search_document: "
QUERY_PROMPT = "search_query: "
MAX_SEQUENCE_LENGTH = 2048

# Role-phrase masking control.
ROLE_PHRASE_REPLACEMENT = "[CHEMICAL ROLE]"

# Primary cohort: roles with 4 to 30 available members.
PRIMARY_MIN_MEMBERS = 4
PRIMARY_MAX_MEMBERS = 30
RECALL_K = 10

TEMPLATES = (
    ("T1", "Which compounds act as {}?"),
    ("T2", "Find chemical entities with the role of {}."),
    ("T3", "What chemicals can function as {}?"),
)

# PubChem, pinned by dataset revision.
DESCRIPTIONS = {
    "repo_id": "BASF-AI/PubChem-Raw",
    "revision": "b0f9b6e3f86a15f5895dfc3ac134f1912cba25b0",
    "relpath": "descriptions/train-00000-of-00001.parquet",
    "expected_rows": 408_530,
    "expected_unique_cids": 332_075,
}
COMPOUNDS = {
    "repo_id": "BASF-AI/PubChem-Raw",
    "revision": "b0f9b6e3f86a15f5895dfc3ac134f1912cba25b0",
    "relpaths": (
        "compounds/train-00000-of-00002.parquet",
        "compounds/train-00001-of-00002.parquet",
    ),
}
# The training query set. Only its description hashes are used, to break the tie
# when one compound has several eligible descriptions.
TRAINING_DESCRIPTIONS = {
    "repo_id": "BASF-AI/PubChem-v4",
    "revision": "9b2d161fb5b9c960599ceec988cf33d5b3d85c84",
    "relpath": "data/train-00000-of-00001.parquet",
}

# Corpus eligibility.
WORD_COUNT_MIN = 20
WORD_COUNT_MAX = 500

# ChEBI supplies the role annotations. The release is pinned by the SHA-256 of
# every file, so a different release fails instead of changing the numbers
# quietly. Sources are tried in order and the first one that matches every hash
# wins. Files land in generated/chebi/, inside this folder.
CHEBI = {
    "release": 253,
    "date": "2026-07-07",
    "files": {
        "ontology/chebi.obo.gz": "f2c6fb770bb195780440167e8f01c583313d9cac54bdc8b5e3ba88a3fc45cf29",
        "flat_files/compounds.tsv.gz": "0d1321da2c0ece146eb06efe520bff5e15f159b15ab5d333edac4999677a7657",
        "flat_files/relation.tsv.gz": "298d65f7123cce8ca89f5b38d8bd722f5f658b703781ced4d42626f24d96775f",
        "flat_files/relation_type.tsv.gz": "7f8a43abe55f253abedaa7392914a2ce72ff4cbc16940707ec79f8079ad1255a",
    },
    "sources": (
        # A pinned mirror of the exact release. Fill in once it exists; it makes
        # the download independent of what the EBI file server currently serves.
        {"kind": "huggingface", "repo_id": None, "revision": None},
        # The EBI archive tree, if it still carries this release.
        {"kind": "url", "base": "https://ftp.ebi.ac.uk/pub/databases/chebi/archive/rel253"},
        # The live tree. This only matches while release 253 is current.
        {"kind": "url", "base": "https://ftp.ebi.ac.uk/pub/databases/chebi"},
    ),
}

SOURCE_DIR = GENERATED_DIR / "sources"

MODELS = {
    "base": {
        "label": "Nomic",
        "repo_id": "nomic-ai/nomic-embed-text-v1",
        "revision": "0759316f275aa0cb93a5b830973843ca66babcf5",
    },
    "vanilla": {
        "label": "ChEmbed-vanilla",
        "repo_id": "BASF-AI/ChEmbed-vanilla",
        "revision": "07e70156973b50b2caf483d6455b819697957cdb",
    },
    "progressive": {
        "label": "ChEmbed-progressive",
        "repo_id": "BASF-AI/ChEmbed-prog",
        "revision": "2cac1b6e7f9c5a419fcde18dac57efcde0f0da54",
    },
}
MODEL_ORDER = ("base", "vanilla", "progressive")
