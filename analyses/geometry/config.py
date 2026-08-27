from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = ROOT.parents[1]
DATA_DIR = ROOT / "data"
GENERATED_DIR = ROOT / "generated"
TASK_DIR = GENERATED_DIR / "tasks"
EMBEDDING_DIR = GENERATED_DIR / "embeddings"
RESULT_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures"

SEED = 1337
DOCUMENT_PROMPT = "search_document: "
QUERY_PROMPT = "search_query: "

DATASETS = {
    "chemrxiv": {
        "repo_id": "BASF-AI/ChemRxivRetrieval",
        "revision": "5377aa18f309ec440ff6325a4c2cd3362c2cb8d7",
        "corpus_relpath": "corpus/train-00000-of-00001.parquet",
        "queries_relpath": "queries/train-00000-of-00001.parquet",
        "qrels_relpaths": ["data/test-00000-of-00001.parquet"],
        "group_kind": "chemrxiv_paper_id",
    },
    "chemnq": {
        "repo_id": "BASF-AI/ChemNQRetrieval",
        "revision": "5d958fb6b31055495347724d46431ba41309b03a",
        "corpus_relpath": "corpus/corpus-00000-of-00001.parquet",
        "queries_relpath": "queries/queries-00000-of-00001.parquet",
        "qrels_relpaths": ["data/test-00000-of-00001.parquet"],
        "group_kind": "title",
    },
    "chemhotpot": {
        "repo_id": "BASF-AI/ChemHotpotQARetrieval",
        "revision": "1840e8a5ac6ec752bbdd97d543ead0189bc7c25b",
        "corpus_relpath": "corpus/corpus-00000-of-00001.parquet",
        "queries_relpath": "queries/queries-00000-of-00001.parquet",
        "qrels_relpaths": [
            "data/train-00000-of-00001.parquet",
            "data/dev-00000-of-00001.parquet",
            "data/test-00000-of-00001.parquet",
        ],
        "group_kind": "title",
    },
}
MODELS = {
    "base": {
        "repo_id": "nomic-ai/nomic-embed-text-v1",
        "revision": "0759316f275aa0cb93a5b830973843ca66babcf5",
    },
    "vanilla": {
        "repo_id": "BASF-AI/ChEmbed-vanilla",
        "revision": "07e70156973b50b2caf483d6455b819697957cdb",
    },
    "progressive": {
        "repo_id": "BASF-AI/ChEmbed-prog",
        "revision": "2cac1b6e7f9c5a419fcde18dac57efcde0f0da54",
    },
}
