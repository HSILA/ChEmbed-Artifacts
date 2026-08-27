# Manuscript tables and figures

This folder contains the material used for Tables 1–6 and the manuscript figures maintained here. The pipeline and expert-review figures are provided under `figures/` as manuscript assets; they are not regenerated. Tables 3–6 and the model-efficiency figure are regenerated from the top-level `results/` folder. Tables 1 and 2 are reported summaries and examples rather than aggregations of benchmark files.

The two ESI figures are included under `figures/`; their complete analysis workflow and numerical outputs are in `../analyses/geometry/`. The Section 5.4 figures and table are reproduced by `../analyses/role-retrieval/`.

## Run

From this folder:

```bash
uv sync
uv run python generate_all.py
```

This writes Tables 3–6 to `tables/` and the regenerated efficiency plot to `figures/mrr-regenerated.pdf`. The manuscript-ready `figures/mrr.pdf` contains the same points with labels adjusted for publication. Each generator resolves its inputs relative to this repository, so it can be launched from any working directory.

To regenerate only one item, run its corresponding `generate_table*.py` or `generate_figure2.py` script.
