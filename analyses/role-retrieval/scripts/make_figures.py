#!/usr/bin/env python3
"""Draw the two Section 5.4 figures from the committed results."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FIGURE_DIR, RESULT_DIR, SOURCE_DIR, TEMPLATES

GREY, BLUE, ORANGE = "#5B6573", "#1479B8", "#D26A2E"
BEFORE_COLOR, AFTER_COLOR = "#65717F", "#D56728"
IMPROVED_COLOR, WORSE_COLOR = "#087A62", "#B84E47"
FACTOR_XA_ROLE = "EC 3.4.21.6 (coagulation factor Xa) inhibitor"
FACTOR_XA_TEMPLATE = "T3"
BOOTSTRAP = 10_000


def average_precision_by_condition() -> dict[str, dict[str, pd.Series]]:
    frame = pd.read_csv(RESULT_DIR / "per_group_average_precision.csv")
    return {
        condition: {
            model: group[group["model"] == model].set_index("parent_chebi_id")["average_precision"]
            for model in ("base", "vanilla", "progressive")
        }
        for condition, group in frame.groupby("condition")
    }


def bootstrap_interval(values: pd.Series, seed: int = 0) -> tuple[float, float]:
    generator = np.random.default_rng(seed)
    sample = generator.choice(values.to_numpy(), (BOOTSTRAP, len(values)), replace=True).mean(axis=1)
    low, high = np.percentile(sample, [2.5, 97.5])
    return float(low), float(high)


def stars(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def cohort_figure() -> None:
    conditions = average_precision_by_condition()
    original, masked = conditions["original"], conditions["role_phrase_masked"]
    matplotlib.rcParams.update(
        {"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9}
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.86, 2.77), gridspec_kw={"width_ratios": [1, 1.72]})

    axis = axes[0]
    shared = original["progressive"].index.intersection(original["base"].index)
    axis.scatter(
        original["base"][shared], original["progressive"][shared], s=22, color=ORANGE, alpha=0.55, linewidths=0
    )
    axis.plot([0, 1], [0, 1], ls="--", lw=1, color="#4C5866")
    axis.set_xlabel("Nomic known-member AP")
    axis.set_ylabel("ChEmbed-progressive known-member AP", fontsize=8)
    axis.set_xlim(-0.03, 1.03)
    axis.set_ylim(-0.03, 1.03)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    axis.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.text(-0.255, 1.10, "A", transform=axis.transAxes, fontsize=13, fontweight="bold", va="top")

    axis = axes[1]
    panels = [("Original descriptions", original), ("Role phrase masked", masked)]
    models = [("Nomic", "base", GREY), ("Vanilla", "vanilla", BLUE), ("Progressive", "progressive", ORANGE)]
    width, centres = 0.26, [0.0, 1.15]
    for panel_number, (panel_name, values) in enumerate(panels):
        for model_number, (label, key, colour) in enumerate(models):
            x = centres[panel_number] + (model_number - 1) * width
            series = values[key]
            mean = series.mean()
            low, high = bootstrap_interval(series)
            axis.bar(x, mean, width * 0.92, color=colour, label=label if panel_number == 0 else None, zorder=2)
            axis.errorbar(x, mean, yerr=[[mean - low], [high - mean]], color="#333333", capsize=3, lw=1.2, zorder=3)
        base_index = values["base"].index
        top = max(bootstrap_interval(values[key])[1] for _, key, _ in models)
        for offset, (model_number, key) in enumerate([(1, "vanilla"), (2, "progressive")]):
            shared = values[key].index.intersection(base_index)
            p_value = stats.ttest_rel(values[key][shared], values["base"][shared]).pvalue
            left = centres[panel_number] - width
            right = centres[panel_number] + (model_number - 1) * width
            y = top + 0.028 + offset * 0.055
            axis.plot([left, left, right, right], [y, y + 0.012, y + 0.012, y], lw=1, color="#333333")
            axis.text((left + right) / 2, y + 0.016, stars(p_value), ha="center", va="bottom", fontsize=9, color="#333333")
    axis.set_xticks(centres)
    axis.set_xticklabels([name for name, _ in panels])
    axis.set_ylabel("Group-macro known-member AP", fontsize=8)
    axis.set_xlim(centres[0] - 2.1 * width, centres[1] + 2.1 * width)
    axis.set_ylim(0, 0.47)
    axis.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.tick_params(axis="x", length=0)
    axis.legend(
        frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=8,
        handlelength=1.2, columnspacing=1.4,
    )
    axis.text(-0.085, 1.10, "B", transform=axis.transAxes, fontsize=13, fontweight="bold", va="top")

    figure.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / "chebi_role_retrieval.pdf", bbox_inches="tight")
    plt.close(figure)


def molecule_image(smiles: str):
    from rdkit import Chem
    from rdkit.Chem import Draw

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    return Draw.MolToImage(molecule, size=(1200, 650), fitImage=True)


def rank_box(axis, x: float, rank: int, colour: str, in_top_ten: bool) -> None:
    axis.text(
        x, 0.165, f"#{int(rank)}", ha="center", va="center", fontsize=7.5, fontweight="bold", color=colour,
        bbox={
            "boxstyle": "round,pad=0.15",
            "facecolor": "#E8F5EF" if in_top_ten else "#F3F4F6",
            "edgecolor": IMPROVED_COLOR if in_top_ten else "#B6BDC6",
            "linewidth": 0.8,
        },
    )


def render_card(figure, row: pd.Series, x: float, y: float, width: float, height: float) -> None:
    axis = figure.add_axes([x, y, width, height])
    axis.set_axis_off()
    image_axis = axis.inset_axes([0.08, 0.36, 0.84, 0.57])
    image_axis.imshow(molecule_image(str(row["smiles"])))
    image_axis.set_axis_off()
    axis.text(
        0.5, 0.31, textwrap.fill(str(row["title"]), width=30), ha="center", va="center",
        fontsize=9.5, fontweight="bold", linespacing=1.05,
    )
    rank_box(axis, 0.23, int(row["nomic_rank"]), BEFORE_COLOR, int(row["nomic_rank"]) <= 10)
    rank_box(axis, 0.77, int(row["chembed_progressive_rank"]), AFTER_COLOR, int(row["chembed_progressive_rank"]) <= 10)
    axis.text(0.23, 0.078, "Nomic", ha="center", fontsize=6.3, color=BEFORE_COLOR)
    axis.text(0.77, 0.078, "Progressive", ha="center", fontsize=6.3, color=AFTER_COLOR)
    change = int(row["nomic_rank"]) - int(row["chembed_progressive_rank"])
    if change > 0:
        label, colour = f"up {change} positions", IMPROVED_COLOR
    elif change < 0:
        label, colour = f"down {abs(change)} positions", WORSE_COLOR
    else:
        label, colour = "unchanged", BEFORE_COLOR
    axis.text(0.5, 0.015, label, ha="center", va="center", fontsize=7.3, color=colour)


def factor_xa_figure() -> None:
    ranks = pd.read_csv(RESULT_DIR / "factor_xa_ranks.csv")
    structures = pd.read_csv(SOURCE_DIR / "factor_xa_structures.csv")
    example = ranks.merge(structures[["cid", "smiles"]], on="cid", how="left")
    if example["smiles"].isna().any():
        raise AssertionError("a factor Xa record has no structure")
    example = example.sort_values(["chembed_progressive_rank", "nomic_rank"]).reset_index(drop=True)
    template = dict(TEMPLATES)[FACTOR_XA_TEMPLATE]
    query_text = template.format(FACTOR_XA_ROLE)

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    figure = plt.figure(figsize=(8, 4.5), facecolor="white")
    figure.text(
        0.5, 0.955, f"Exact scored query: {query_text}", ha="center", va="center", fontsize=12.5,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F2F5F8", "edgecolor": "#CBD2DA"},
    )
    card_width, card_height = 0.225, 0.405
    x_positions = [0.025, 0.275, 0.525, 0.775]
    y_positions = [0.51, 0.07]
    for index, row in example.iterrows():
        render_card(figure, row, x_positions[index % 4], y_positions[index // 4], card_width, card_height)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / "factor_xa_retrieval.pdf", dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    cohort_figure()
    factor_xa_figure()
    print(f"Wrote both figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
