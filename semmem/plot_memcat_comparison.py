import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

PALETTE = ("#0072B2", "#A23B72", "#008264", "#C45116", "#715AC8")


def plot_pairs(input_csv, output):
    with input_csv.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if len(rows) < 2:
        raise ValueError("At least two confirmed image pairs are required.")

    categories = np.array([row["semmem_category"] for row in rows])
    semmem = np.array([float(row["semmem_rank"]) for row in rows])
    memcat = np.array([float(row["memcat_uncorrected"]) for row in rows])
    corrected = np.array([float(row["memcat_false_alarm_corrected"]) for row in rows])
    if not np.all(np.isfinite([semmem, memcat, corrected])):
        raise ValueError("All paired scores must be finite.")

    def percentile(values):
        return (rankdata(values) - 0.5) / len(values) * 100

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": "#223549",
            "text.color": "#223549",
        }
    )
    figure, (scores, ranks) = plt.subplots(1, 2, figsize=(7.8, 4.65))
    figure.subplots_adjust(left=0.105, right=0.98, top=0.77, bottom=0.27, wspace=0.34)
    labels = Counter(categories.tolist())
    semmem_pct, memcat_pct = percentile(semmem), percentile(memcat)
    for index, name in enumerate(sorted(labels)):
        group = categories == name
        color = PALETTE[index % len(PALETTE)]
        scores.scatter(
            memcat[group],
            semmem[group],
            s=10,
            alpha=0.36,
            color=color,
            linewidths=0,
            label=f"{name.capitalize()} ({labels[name]})",
            zorder=3,
        )
        ranks.scatter(
            memcat_pct[group],
            semmem_pct[group],
            s=10,
            alpha=0.36,
            color=color,
            linewidths=0,
            zorder=3,
        )

    scores.plot([0, 1], [0, 1], color="#667583", linewidth=1, linestyle="--")
    scores.set(
        xlim=(0, 1.02),
        ylim=(0, 1.02),
        xlabel="MemCat published hit fraction",
        ylabel="SemMem published score",
    )
    scores.set_title("Published scores", loc="left", fontweight="bold")
    ranks.plot([0, 100], [0, 100], color="#667583", linewidth=1, linestyle="--")
    ranks.set(
        xlim=(0, 100),
        ylim=(0, 100),
        xlabel="MemCat rank percentile",
        ylabel="SemMem rank percentile",
    )
    ranks.set_title("Rank agreement across datasets", loc="left", fontweight="bold")
    for axis in (scores, ranks):
        axis.grid(axis="y", linewidth=0.55, color="#e2e8ef")
        axis.tick_params(length=3)

    rho = spearmanr(semmem, memcat).statistic
    corrected_rho = spearmanr(semmem, corrected).statistic
    figure.text(
        0.105,
        0.94,
        "Memorability scores for the same images",
        fontsize=14,
        fontweight="bold",
    )
    figure.text(
        0.105,
        0.862,
        f"{len(rows)} confirmed pairs   |   Spearman ρ = {rho:+.3f} for the MemCat hit fraction",
    )
    handles, legend_labels = scores.get_legend_handles_labels()
    for handle in handles:
        handle.set_alpha(1)
    figure.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.118),
        ncol=min(5, len(labels)),
        frameon=False,
        handletextpad=0.35,
        columnspacing=0.85,
        fontsize=8,
    )
    figure.text(
        0.105,
        0.055,
        f"Dashed diagonals show equality. Spearman ρ using the corrected MemCat score: {corrected_rho:+.3f}.",
        color="#526579",
        fontsize=7.6,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paired-scores",
        type=Path,
        default=Path("outputs/semmem-memcat/paired_scores.csv"),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/semmem-memcat/paired_scores.png")
    )
    args = parser.parse_args()
    plot_pairs(args.paired_scores, args.out)


if __name__ == "__main__":
    main()
