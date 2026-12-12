import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DEFAULT_CONTRASTS = (("animal", "vehicle"), ("animal", "landscape"))
CATEGORY_LABELS = {
    "animal": "Animals",
    "food": "Food",
    "landscape": "Landscapes",
    "sports": "Sports",
    "vehicle": "Vehicles",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def select_contrast(rows, contrast, min_per_cell):
    for row in rows:
        if int(float(row["min_per_cell"])) != min_per_cell:
            continue
        pair = (row["category_a"], row["category_b"])
        if pair == contrast:
            yield row, 1
        elif pair == contrast[::-1]:
            yield row, -1


def profile_points(rows, contrast, min_per_cell):
    points = []
    for row, direction in select_contrast(rows, contrast, min_per_cell):
        bounds = [float(row["lower_gap"]), float(row["upper_gap"])]
        if direction == -1:
            bounds = [-bounds[1], -bounds[0]]
        budget = float(row["budget"])
        if not all(map(math.isfinite, [budget, *bounds])) or budget < 0:
            raise ValueError(
                f"{contrast}: budget and gap bounds must be finite, and budget nonnegative"
            )
        if bounds[0] > bounds[1] + 1e-12:
            raise ValueError(
                f"{contrast}: lower gap exceeds upper gap at budget {budget}"
            )
        points.append((budget, *bounds))
    points.sort()
    if not points or not math.isclose(points[0][0], 0, abs_tol=1e-12):
        raise ValueError(
            f"{contrast}: profile has no zero-budget point for k = {min_per_cell}"
        )
    if not math.isclose(points[0][1], points[0][2], abs_tol=1e-9):
        raise ValueError(f"{contrast}: zero-budget bounds must agree")
    if len({point[0] for point in points}) != len(points):
        raise ValueError(f"{contrast}: repeated budgets in the selected profile")
    return points


def pairwise_reference(rows, contrast, min_per_cell, reference_column):
    matches = [
        direction * float(row[reference_column])
        for row, direction in select_contrast(rows, contrast, min_per_cell)
    ]
    if len(matches) != 1 or not math.isfinite(matches[0]):
        raise ValueError(
            f"{contrast}: expected one finite pairwise reference for k = {min_per_cell}"
        )
    return matches[0]


def plot_profiles(
    profiles,
    output,
    contrasts,
    min_per_cell,
    pairwise=None,
    reference_column=None,
    reference_label="Full-sample gap",
    max_budget=1.0,
):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": "#142b3c",
            "axes.labelcolor": "#142b3c",
            "xtick.color": "#334c5d",
            "ytick.color": "#334c5d",
            "axes.edgecolor": "#8fa0ad",
            "axes.linewidth": 0.6,
            "savefig.facecolor": "white",
        }
    )
    bounds_color, fill_color = "#12668d", "#cae6f2"
    zero_color, reference_color = "#677479", "#a94e12"
    figure, axes = plt.subplots(
        1,
        len(contrasts),
        figsize=(max(7.4, 3.7 * len(contrasts)), 3.65),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    figure.subplots_adjust(left=0.11, right=0.979, top=0.745, bottom=0.29, wspace=0.15)
    xmax = 0.0
    has_tie_markers = False
    for axis, contrast in zip(axes[0], contrasts):
        points = [
            p
            for p in profile_points(profiles, contrast, min_per_cell)
            if p[0] <= max_budget
        ]
        budgets, lower, upper = zip(*points)
        xmax = max(xmax, budgets[-1])
        baseline = (lower[0] + upper[0]) / 2
        axis.fill_between(budgets, lower, upper, color=fill_color, zorder=2)
        axis.plot(
            budgets,
            lower,
            color=bounds_color,
            linewidth=1.15,
            marker=".",
            markersize=2,
            zorder=3,
        )
        axis.plot(
            budgets,
            upper,
            color=bounds_color,
            linewidth=1.15,
            marker=".",
            markersize=2,
            zorder=3,
        )
        axis.axhline(
            0, color=zero_color, linestyle=(0, (1.3, 2.2)), linewidth=1, zorder=4
        )
        if pairwise is not None:
            value = pairwise_reference(
                pairwise, contrast, min_per_cell, reference_column
            )
            axis.axhline(
                value,
                color=reference_color,
                linestyle=(0, (4, 2)),
                linewidth=1,
                zorder=4,
            )
            row, _ = next(select_contrast(pairwise, contrast, min_per_cell))
            if row.get("min_w1_to_tie"):
                threshold = float(row["min_w1_to_tie"])
                if 0 < threshold <= budgets[-1]:
                    axis.scatter(
                        [threshold],
                        [0],
                        marker="D",
                        s=18,
                        color=reference_color,
                        zorder=6,
                    )
                    has_tie_markers = True
        axis.scatter(
            [0],
            [baseline],
            s=28,
            facecolor=bounds_color,
            edgecolor="white",
            linewidth=0.65,
            zorder=5,
            clip_on=False,
        )
        category_a, category_b = (CATEGORY_LABELS.get(name, name) for name in contrast)
        axis.set_title(f"{category_b} − {category_a}", fontsize=10.4, loc="left", pad=6)
        axis.grid(axis="y", color="#e1e9ed", linewidth=0.55, zorder=0)
        axis.tick_params(axis="both", labelsize=8, length=2.5)
        axis.spines[["top", "right"]].set_visible(False)

    if xmax:
        axes[0, 0].set_xlim(0, xmax * 1.015)
    figure.text(
        0.11,
        0.959,
        "Sensitivity to the response-count mix",
        fontsize=14,
        fontweight="bold",
        va="top",
    )
    figure.text(
        0.11,
        0.89,
        f"Empirical sensitivity envelopes with at least {min_per_cell} images per category in each shared cell",
        fontsize=8.5,
        va="top",
    )
    figure.supxlabel(
        "Transport budget (response-count units)", x=0.54, y=0.175, fontsize=9
    )
    figure.supylabel("Rank-score gap (B − A)", x=0.02, y=0.515, fontsize=9)
    handles = [
        Patch(
            facecolor=fill_color,
            edgecolor=bounds_color,
            linewidth=0.8,
            label="Sensitivity envelope",
        ),
        Line2D(
            [],
            [],
            color=bounds_color,
            marker="o",
            linestyle="None",
            markersize=4.5,
            label="Zero-budget baseline",
        ),
        Line2D([], [], color=zero_color, linestyle=(0, (1.3, 2.2)), label="Zero gap"),
    ]
    if pairwise is not None:
        handles.append(
            Line2D(
                [],
                [],
                color=reference_color,
                linestyle=(0, (4, 2)),
                label=reference_label,
            )
        )
    if has_tie_markers:
        handles.append(
            Line2D(
                [],
                [],
                color=reference_color,
                marker="D",
                linestyle="None",
                markersize=3.5,
                label="Minimum tie budget",
            )
        )
    figure.legend(
        handles=handles,
        ncol=len(handles),
        loc="lower left",
        bbox_to_anchor=(0.10, 0.085),
        frameon=False,
        handlelength=1.5,
        columnspacing=1.35,
        fontsize=7.6,
    )
    figure.text(
        0.11,
        0.044,
        "Bounds at marked budgets are exact. Shading summarizes sensitivity to the admissible reweightings.",
        fontsize=7.35,
        color="#425969",
    )
    figure.savefig(output, dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--min-per-cell", type=int, default=3)
    parser.add_argument("--contrast", nargs=2, action="append", metavar=("A", "B"))
    parser.add_argument("--pairwise", type=Path)
    parser.add_argument("--pairwise-gap-column", default="observed_gap")
    parser.add_argument("--pairwise-gap-label", default="Full-sample gap")
    parser.add_argument("--max-budget", type=float, default=1.0)
    args = parser.parse_args()
    if not math.isfinite(args.max_budget) or args.max_budget <= 0:
        parser.error("--max-budget must be positive and finite")
    contrasts = tuple(map(tuple, args.contrast)) if args.contrast else DEFAULT_CONTRASTS
    references = read_csv(args.pairwise) if args.pairwise else None
    plot_profiles(
        read_csv(args.profiles),
        args.output,
        contrasts,
        args.min_per_cell,
        references,
        args.pairwise_gap_column,
        args.pairwise_gap_label,
        args.max_budget,
    )


if __name__ == "__main__":
    main()
