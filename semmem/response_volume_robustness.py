import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack
from scipy.stats import wasserstein_distance

MINIMUM_COUNTS = (2, 3, 4, 5)
BOOTSTRAP_REPLICATES = 20_000
SEED = 68142
ALPHA = 0.05
TOLERANCE = 1e-9
BUDGETS = (*np.linspace(0, 0.5, 21), 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def load_images(path):
    images = defaultdict(lambda: defaultdict(list))
    identifiers = set()
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not {"image", "category", "n_resp", "rank"} <= set(reader.fieldnames or []):
            raise ValueError("CSV must contain image, category, n_resp, and rank.")
        for line, row in enumerate(reader, 2):
            try:
                identifier = row["image"].strip()
                category = row["category"].strip()
                responses = int(row["n_resp"])
                score = float(row["rank"])
            except (TypeError, ValueError, AttributeError) as error:
                raise ValueError(f"Invalid record on CSV line {line}.") from error
            if not identifier or identifier in identifiers or not category:
                raise ValueError(
                    f"Missing identifier/category or duplicate image on line {line}."
                )
            if responses < 1 or not 0 <= score <= 1:
                raise ValueError(
                    f"Expected positive response count and a score in [0, 1] on line {line}."
                )
            identifiers.add(identifier)
            images[category][responses].append(score)
    if len(images) < 2:
        raise ValueError("At least two image categories are required.")
    return images


class CountTransport:
    def __init__(self, counts, weights):
        self.weights = weights
        self.size = len(counts)
        self.cost = np.abs(counts[:, None] - counts[None, :]).ravel()
        variables = np.arange(self.size**2)
        self.source_totals = csr_matrix(
            (np.ones_like(variables), (variables // self.size, variables)),
            shape=(self.size, self.size**2),
        )

    @staticmethod
    def _checked_solution(solution):
        if not solution.success:
            raise RuntimeError(f"Transport optimization failed: {solution.message}")
        return solution

    def bounds(self, gap, budget):
        if budget == 0:
            baseline = float(self.weights @ gap)
            return baseline, baseline
        objective = np.tile(gap, self.size)
        solutions = []
        for sign in (1, -1):
            solution = self._checked_solution(
                linprog(
                    sign * objective,
                    A_ub=self.cost[None, :],
                    b_ub=[budget],
                    A_eq=self.source_totals,
                    b_eq=self.weights,
                    method="highs",
                )
            )
            solutions.append(sign * solution.fun)
        return tuple(solutions)

    def tie_plan(self, gap):
        if gap.min() > TOLERANCE or gap.max() < -TOLERANCE:
            return None
        if abs(self.weights @ gap) <= TOLERANCE:
            return np.diag(self.weights)
        solution = self._checked_solution(
            linprog(
                self.cost,
                A_eq=vstack([self.source_totals, csr_matrix(np.tile(gap, self.size))]),
                b_eq=np.append(self.weights, 0),
                method="highs",
            )
        )
        return solution.x.reshape(self.size, self.size)


def bootstrap_common_means(groups, weights, repetitions, generator):
    simulations = np.zeros((len(groups), repetitions))
    for group_index, group in enumerate(groups):
        for values, weight in zip(group, weights):
            sampled = generator.choice(
                values, size=(repetitions, len(values)), replace=True
            )
            simulations[group_index] += weight * sampled.mean(axis=1)
    return simulations


def write_rows(path, rows, columns=None):
    columns = columns if columns is not None else list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def analyze(data, output, minimums=MINIMUM_COUNTS, repetitions=BOOTSTRAP_REPLICATES):
    images = load_images(data)
    names = sorted(images)
    pairs = list(combinations(range(len(names)), 2))
    tail = ALPHA / (2 * len(pairs))
    raw_means = np.array(
        [np.mean(np.concatenate(list(images[name].values()))) for name in names]
    )
    categories, cells, comparisons, profiles, moves = [], [], [], [], []
    for minimum in minimums:
        counts = np.array(
            sorted(
                n
                for n, scores in images[names[0]].items()
                if len(scores) >= minimum
                and all(len(images[name].get(n, [])) >= minimum for name in names)
            )
        )
        if not counts.size:
            raise ValueError(
                f"No response count has {minimum} or more images in every category."
            )
        groups = [[np.array(images[name][n]) for n in counts] for name in names]
        sample_sizes = np.array([[len(cell) for cell in group] for group in groups])
        weights = sample_sizes.sum(axis=0) / sample_sizes.sum()
        means = np.array([[cell.mean() for cell in group] for group in groups])
        observed_weights = sample_sizes / sample_sizes.sum(axis=1, keepdims=True)
        restricted_means = (means * observed_weights).sum(axis=1)
        standardized_means = means @ weights
        simulations = bootstrap_common_means(
            groups, weights, repetitions, np.random.default_rng(SEED)
        )
        transport = CountTransport(counts, weights)
        for group, name in enumerate(names):
            categories.append(
                dict(
                    min_per_cell=minimum,
                    category=name,
                    total_images=sum(map(len, images[name].values())),
                    retained_images=sample_sizes[group].sum(),
                    retained_count_values=len(counts),
                    full_mean=raw_means[group],
                    restricted_mean=restricted_means[group],
                    standardized_mean=standardized_means[group],
                    count_mix_distance_to_pooled=wasserstein_distance(
                        counts, counts, observed_weights[group], weights
                    ),
                )
            )
            for index, count in enumerate(counts):
                cells.append(
                    dict(
                        min_per_cell=minimum,
                        category=name,
                        n_resp=count,
                        images=sample_sizes[group, index],
                        mean_rank=means[group, index],
                        observed_weight=observed_weights[group, index],
                        shared_weight=weights[index],
                    )
                )

        for first, second in pairs:
            gap = means[second] - means[first]
            baseline = float(weights @ gap)
            lower_ci, upper_ci = np.quantile(
                simulations[second] - simulations[first], [tail, 1 - tail]
            )
            plan = transport.tie_plan(gap)
            tie_cost = None
            if plan is not None:
                tie_cost = float(transport.cost @ plan.ravel())
                if not np.allclose(plan.sum(axis=1), weights, rtol=0, atol=1e-8):
                    raise RuntimeError("Tie plan does not conserve source mass.")
                if abs(plan.sum(axis=0) @ gap) > 1e-7:
                    raise RuntimeError("Tie plan does not erase the standardized gap.")
                for start, finish in zip(*np.where(plan > TOLERANCE)):
                    if start != finish:
                        mass = plan[start, finish]
                        moves.append(
                            dict(
                                min_per_cell=minimum,
                                category_a=names[first],
                                category_b=names[second],
                                from_n_resp=counts[start],
                                to_n_resp=counts[finish],
                                moved_weight=mass,
                                transport_cost=mass
                                * abs(counts[start] - counts[finish]),
                                gap_change=mass * (gap[finish] - gap[start]),
                            )
                        )
            comparisons.append(
                dict(
                    min_per_cell=minimum,
                    category_a=names[first],
                    category_b=names[second],
                    full_gap=raw_means[second] - raw_means[first],
                    restricted_gap=restricted_means[second] - restricted_means[first],
                    standardized_gap=baseline,
                    simultaneous_ci_lower=lower_ci,
                    simultaneous_ci_upper=upper_ci,
                    min_w1_to_tie=tie_cost,
                    min_conditional_gap=gap.min(),
                    max_conditional_gap=gap.max(),
                    both_signs_possible=bool(
                        gap.min() < -TOLERANCE and gap.max() > TOLERANCE
                    ),
                    bootstrap_replicates=repetitions,
                    seed=SEED,
                    family_size=len(pairs),
                )
            )
            for budget in BUDGETS:
                lower, upper = transport.bounds(gap, budget)
                profiles.append(
                    dict(
                        min_per_cell=minimum,
                        category_a=names[first],
                        category_b=names[second],
                        budget=budget,
                        lower_gap=lower,
                        upper_gap=upper,
                    )
                )

    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "category_means.csv", categories)
    write_rows(output / "shared_count_cells.csv", cells)
    write_rows(output / "pairwise.csv", comparisons)
    write_rows(output / "profiles.csv", profiles)
    write_rows(
        output / "tie_transport_plans.csv",
        moves,
        columns=[
            "min_per_cell",
            "category_a",
            "category_b",
            "from_n_resp",
            "to_n_resp",
            "moved_weight",
            "transport_cost",
            "gap_change",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="SemMem-format CSV with one row per image"
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--min-per-cell", type=int, nargs="+", default=MINIMUM_COUNTS)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_REPLICATES)
    args = parser.parse_args()
    if args.bootstrap < 1 or min(args.min_per_cell) < 2:
        parser.error(
            "Use a positive bootstrap count and a per-cell minimum of at least two."
        )
    analyze(args.data, args.out, sorted(set(args.min_per_cell)), args.bootstrap)
    print(f"Wrote analysis results to {args.out}")


if __name__ == "__main__":
    main()
