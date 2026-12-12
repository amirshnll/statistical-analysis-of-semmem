from itertools import combinations

import numpy as np
import pandas as pd

BOOTSTRAP_REPLICATES = 50_000
BOOTSTRAP_SEED = 68142
FAMILY_ALPHA = 0.05
SCORE_ATOL = 1e-8
METRICS = ("mean_rank", "iqr_rank", "p90_rank")


def _statistics(ranks, weights):
    q25, q75, p90 = np.quantile(ranks, [0.25, 0.75, 0.90], axis=-1)
    sum_weights = weights.sum(axis=-1)
    weighted_sum = (ranks * weights).sum(axis=-1)
    return {
        "mean_rank": ranks.mean(axis=-1),
        "iqr_rank": q75 - q25,
        "p90_rank": p90,
        "sum_weights": sum_weights,
        "weighted_sum": weighted_sum,
        "weighted_mean_rank": weighted_sum / sum_weights,
    }


def _bootstrap(ranks, weights, generator, replicates):
    batches = []
    for offset in range(0, replicates, 1_000):
        size = min(1_000, replicates - offset)
        indices = generator.integers(len(ranks), size=(size, len(ranks)))
        batches.append(_statistics(ranks[indices], weights[indices]))
    return {
        metric: np.concatenate([batch[metric] for batch in batches])
        for metric in batches[0]
    }


def _interval(draws, family_size):
    tail = FAMILY_ALPHA / (2 * family_size)
    return np.quantile(draws, [tail, 1 - tail])


def _score_definition_audit(df, ranks, weights):
    hits = df["h"].to_numpy(dtype=float)
    false_alarms = df["f"].to_numpy(dtype=float)
    positive = np.isfinite(weights) & (weights > 0)
    valid_counts = np.ones(len(df), dtype=bool)
    for values in (hits, false_alarms, weights):
        valid_counts &= (
            np.isfinite(values) & (values >= 0) & (values == np.floor(values))
        )
    count_identity = valid_counts & (weights == hits + false_alarms)
    expected = np.divide(hits, weights, out=np.full(len(df), np.nan), where=positive)
    finite = np.isfinite(ranks) & np.isfinite(expected)
    valid_ratio = valid_counts & finite
    valid_score = finite & np.isclose(ranks, expected, rtol=0, atol=SCORE_ATOL)
    return {
        "n_images": len(df),
        "rows_with_nonnegative_integer_counts": int(valid_counts.sum()),
        "rows_with_positive_response_count": int(positive.sum()),
        "rows_with_rank_between_zero_and_one": int(((ranks >= 0) & (ranks <= 1)).sum()),
        "rows_with_n_resp_equal_to_h_plus_f": int(count_identity.sum()),
        "rows_with_rank_equal_to_h_over_n_resp": int((valid_ratio & valid_score).sum()),
        "max_absolute_rank_formula_error": max(
            abs(ranks[finite] - expected[finite]), default=np.nan
        ),
        "rank_formula_absolute_tolerance": SCORE_ATOL,
    }


def _contrasts(group_stats, draws, interval_settings):
    pairs = list(combinations(group_stats, 2))
    rows = []
    for metric in METRICS:
        for first, second in pairs:
            sample = draws[second][metric] - draws[first][metric]
            lower, upper = _interval(sample, len(pairs))
            rows.append(
                {
                    "metric": metric,
                    "category_1": first,
                    "category_2": second,
                    "difference_2_minus_1": group_stats[second][metric]
                    - group_stats[first][metric],
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "family_size": len(pairs),
                    **interval_settings,
                }
            )
    return pd.DataFrame(rows)


def _decomposition(groups, group_stats, overall, total_count):
    total_weights = overall["sum_weights"]
    mean_weights = total_weights / total_count
    mean_rank = overall["mean_rank"]
    rows = []
    for name, (ranks, weights) in groups.items():
        group_mean_rank = group_stats[name]["mean_rank"]
        group_mean_weights = weights.mean()
        within = (
            np.dot(weights - group_mean_weights, ranks - group_mean_rank)
            / total_weights
        )
        between = (
            len(ranks)
            * (group_mean_weights - mean_weights)
            * (group_mean_rank - mean_rank)
        ) / total_weights
        rows.append(
            {
                "scope": "category",
                "category": name,
                "within_category_component": within,
                "between_category_component": between,
                "total_component": within + between,
            }
        )
    within = sum(row["within_category_component"] for row in rows)
    between = sum(row["between_category_component"] for row in rows)
    gap = within + between
    rows.append(
        {
            "scope": "overall",
            "category": "",
            "within_category_component": within,
            "between_category_component": between,
            "total_component": gap,
            "within_fraction_of_gap": within / gap if gap else np.nan,
            "between_fraction_of_gap": between / gap if gap else np.nan,
        }
    )
    return pd.DataFrame(rows)


def _explained_variance(groups, group_stats, overall, weight_by_responses):
    weight_key = "weighted_mean_rank" if weight_by_responses else "mean_rank"
    grand_mean = overall[weight_key]
    between = 0.0
    total = 0.0
    for name, (ranks, response_weights) in groups.items():
        weights = response_weights if weight_by_responses else np.ones_like(ranks)
        between += weights.sum() * (group_stats[name][weight_key] - grand_mean) ** 2
        total += np.dot(weights, np.square(ranks - grand_mean))
    return between / total if total else np.nan


def revision_tables(df, *, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    """Return descriptive estimates and category-stratified image bootstrap tables."""
    if replicates < 1:
        raise ValueError("bootstrap replicates must be positive")
    ranks = df["rank"].to_numpy(dtype=float)
    responses = df["n_resp"].to_numpy(dtype=float)
    hits = df["h"].to_numpy(dtype=float)
    audit = _score_definition_audit(df, ranks, responses)
    response_weights_valid = audit["rows_with_positive_response_count"] == len(df)
    if not response_weights_valid:
        responses = np.full(len(df), np.nan)

    generator = np.random.default_rng(seed)
    groups, estimates, draws, hits_by_group = {}, {}, {}, {}
    category = df["category"].to_numpy()
    for name in sorted(pd.unique(category), key=str):
        mask = category == name
        if not mask.any():
            continue
        group_ranks, group_weights = ranks[mask], responses[mask]
        groups[name] = (group_ranks, group_weights)
        estimates[name] = _statistics(group_ranks, group_weights)
        draws[name] = _bootstrap(group_ranks, group_weights, generator, replicates)
        hits_by_group[name] = hits[mask].sum()

    confidence = {
        "family_confidence": 1 - FAMILY_ALPHA,
        "interval_method": "stratified_image_percentile_bootstrap_bonferroni",
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
    }
    overall = _statistics(ranks, responses)
    resampled_weights = sum(group["sum_weights"] for group in draws.values())
    resampled_weighted_sum = sum(group["weighted_sum"] for group in draws.values())
    resampled_image_sum = sum(
        draws[name]["mean_rank"] * len(group[0]) for name, group in groups.items()
    )
    resampled_overall_shift = (
        resampled_weighted_sum / resampled_weights - resampled_image_sum / len(ranks)
    )
    weight_family_size = len(groups) + 1
    pooled_available = (
        response_weights_valid
        and audit["rows_with_nonnegative_integer_counts"] == len(df)
        and audit["rows_with_n_resp_equal_to_h_plus_f"] == len(df)
    )
    distribution_rows, aggregation_rows = [], []
    scopes = [
        (
            "category",
            name,
            len(group[0]),
            estimates[name],
            draws[name]["weighted_mean_rank"] - draws[name]["mean_rank"],
            hits_by_group[name],
        )
        for name, group in groups.items()
    ]
    scopes.append(
        ("overall", "", len(ranks), overall, resampled_overall_shift, hits.sum())
    )
    for scope, name, size, estimate, sample, hit_sum in scopes:
        distribution_rows.append(
            {
                "scope": scope,
                "category": name,
                "n_images": size,
                **{metric: estimate[metric] for metric in METRICS},
            }
        )
        lower, upper = _interval(sample, weight_family_size)
        aggregation_rows.append(
            {
                "scope": scope,
                "category": name,
                "n_images": size,
                "image_mean_rank": estimate["mean_rank"],
                "response_weighted_mean_rank": estimate["weighted_mean_rank"],
                "pooled_hit_fraction": (
                    hit_sum / estimate["sum_weights"] if pooled_available else np.nan
                ),
                "response_weighted_minus_image_mean": estimate["weighted_mean_rank"]
                - estimate["mean_rank"],
                "ci_lower": lower,
                "ci_upper": upper,
                "family_size": weight_family_size,
                **confidence,
            }
        )
    for response_weighted, label in [(False, "image"), (True, "response")]:
        export_key = f"category_eta_squared_{label}"
        aggregation_rows[-1][export_key] = _explained_variance(
            groups, estimates, overall, response_weighted
        )

    return {
        "category_distribution_summary": pd.DataFrame(distribution_rows),
        "bootstrap_category_contrasts": _contrasts(estimates, draws, confidence),
        "aggregation_sensitivity": pd.DataFrame(aggregation_rows),
        "aggregation_gap_decomposition": _decomposition(
            groups, estimates, overall, len(ranks)
        ),
        "score_definition_audit": pd.DataFrame([audit]),
    }
