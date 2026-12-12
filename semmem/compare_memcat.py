import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .statistical_comparisons import BOOTSTRAP_SEED

DEFAULT_OUTPUT = Path("outputs/semmem-memcat")
BOOTSTRAP_REPLICATES = 20_000
EXACT_METHODS = {"exact_file", "exact_pixels"}
ACCEPTED_METHODS = EXACT_METHODS | {"verified_perceptual"}
MEMCAT_KEYS = ["memcat_category", "memcat_subcategory", "memcat_image_file"]
SCORES = {
    "uncorrected": "memcat_uncorrected",
    "false_alarm_corrected": "memcat_false_alarm_corrected",
}
METRICS = (
    "spearman",
    "pearson",
    "mean_signed_difference",
    "median_signed_difference",
    "mae",
)


def _read_columns(path, names):
    return pd.read_csv(path, usecols=names, dtype=str, keep_default_na=False)


def _basenames(values):
    return (
        values.str.strip()
        .str.replace("\\", "/", regex=False)
        .str.rsplit("/", n=1)
        .str[-1]
    )


def _unique(frame, keys, label):
    if frame[keys].eq("").any().any():
        raise ValueError(f"{label} has an empty image key")
    duplicated = frame.loc[frame.duplicated(keys, keep=False), keys]
    if not duplicated.empty:
        raise ValueError(
            f"{label} has duplicate image keys: {duplicated.head().to_dict('records')}"
        )


def _bounded_score(values, lower):
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.where(np.isfinite(numeric) & numeric.between(lower, 1))


def load_score_pairs(semmem_path, memcat_path, match_path):
    semmem = _read_columns(
        semmem_path, ["image", "category", "h", "f", "n_resp", "rank"]
    )
    semmem = semmem.add_prefix("semmem_")
    semmem["semmem_image"] = _basenames(semmem["semmem_image"])
    semmem["semmem_category"] = semmem["semmem_category"].str.strip()
    semmem["semmem_rank"] = _bounded_score(semmem["semmem_rank"], 0)
    _unique(semmem, ["semmem_image"], "SemMem manifest")
    if semmem["semmem_category"].eq("").any():
        raise ValueError("SemMem manifest has an empty category")

    memcat_names = {
        "category": "memcat_category",
        "subcategory": "memcat_subcategory",
        "image_file": "memcat_image_file",
        "H": "memcat_h",
        "FA": "memcat_fa",
        "n_resp": "memcat_n_resp",
        "memorability_wo_fa_correction": SCORES["uncorrected"],
        "memorability_w_fa_correction": SCORES["false_alarm_corrected"],
    }
    memcat = _read_columns(memcat_path, list(memcat_names)).rename(columns=memcat_names)
    memcat["memcat_image_file"] = _basenames(memcat["memcat_image_file"])
    for key in ("memcat_category", "memcat_subcategory"):
        memcat[key] = memcat[key].str.strip()
    memcat["memcat_uncorrected"] = _bounded_score(memcat["memcat_uncorrected"], 0)
    memcat["memcat_false_alarm_corrected"] = _bounded_score(
        memcat["memcat_false_alarm_corrected"], -1
    )
    _unique(memcat, MEMCAT_KEYS, "MemCat manifest")

    match_columns = [
        "semmem_image",
        "semmem_category",
        *MEMCAT_KEYS,
        "status",
        "method",
    ]
    matches = _read_columns(match_path, match_columns).rename(
        columns={"semmem_category": "matcher_semmem_category"}
    )
    for field in ("semmem_image", "memcat_image_file"):
        matches[field] = _basenames(matches[field])
    _unique(matches, ["semmem_image"], "Image match table")
    flagged = matches.loc[matches["status"].eq("matched")]
    unknown_images = flagged.loc[~flagged["semmem_image"].isin(semmem["semmem_image"])]
    if not unknown_images.empty:
        raise ValueError(
            f"{len(unknown_images)} verified matches have no SemMem manifest row"
        )
    unknown_methods = set(flagged["method"]) - ACCEPTED_METHODS
    if unknown_methods:
        raise ValueError(f"Unknown verified match methods: {sorted(unknown_methods)}")
    _unique(flagged, MEMCAT_KEYS, "Verified matches")

    linkage = semmem.merge(
        matches, on="semmem_image", how="left", validate="one_to_one"
    )
    candidates = linkage.loc[linkage["status"].eq("matched")]
    audit_candidates = candidates.merge(
        memcat, on=MEMCAT_KEYS, how="left", validate="one_to_one", indicator=True
    )
    paired = audit_candidates.loc[audit_candidates["_merge"].eq("both")].drop(
        columns="_merge"
    )
    paired = paired.sort_values("semmem_image").reset_index(drop=True)
    paired["same_manifest_category"] = paired["semmem_category"].eq(
        paired["memcat_category"]
    )
    for mode, score in SCORES.items():
        paired[f"signed_difference_{mode}"] = paired["semmem_rank"] - paired[score]
    return paired, linkage, audit_candidates


def _correlation(left, right):
    left_centered = left - left.mean(axis=-1, keepdims=True)
    right_centered = right - right.mean(axis=-1, keepdims=True)
    numerator = (left_centered * right_centered).sum(axis=-1)
    denominator = np.sqrt(
        (left_centered**2).sum(axis=-1) * (right_centered**2).sum(axis=-1)
    )
    correlations = np.full(np.shape(numerator), np.nan)
    variable = (np.ptp(left, axis=-1) > 0) & (np.ptp(right, axis=-1) > 0)
    return np.divide(
        numerator, denominator, out=correlations, where=variable & (denominator > 0)
    )


def _metrics(left, right):
    delta = left - right
    return {
        "spearman": _correlation(rankdata(left, axis=-1), rankdata(right, axis=-1)),
        "pearson": _correlation(left, right),
        "mean_signed_difference": delta.mean(axis=-1),
        "median_signed_difference": np.median(delta, axis=-1),
        "mae": np.abs(delta).mean(axis=-1),
    }


def _intervals(left, right, strata, replicates, seed):
    generator = np.random.default_rng(seed)
    draws = {metric: [] for metric in METRICS}
    for offset in range(0, replicates, 128):
        batch_size = min(128, replicates - offset)
        indices = np.concatenate(
            [
                positions[
                    generator.integers(
                        len(positions), size=(batch_size, len(positions))
                    )
                ]
                for positions in strata
            ],
            axis=1,
        )
        for metric, sample in _metrics(left[indices], right[indices]).items():
            draws[metric].append(sample)
    for metric, batches in draws.items():
        sample = np.concatenate(batches)
        finite = sample[np.isfinite(sample)]
        if len(finite) < 2:
            yield metric, (np.nan, np.nan, len(finite))
        else:
            lower, upper = np.quantile(finite, [0.025, 0.975])
            yield metric, (float(lower), float(upper), len(finite))


def summarize_pairs(paired, categories, replicates, seed):
    records = []
    for subset, pairs in (
        ("all_verified", paired),
        ("exact_only", paired[paired["method"].isin(EXACT_METHODS)]),
    ):
        groups = [("overall", "", pairs)]
        groups.extend(
            ("category", name, pairs[pairs["semmem_category"].eq(name)])
            for name in categories
        )
        for scope, category, group in groups:
            for mode, score in SCORES.items():
                valid = group[["semmem_rank", score, "semmem_category"]].dropna()
                left = valid["semmem_rank"].to_numpy()
                right = valid[score].to_numpy()
                strata = list(
                    valid.groupby("semmem_category", sort=True).indices.values()
                )
                estimates = _metrics(left, right) if len(valid) else {}
                intervals = (
                    dict(_intervals(left, right, strata, replicates, seed))
                    if len(valid) >= 2
                    else {}
                )
                for metric in METRICS:
                    lower, upper, n_finite = intervals.get(metric, (np.nan, np.nan, 0))
                    if metric in {"spearman", "pearson"} and len(valid) < 3:
                        lower, upper = np.nan, np.nan
                    records.append(
                        {
                            "subset": subset,
                            "scope": scope,
                            "semmem_category": category,
                            "memcat_score_definition": mode,
                            "metric": metric,
                            "estimate": float(estimates.get(metric, np.nan)),
                            "ci_lower": lower,
                            "ci_upper": upper,
                            "n_linked_images": len(group),
                            "n_scored_pairs": len(valid),
                            "n_bootstrap_finite": n_finite,
                            "bootstrap_replicates": replicates,
                            "bootstrap_seed": seed,
                            "confidence_level": 0.95,
                            "bootstrap_method": "paired_images_stratified_by_semmem_category",
                        }
                    )
    return pd.DataFrame(records)


def linkage_counts(paired, linkage, audit_candidates):
    records = []
    categories = sorted(linkage["semmem_category"].unique())
    for category in ["", *categories]:
        source = (
            linkage
            if not category
            else linkage[linkage["semmem_category"].eq(category)]
        )
        links = (
            paired if not category else paired[paired["semmem_category"].eq(category)]
        )
        audited = (
            audit_candidates
            if not category
            else audit_candidates[audit_candidates["semmem_category"].eq(category)]
        )
        reported = source["status"].fillna("missing_match_row")
        was_matched = reported.eq("matched")
        rank_matched = source.loc[was_matched, "semmem_rank"].dropna()
        rank_not_matched = source.loc[~was_matched, "semmem_rank"].dropna()
        record = {
            "scope": "category" if category else "overall",
            "semmem_category": category,
            "n_manifest_images": len(source),
            "n_verified_matches": int(was_matched.sum()),
            "n_ambiguous": int(reported.eq("ambiguous").sum()),
            "n_unmatched": int(reported.eq("unmatched").sum()),
            "n_missing_match_row": int(reported.eq("missing_match_row").sum()),
            "n_other_unverified_status": int(
                (
                    ~reported.isin(
                        {"matched", "ambiguous", "unmatched", "missing_match_row"}
                    )
                ).sum()
            ),
            "n_valid_semmem_ranks_matched": len(rank_matched),
            "n_valid_semmem_ranks_not_matched": len(rank_not_matched),
            "mean_semmem_rank_matched": rank_matched.mean(),
            "mean_semmem_rank_not_matched": rank_not_matched.mean(),
            "n_missing_memcat_manifest_row": int(
                audited["_merge"].eq("left_only").sum()
            ),
            "n_linked_images": len(links),
            "n_same_semantic_category": int(links["same_manifest_category"].sum()),
            "n_matcher_category_disagrees_with_manifest": int(
                (
                    audited["matcher_semmem_category"].ne(audited["semmem_category"])
                    & audited["matcher_semmem_category"].ne("")
                ).sum()
            ),
        }
        for method in sorted(ACCEPTED_METHODS):
            record[f"n_{method}"] = int(links["method"].eq(method).sum())
        for mode, score in SCORES.items():
            record[f"n_scored_pairs_{mode}"] = int(
                links[["semmem_rank", score]].notna().all(axis=1).sum()
            )
        records.append(record)
    return pd.DataFrame(records)


def high_score_overlap(paired):
    records = []
    for mode, score in SCORES.items():
        valid = paired[["semmem_rank", score, "semmem_category"]].dropna()
        left_cutoff = valid["semmem_rank"].quantile(0.8)
        right_cutoff = valid[score].quantile(0.8)
        left = valid["semmem_rank"] >= left_cutoff
        right = valid[score] >= right_cutoff
        indicators = valid[["semmem_category"]].assign(
            semmem_high=left, memcat_high=right
        )
        by_category = indicators.groupby("semmem_category").agg(
            semmem_high=("semmem_high", "sum"),
            memcat_high=("memcat_high", "sum"),
            images=("semmem_high", "size"),
        )
        expected = (
            by_category["semmem_high"]
            * by_category["memcat_high"]
            / by_category["images"]
        ).sum()
        records.append(
            {
                "memcat_score_definition": mode,
                "threshold_quantile": 0.8,
                "n_scored_pairs": len(valid),
                "semmem_threshold": left_cutoff,
                "memcat_threshold": right_cutoff,
                "n_semmem_high": int(left.sum()),
                "n_memcat_high": int(right.sum()),
                "n_high_in_both": int((left & right).sum()),
                "expected_overlap_under_categorywise_independence": float(expected),
            }
        )
    return pd.DataFrame(records)


def _format(value):
    return f"{value:.4f}" if np.isfinite(value) else "unavailable"


def comparison_report(summary, coverage):
    overall = coverage.iloc[0]
    lines = [
        "# Paired SemMem–MemCat score comparison",
        "",
        f"{overall['n_linked_images']} one-to-one image pairs were linked from "
        f"{overall['n_manifest_images']} SemMem manifest images. "
        f"{overall['n_ambiguous']} ambiguous image identities were excluded. "
        f"Mean SemMem rank was {_format(overall['mean_semmem_rank_matched'])} for "
        f"{int(overall['n_valid_semmem_ranks_matched'])} images with verified matches and "
        f"{_format(overall['mean_semmem_rank_not_matched'])} for "
        f"{int(overall['n_valid_semmem_ranks_not_matched'])} other images. "
        "Category-specific coverage and means are in score_linkage_summary.csv.",
        "",
        "| Matched subset | MemCat score | Image pairs | Spearman ρ | 95% CI for ρ | Pearson r | Mean SemMem − MemCat | MAE |",
        "|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for (subset, mode), scores in summary[summary["scope"].eq("overall")].groupby(
        ["subset", "memcat_score_definition"], sort=False
    ):
        scores = scores.set_index("metric")
        spearman = scores.loc["spearman"]
        lower, upper = (_format(spearman[key]) for key in ("ci_lower", "ci_upper"))
        value = lambda metric: _format(scores.at[metric, "estimate"])
        lines.append(
            f"| {subset} | {mode} | {int(spearman['n_scored_pairs'])} | "
            f"{value('spearman')} | [{lower}, {upper}] | {value('pearson')} | "
            f"{value('mean_signed_difference')} | {value('mae')} |"
        )
    lines += [
        "",
        "The primary comparison uses MemCat's published uncorrected hit fraction (H/n_resp). "
        "Its published false-alarm-corrected score ((H − FA)/n_resp) is a sensitivity check. "
        "SemMem rank follows h/n_resp, and its available table has n_resp = h + f. MemCat's "
        "recorded denominator and the response definitions may differ. Signed differences are "
        "SemMem minus MemCat on the published numerical scales.",
        "",
        "Each bootstrap draw resamples complete image pairs within each SemMem manifest "
        "category and recomputes average-tie ranks. Intervals are nominal 95% percentile "
        "intervals conditional on the verified matches and category counts. Category-specific "
        "analyses are exploratory. Exact-only estimates retain exact-file or decoded-pixel matches. "
        "Cross-category and all bootstrap details are in the CSVs.",
        "",
        "The comparison covers matching images, potentially including matched variants. "
        "Differences in the protocols, viewing conditions, response definitions and participant "
        "populations may contribute to score differences. These data cannot isolate a cultural "
        "effect, reconstruct participant-level dependence or establish generalization to unmatched images.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semmem", type=Path, default=Path("semmem-data.csv"))
    parser.add_argument("--memcat", type=Path, default=Path("memcat-data.csv"))
    parser.add_argument(
        "--matches", type=Path, default=DEFAULT_OUTPUT / "image_matches.csv"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least 2")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    paired, linkage, audit = load_score_pairs(args.semmem, args.memcat, args.matches)
    categories = sorted(linkage["semmem_category"].unique())
    summary = summarize_pairs(paired, categories, args.bootstrap, args.seed)
    coverage = linkage_counts(paired, linkage, audit)
    args.out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(args.out / "paired_scores.csv", index=False)
    summary.to_csv(args.out / "paired_summary.csv", index=False)
    coverage.to_csv(args.out / "score_linkage_summary.csv", index=False)
    high_score_overlap(paired).to_csv(args.out / "high_score_overlap.csv", index=False)
    (args.out / "paired_report.md").write_text(
        comparison_report(summary, coverage), encoding="utf-8"
    )
    print(f"Linked {len(paired)} verified image pairs and wrote analysis to {args.out}")


if __name__ == "__main__":
    main()
