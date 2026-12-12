from semmem import SemMemAnalyzer

DATA_PATH = "semmem-data.csv"
OUTPUT_DIR = "outputs"


def main():
    analyzer = SemMemAnalyzer.from_csv(DATA_PATH)
    print("Columns:", analyzer.df.columns.tolist())
    print(analyzer.df.head())
    print("\n=== Descriptive statistics for rank (overall) ===")
    overall = analyzer.descriptive_stats_overall()
    print(overall)
    print("\n=== Descriptive statistics by category ===")
    group_stats = analyzer.group_stats_by_category()
    print(group_stats)
    results = analyzer.run_and_save(OUTPUT_DIR)
    print("\n=== Shapiro-Wilk test for normality (overall rank) ===")
    sh_stat, sh_p = results["shapiro_overall"]
    print(f"Shapiro-Wilk W={sh_stat:.4f}, p={sh_p:.4g}")
    print("\n=== Shapiro-Wilk normality per category ===")
    for c, stat_c, p_c in results["shapiro_per_category"]:
        print(f"{c}: W={stat_c:.4f}, p={p_c:.4g}")
    print("\n=== One-way ANOVA: rank ~ category ===")
    print(results["anova"])
    kw_stat, kw_p = results["kruskal"]
    print("\n=== Kruskal-Wallis test across categories ===")
    print(f"Kruskal-Wallis H={kw_stat:.4f}, p={kw_p:.4g}")
    print("\n=== Pairwise comparisons between categories ===")
    print(results["pairwise"])
    print("\n=== Correlations with rank ===")
    for item in results["correlations"]:
        print(f"\nVariable: {item['variable']}")
        print(f"  Spearman: rho={item['spearman_rho']:.4f}, p={item['spearman_p']:.4g}")
        print(f"  Pearson:  r={item['pearson_r']:.4f}, p={item['pearson_p']:.4g}")
    print("\n=== Spearman correlation matrix ===")
    print(results["spearman_corr_matrix"])
    print("\n=== Category means, interquartile ranges, and 90th percentiles ===")
    print(results["category_distribution_summary"].to_string(index=False))
    print("\n=== Sensitivity to response weighting ===")
    fields = [
        "scope",
        "category",
        "image_mean_rank",
        "response_weighted_mean_rank",
        "response_weighted_minus_image_mean",
        "ci_lower",
        "ci_upper",
        "category_eta_squared_image",
        "category_eta_squared_response",
    ]
    print(results["aggregation_sensitivity"][fields].to_string(index=False))
    print("\n=== Within- and between-category decomposition ===")
    print(results["aggregation_gap_decomposition"].to_string(index=False))
    print("\n=== Score definition audit ===")
    print(results["score_definition_audit"].iloc[0].to_string())
    print(
        f"\nWrote {len(results['bootstrap_category_contrasts'])} bootstrap contrasts to "
        f"{OUTPUT_DIR}/bootstrap_category_contrasts.csv"
    )


if __name__ == "__main__":
    main()
