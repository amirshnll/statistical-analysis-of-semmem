import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import numpy as np
from semmem import SemMemAnalyzer


def make_df():
    data = {
        "rank": [10, 12, 9, 20, 22, 19, 30, 28, 31],
        "category": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
        "h": [0.8, 0.7, 0.9, 0.6, 0.5, 0.55, 0.4, 0.35, 0.45],
        "f": [0.2, 0.25, 0.15, 0.3, 0.35, 0.32, 0.4, 0.45, 0.38],
        "n_resp": [100, 95, 105, 90, 85, 88, 70, 75, 72],
    }
    return pd.DataFrame(data)


def test_descriptive_and_group_stats():
    df = make_df()
    analyzer = SemMemAnalyzer(df)
    overall = analyzer.descriptive_stats_overall()
    assert int(overall["count"]) == len(df)
    group_stats = analyzer.group_stats_by_category()
    assert set(group_stats.columns) == {"count", "mean", "std", "min", "max"}
    assert set(group_stats.index) == set(["A", "B", "C"])


def test_normality_tests():
    df = make_df()
    analyzer = SemMemAnalyzer(df)
    w, p = analyzer.shapiro_overall()
    assert isinstance(w, float) and isinstance(p, float)
    per_cat = analyzer.shapiro_per_category()
    assert all(len(t) == 3 for t in per_cat)


def test_anova_and_kruskal():
    df = make_df()
    analyzer = SemMemAnalyzer(df)
    anova = analyzer.anova_rank_by_category()
    assert "C(category)" in anova.index or "C(category)" in anova.columns
    h, p = analyzer.kruskal_by_category()
    assert isinstance(h, float) and isinstance(p, float)


def test_pairwise():
    df = make_df()
    analyzer = SemMemAnalyzer(df)
    pairwise = analyzer.pairwise_comparisons()
    assert set(pairwise.columns) == {
        "pair",
        "t_test_p",
        "t_test_p_holm",
        "mannwhitney_p",
        "mannwhitney_p_holm",
    }
    assert len(pairwise) == 3


def test_correlations_and_matrix():
    df = make_df()
    analyzer = SemMemAnalyzer(df)
    corr_list = analyzer.correlations()
    assert len(corr_list) == 3
    for item in corr_list:
        assert {
            "variable",
            "spearman_rho",
            "spearman_p",
            "pearson_r",
            "pearson_p",
        } <= set(item.keys())
    corr_matrix = analyzer.spearman_corr_matrix()
    assert set(corr_matrix.columns) == {"h", "f", "n_resp", "rank"}


def test_plotting(tmp_path):
    df = make_df()
    analyzer = SemMemAnalyzer(df)
    out_dir = tmp_path / "outputs"
    p1 = analyzer.plot_hist_rank(str(out_dir))
    p2 = analyzer.plot_boxplot_rank_overall(str(out_dir))
    p3 = analyzer.plot_boxplot_rank_by_category(str(out_dir))
    p4 = analyzer.plot_violin_rank_by_category(str(out_dir))
    p5 = analyzer.plot_scatter("h", str(out_dir), "scatter_h_rank.png", "h (hits)")
    p6 = analyzer.plot_scatter(
        "f", str(out_dir), "scatter_f_rank.png", "f (false alarms)"
    )
    p7 = analyzer.plot_scatter(
        "n_resp", str(out_dir), "scatter_nresp_rank.png", "n_resp"
    )
    for p in [p1, p2, p3, p4, p5, p6, p7]:
        assert out_dir.joinpath(p.split(os.sep)[-1]).exists()
