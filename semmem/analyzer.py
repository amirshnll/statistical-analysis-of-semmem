import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import shapiro, spearmanr, pearsonr, kruskal, ttest_ind, mannwhitneyu
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests

from .statistical_comparisons import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    revision_tables,
)


class SemMemAnalyzer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    @classmethod
    def from_csv(cls, path: str) -> "SemMemAnalyzer":
        df = pd.read_csv(path)
        return cls(df)

    def categories(self) -> np.ndarray:
        return self.df["category"].unique()

    def descriptive_stats_overall(self) -> pd.Series:
        return self.df["rank"].describe()

    def group_stats_by_category(self) -> pd.DataFrame:
        return self.df.groupby("category")["rank"].agg(
            ["count", "mean", "std", "min", "max"]
        )

    def shapiro_overall(self) -> tuple:
        return shapiro(self.df["rank"])

    def shapiro_per_category(self, min_n: int = 3) -> list:
        out = []
        for c in self.categories():
            data_c = self.df[self.df["category"] == c]["rank"]
            if len(data_c) >= min_n:
                stat_c, p_c = shapiro(data_c)
                out.append((c, stat_c, p_c))
        return out

    def anova_rank_by_category(self) -> pd.DataFrame:
        model = ols("rank ~ C(category)", data=self.df).fit()
        return sm.stats.anova_lm(model, typ=2)

    def kruskal_by_category(self) -> tuple:
        groups = [
            self.df[self.df["category"] == c]["rank"].values for c in self.categories()
        ]
        return kruskal(*groups)

    def pairwise_comparisons(self) -> pd.DataFrame:
        pairs = []
        t_results = []
        mw_results = []
        cat_list = list(self.categories())
        for i in range(len(cat_list)):
            for j in range(i + 1, len(cat_list)):
                c1, c2 = cat_list[i], cat_list[j]
                data1 = self.df[self.df["category"] == c1]["rank"]
                data2 = self.df[self.df["category"] == c2]["rank"]
                t_stat, t_p = ttest_ind(data1, data2, equal_var=False)
                mw_stat, mw_p = mannwhitneyu(data1, data2, alternative="two-sided")
                pairs.append(f"{c1} vs {c2}")
                t_results.append(t_p)
                mw_results.append(mw_p)
        t_adj = multipletests(t_results, method="holm")[1] if len(t_results) else []
        mw_adj = multipletests(mw_results, method="holm")[1] if len(mw_results) else []
        return pd.DataFrame(
            {
                "pair": pairs,
                "t_test_p": t_results,
                "t_test_p_holm": t_adj,
                "mannwhitney_p": mw_results,
                "mannwhitney_p_holm": mw_adj,
            }
        )

    def correlations(self, cols=None) -> list:
        if cols is None:
            cols = ["h", "f", "n_resp"]
        out = []
        for col in cols:
            spearman_rho, spearman_p = spearmanr(self.df[col], self.df["rank"])
            pearson_r, pearson_p = pearsonr(self.df[col], self.df["rank"])
            out.append(
                {
                    "variable": col,
                    "spearman_rho": spearman_rho,
                    "spearman_p": spearman_p,
                    "pearson_r": pearson_r,
                    "pearson_p": pearson_p,
                }
            )
        return out

    def spearman_corr_matrix(self, cols=None) -> pd.DataFrame:
        if cols is None:
            cols = ["h", "f", "n_resp", "rank"]
        return self.df[cols].corr(method="spearman")

    def plot_hist_rank(self, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        plt.figure()
        plt.hist(self.df["rank"], bins=20, density=False)
        plt.xlabel("Memorability rank")
        plt.ylabel("Frequency")
        plt.title("Histogram of Memorability Scores (SemMem)")
        plt.tight_layout()
        path = os.path.join(output_dir, "hist_rank_overall.png")
        plt.savefig(path, dpi=300)
        return path

    def plot_boxplot_rank_overall(self, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        plt.figure()
        plt.boxplot(self.df["rank"])
        plt.ylabel("Memorability rank")
        plt.title("Boxplot of Memorability Scores (SemMem)")
        plt.tight_layout()
        path = os.path.join(output_dir, "boxplot_rank_overall.png")
        plt.savefig(path, dpi=300)
        return path

    def plot_boxplot_rank_by_category(self, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        cats = self.categories()
        plt.figure()
        data_per_cat = [self.df[self.df["category"] == c]["rank"] for c in cats]
        plt.boxplot(data_per_cat)
        plt.xticks(range(1, len(cats) + 1), cats)
        plt.ylabel("Memorability rank")
        plt.title("Boxplot of Memorability by Category")
        plt.tight_layout()
        path = os.path.join(output_dir, "boxplot_rank_by_category.png")
        plt.savefig(path, dpi=300)
        return path

    def plot_violin_rank_by_category(self, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        cats = self.categories()
        plt.figure()
        data_per_cat = [self.df[self.df["category"] == c]["rank"] for c in cats]
        plt.violinplot(data_per_cat, showmeans=True, showextrema=True)
        plt.xticks(range(1, len(cats) + 1), cats)
        plt.ylabel("Memorability rank")
        plt.title("Violin Plot of Memorability by Category")
        plt.tight_layout()
        path = os.path.join(output_dir, "violin_rank_by_category.png")
        plt.savefig(path, dpi=300)
        return path

    def plot_scatter(
        self, x_col: str, output_dir: str, filename: str, x_label: str
    ) -> str:
        os.makedirs(output_dir, exist_ok=True)
        plt.figure()
        plt.scatter(self.df[x_col], self.df["rank"])
        plt.xlabel(x_label)
        plt.ylabel("rank")
        plt.title(f"Scatter: {x_col} vs rank")
        plt.tight_layout()
        path = os.path.join(output_dir, filename)
        plt.savefig(path, dpi=300)
        return path

    def run_and_save(
        self,
        output_dir: str,
        *,
        bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED,
    ) -> dict:
        os.makedirs(output_dir, exist_ok=True)
        results = {}
        results["overall_stats"] = self.descriptive_stats_overall()
        results["group_stats"] = self.group_stats_by_category()
        results["group_stats"].to_csv(
            os.path.join(output_dir, "category_rank_stats.csv")
        )
        self.plot_hist_rank(output_dir)
        self.plot_boxplot_rank_overall(output_dir)
        self.plot_boxplot_rank_by_category(output_dir)
        self.plot_violin_rank_by_category(output_dir)
        sh_stat, sh_p = self.shapiro_overall()
        results["shapiro_overall"] = (sh_stat, sh_p)
        results["shapiro_per_category"] = self.shapiro_per_category()
        anova_table = self.anova_rank_by_category()
        results["anova"] = anova_table
        anova_table.to_csv(os.path.join(output_dir, "anova_rank_by_category.csv"))
        kw_stat, kw_p = self.kruskal_by_category()
        results["kruskal"] = (kw_stat, kw_p)
        pairwise_df = self.pairwise_comparisons()
        results["pairwise"] = pairwise_df
        pairwise_df.to_csv(
            os.path.join(output_dir, "pairwise_category_comparisons.csv"), index=False
        )
        corr_list = self.correlations()
        results["correlations"] = corr_list
        corr_matrix = self.spearman_corr_matrix()
        results["spearman_corr_matrix"] = corr_matrix
        corr_matrix.to_csv(os.path.join(output_dir, "spearman_corr_matrix.csv"))
        self.plot_scatter("h", output_dir, "scatter_h_rank.png", "h (hits)")
        self.plot_scatter("f", output_dir, "scatter_f_rank.png", "f (false alarms)")
        self.plot_scatter("n_resp", output_dir, "scatter_nresp_rank.png", "n_resp")
        anova_category = anova_table.loc["C(category)"]
        omnibus = pd.DataFrame(
            [
                {
                    "test": "One-way ANOVA",
                    "statistic": anova_category["F"],
                    "df": anova_category["df"],
                    "residual_df": anova_table.loc["Residual", "df"],
                    "p_value": anova_category["PR(>F)"],
                },
                {
                    "test": "Kruskal-Wallis",
                    "statistic": kw_stat,
                    "df": len(self.categories()) - 1,
                    "p_value": kw_p,
                },
            ]
        )
        normality = pd.DataFrame(
            [
                {"scope": "overall", "category": "", "w": sh_stat, "p_value": sh_p},
                *(
                    {"scope": "category", "category": name, "w": w, "p_value": p}
                    for name, w, p in results["shapiro_per_category"]
                ),
            ]
        )
        tables = revision_tables(
            self.df, replicates=bootstrap_replicates, seed=bootstrap_seed
        )
        tables.update(
            omnibus_category_tests=omnibus,
            normality_tests=normality,
            rank_correlations=pd.DataFrame(corr_list),
        )
        for name, table in tables.items():
            table.to_csv(os.path.join(output_dir, f"{name}.csv"), index=False)
        results.update(tables)
        return results
