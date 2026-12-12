import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from semmem import SemMemAnalyzer


def test_revision_outputs_reconcile_to_the_original_score(tmp_path):
    data = pd.DataFrame(
        {
            "category": ["A", "A", "A", "B", "B", "B"],
            "h": [6, 6, 5, 6, 7, 4],
            "f": [4, 6, 15, 2, 5, 12],
        }
    )
    data["n_resp"] = data["h"] + data["f"]
    data["rank"] = data["h"] / data["n_resp"]
    results = SemMemAnalyzer(data).run_and_save(
        str(tmp_path),
        bootstrap_replicates=200,
    )

    aggregation = results["aggregation_sensitivity"].iloc[-1]
    gap = results["aggregation_gap_decomposition"].iloc[-1]
    assert np.isclose(aggregation["image_mean_rank"], data["rank"].mean())
    assert np.isclose(
        aggregation["pooled_hit_fraction"], data["h"].sum() / data["n_resp"].sum()
    )
    assert np.isclose(
        aggregation["response_weighted_mean_rank"], aggregation["pooled_hit_fraction"]
    )
    assert np.isclose(
        gap["total_component"], aggregation["response_weighted_minus_image_mean"]
    )
    assert np.isclose(
        gap["total_component"],
        gap["within_category_component"] + gap["between_category_component"],
    )
    assert results["score_definition_audit"].iloc[0][
        "rows_with_rank_equal_to_h_over_n_resp"
    ] == len(data)

    contrasts = pd.read_csv(tmp_path / "bootstrap_category_contrasts.csv")
    assert set(contrasts["metric"]) == {"mean_rank", "iqr_rank", "p90_rank"}
    assert len(contrasts) == 3
    expected_mean_difference = data.groupby("category")["rank"].mean().diff()["B"]
    assert np.isclose(
        contrasts.loc[contrasts["metric"] == "mean_rank", "difference_2_minus_1"].iat[
            0
        ],
        expected_mean_difference,
    )
    rank_tests = pd.read_csv(tmp_path / "omnibus_category_tests.csv")
    assert np.isclose(
        rank_tests.loc[rank_tests["test"] == "Kruskal-Wallis", "p_value"].iat[0],
        results["kruskal"][1],
    )
