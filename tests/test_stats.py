"""Unit tests for cluster bootstrap and Holm-Bonferroni correction."""

from src.eval.stats import cluster_bootstrap_ci, holm_bonferroni


def test_cluster_bootstrap_ci_bounds() -> None:
    clusters = ["lec1"] * 10 + ["lec2"] * 10 + ["lec3"] * 10 + ["lec4"] * 10
    a = [0.9] * 40
    b = [0.7] * 40
    res = cluster_bootstrap_ci(clusters, a, b, n_boot=200, seed=42)
    assert abs(res["estimate"] - 0.2) < 1e-4
    assert res["ci_low"] <= res["estimate"] <= res["ci_high"]
    assert res["p_value"] == 0.0


def test_holm_bonferroni_monotonicity() -> None:
    res = holm_bonferroni([0.005, 0.04, 0.20], alpha=0.05)
    # 0.005 * 3 = 0.015 <= 0.05 (reject); 0.04 * 2 = 0.08 > 0.05 (not reject)
    assert res[0]["reject"] is True
    assert res[1]["reject"] is False
    assert res[2]["reject"] is False
    assert res[0]["p_holm"] <= res[1]["p_holm"] <= res[2]["p_holm"]
