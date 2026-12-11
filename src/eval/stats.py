"""Phase 4 (Step 4.3): Lecture-level cluster bootstrap CIs and Holm-Bonferroni correction (F12)."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def cluster_bootstrap_ci(
    clusters: Sequence[str],
    values_a: Sequence[float],
    values_b: Sequence[float] | None = None,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute 95% cluster-bootstrap CI (resampling by lecture/rec_id).

    If values_b is provided, computes paired difference (values_a - values_b)
    and a two-sided bootstrap p-value against 0.
    """
    clusters_arr = np.asarray(clusters)
    a_arr = np.asarray(values_a, dtype=np.float64)
    diff_arr = a_arr - np.asarray(values_b, dtype=np.float64) if values_b is not None else a_arr

    unique_clusters = np.unique(clusters_arr)
    cluster_indices = [np.where(clusters_arr == c)[0] for c in unique_clusters]
    k = len(cluster_indices)

    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, k, size=k)
        idx = np.concatenate([cluster_indices[i] for i in chosen])
        boot_stats[b] = stat_fn(diff_arr[idx])

    point = float(stat_fn(diff_arr))
    lo = float(np.percentile(boot_stats, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0)))
    out = {"estimate": round(point, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
    if values_b is not None:
        p_pos = float(np.mean(boot_stats >= 0.0))
        p_neg = float(np.mean(boot_stats <= 0.0))
        out["p_value"] = round(min(1.0, 2.0 * min(p_pos, p_neg)), 4)
    return out


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[dict[str, float | bool]]:
    """Apply Holm-Bonferroni step-down correction to a family of p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    rejected = [False] * m

    running_max = 0.0
    still_rejecting = True
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 4)
        thresh = alpha / (m - rank)
        if still_rejecting and p <= thresh:
            rejected[orig_idx] = True
        else:
            still_rejecting = False

    return [
        {"p_raw": round(p, 4), "p_holm": adjusted[i], "reject": rejected[i]}
        for i, p in enumerate(p_values)
    ]
