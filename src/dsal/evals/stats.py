"""Uncertainty for small eval sets: intervals on accuracy and on paired differences."""

from __future__ import annotations

import math

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def item_bootstrap(
    per_item: np.ndarray, n_boot: int = 5000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """CI for the mean of per-item scores (each item's score may be an average over seeds).

    Resampling items, not (item, seed) pairs, respects that seeds of one item are correlated.
    """
    per_item = np.asarray(per_item, dtype=float)
    if len(per_item) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_item), size=(n_boot, len(per_item)))
    means = per_item[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """Difference b - a over the same items, with CI and the share of resamples where b <= a."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return {
        "diff": float(d.mean()),
        "lo": float(np.quantile(means, alpha / 2)),
        "hi": float(np.quantile(means, 1 - alpha / 2)),
        "p_not_better": float((means <= 0).mean()),
    }


def mcnemar_exact(b_only: int, a_only: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts."""
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def corrected_prevalence(observed: float, tpr: float, tnr: float) -> float:
    """Rogan-Gladen correction of a rate measured by an imperfect judge."""
    denom = tpr + tnr - 1
    if denom <= 0:
        return float("nan")
    return float(min(1.0, max(0.0, (observed + tnr - 1) / denom)))
