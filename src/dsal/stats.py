"""Uncertainty for small eval sets: intervals on accuracy and on paired differences."""

from __future__ import annotations

import math

import numpy as np


def _validate_bootstrap(n_boot: int, alpha: float) -> None:
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot <= 0:
        raise ValueError("n_boot must be a positive integer")
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= n:
        raise ValueError("k must be an integer between 0 and n")
    if not math.isfinite(z) or z <= 0:
        raise ValueError("z must be finite and positive")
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
    _validate_bootstrap(n_boot, alpha)
    per_item = np.asarray(per_item, dtype=float)
    if len(per_item) == 0:
        return (0.0, 0.0)
    if not np.isfinite(per_item).all():
        raise ValueError("per_item must contain only finite scores")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_item), size=(n_boot, len(per_item)))
    means = per_item[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """Difference b - a over the same items, with CI and the share of resamples where b <= a."""
    _validate_bootstrap(n_boot, alpha)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) == 0:
        raise ValueError("a and b must be non-empty one-dimensional arrays of equal length")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("a and b must contain only finite scores")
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
    for name, count in (("b_only", b_only), ("a_only", a_only)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def corrected_prevalence(observed: float, tpr: float, tnr: float) -> float:
    """Rogan-Gladen correction of a rate measured by an imperfect judge."""
    for name, rate in (("observed", observed), ("tpr", tpr), ("tnr", tnr)):
        if not math.isfinite(rate) or not 0 <= rate <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    denom = tpr + tnr - 1
    if denom <= 0:
        return float("nan")
    return float(min(1.0, max(0.0, (observed + tnr - 1) / denom)))
