import numpy as np
import pytest

from dsal.stats import (
    corrected_prevalence,
    item_bootstrap,
    mcnemar_exact,
    paired_bootstrap_diff,
    wilson,
)


def test_wilson_interval():
    lo, hi = wilson(8, 10)
    assert 0.44 < lo < 0.5 and 0.94 < hi < 0.97
    assert wilson(0, 0) == (0.0, 0.0)


def test_item_bootstrap_brackets_the_mean():
    lo, hi = item_bootstrap(np.array([1.0] * 8 + [0.0] * 2))
    assert lo < 0.8 < hi


def test_paired_difference():
    a, b = np.zeros(20), np.ones(20)
    d = paired_bootstrap_diff(a, b)
    assert d["diff"] == 1.0 and d["lo"] == 1.0 and d["p_not_better"] == 0.0


@pytest.mark.parametrize("n_boot,alpha", [(0, 0.05), (-1, 0.05), (10, 0), (10, 1)])
def test_item_bootstrap_rejects_invalid_resampling_parameters(n_boot, alpha):
    with pytest.raises(ValueError):
        item_bootstrap(np.array([1.0]), n_boot=n_boot, alpha=alpha)


def test_bootstraps_reject_invalid_samples():
    with pytest.raises(ValueError, match="equal length"):
        paired_bootstrap_diff(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="non-empty"):
        paired_bootstrap_diff(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="finite"):
        item_bootstrap(np.array([np.nan]))


def test_mcnemar_and_prevalence_correction():
    assert mcnemar_exact(10, 0) < 0.01 and mcnemar_exact(3, 3) == 1.0
    assert abs(corrected_prevalence(0.2, tpr=0.9, tnr=0.95) - 0.1765) < 1e-3


@pytest.mark.parametrize(
    "k,n,z", [(-1, 10, 1.96), (11, 10, 1.96), (1.5, 10, 1.96), (0, -1, 1.96), (1, 10, 0)]
)
def test_wilson_rejects_invalid_counts_and_z(k, n, z):
    with pytest.raises(ValueError):
        wilson(k, n, z)


@pytest.mark.parametrize("b_only,a_only", [(-1, 0), (0, 1.5), (True, 1)])
def test_mcnemar_rejects_invalid_counts(b_only, a_only):
    with pytest.raises(ValueError):
        mcnemar_exact(b_only, a_only)


@pytest.mark.parametrize(
    "observed,tpr,tnr", [(-0.1, 0.9, 0.9), (0.5, 1.1, 0.9), (0.5, 0.9, float("nan"))]
)
def test_prevalence_correction_rejects_invalid_rates(observed, tpr, tnr):
    with pytest.raises(ValueError):
        corrected_prevalence(observed, tpr, tnr)
