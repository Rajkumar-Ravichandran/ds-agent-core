import numpy as np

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


def test_mcnemar_and_prevalence_correction():
    assert mcnemar_exact(10, 0) < 0.01 and mcnemar_exact(3, 3) == 1.0
    assert abs(corrected_prevalence(0.2, tpr=0.9, tnr=0.95) - 0.1765) < 1e-3
