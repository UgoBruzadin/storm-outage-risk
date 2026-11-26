import numpy as np
import pytest

pytest.importorskip("sdm")
from sklearn.metrics import average_precision_score  # noqa: E402

from ml.kumo_tabular import pr_auc_resamples_weighted  # noqa: E402
from ml.uncertainty import day_weights, pr_auc_resamples  # noqa: E402


def test_weighted_matches_unweighted_and_sklearn():
    rng = np.random.default_rng(0)
    n, days = 20_000, 40
    codes = rng.integers(0, days, n)
    y = (rng.random(n) < 0.02).astype(int)
    p = np.round(rng.random(n) + y * 0.3, 3)                     # ties included
    counts, _ = day_weights(np.arange(days), n=50)
    ones = np.ones(n)
    assert np.allclose(pr_auc_resamples_weighted(y, p, ones, codes, counts), pr_auc_resamples(y, p, codes, counts))
    w = np.where(y == 1, 1.0, rng.choice([1.0, 20.0], n))
    one = np.ones((1, days), dtype=int)                          # no resampling: the plain weighted score
    assert np.isclose(pr_auc_resamples_weighted(y, p, w, codes, one)[0], average_precision_score(y, p, sample_weight=w))
