import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import susceptibility as sus


def _toy(n=480, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f: rng.normal(size=n) for f in sus.FACTORS})
    X["lithology"] = rng.integers(0, 3, n)
    y = (X["slope_deg"] + 0.5 * X["rainfall_mm"] + rng.normal(0, 0.7, n) > 0).astype(int).to_numpy()
    groups = np.repeat(np.arange(8), n // 8)
    return X, y, groups


def test_three_models_available():
    assert set(sus.models()) == {"Logistic regression", "Random forest", "Gradient boosting"}


def test_spatial_cv_learns_signal():
    X, y, g = _toy()
    for name, model in sus.models().items():
        aucs, oof = sus.spatial_cv(model, X, y, g, n_splits=4)
        assert aucs.mean() > 0.8, name
        assert not np.isnan(oof).any()


def test_blocks_never_shared_between_train_and_test():
    X, y, g = _toy()
    for tr, te in GroupKFold(n_splits=4).split(X, y, g):
        assert set(g[tr]).isdisjoint(set(g[te]))
