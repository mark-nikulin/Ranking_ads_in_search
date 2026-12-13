import numpy as np
import pandas as pd

from model import make_ranker, make_regressor


def tiny_training_frame():
    rng = np.random.RandomState(42)
    features = pd.DataFrame({"first": rng.rand(60), "second": rng.rand(60)})
    target = np.where(features["first"] > 0.8, 3, np.where(features["first"] > 0.5, 1, 0))
    return features, target, np.array([30, 30])


def test_regressor_predicts_finite_scores():
    features, target, _ = tiny_training_frame()
    model = make_regressor(n_estimators=5)
    model.fit(features, target)
    predictions = model.predict(features)
    assert predictions.shape == (60,)
    assert np.isfinite(predictions).all()


def test_ranker_predicts_finite_scores():
    features, target, groups = tiny_training_frame()
    model = make_ranker(n_estimators=5)
    model.fit(features, target, group=groups)
    predictions = model.predict(features)
    assert predictions.shape == (60,)
    assert np.isfinite(predictions).all()
