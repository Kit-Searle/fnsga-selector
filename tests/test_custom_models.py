import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from fnsga_selector import FNSGA


def test_custom_training_and_scoring_are_isolated_and_cached():
    rng = np.random.default_rng(22)
    X = rng.normal(size=(60, 8))
    y = 2 * X[:, 2] - X[:, 5]
    train, valid = train_test_split(np.arange(len(y)), test_size=0.2, random_state=11)
    widths = []
    scored = set()

    def train_weights(features, target):
        np.testing.assert_array_equal(target, y[train])
        widths.append(features.shape[1])
        return np.linalg.lstsq(features, target, rcond=None)[0]

    def score_weights(weights, features, target):
        np.testing.assert_array_equal(target, y[valid])
        key = features.tobytes()
        assert key not in scored
        scored.add(key)
        return -np.mean(np.abs(features @ weights - target))

    selector = FNSGA(
        fit_model=train_weights,
        scoring=score_weights,
        task="regression",
        population_size=8,
        generations=3,
        random_state=11,
    ).fit(X, y)
    assert widths[0] == X.shape[1]  # Model-based seeding uses training rows only.
    assert selector.n_evaluations_ == len(scored) == len(widths) - 1
    assert selector.n_evaluations_ > selector.population_size
    for subset in selector.pareto_front_:
        cols = list(subset.indices)
        weights = np.linalg.lstsq(X[train][:, cols], y[train], rcond=None)[0]
        expected = -np.mean(np.abs(X[valid][:, cols] @ weights - y[valid]))
        assert subset.score == pytest.approx(expected)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_custom_predictor_default_metric_and_split(task):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 3))
    y = X[:, 0] if task == "regression" else np.where(X[:, 0] > 0, "up", "down")
    train, valid = train_test_split(
        np.arange(len(y)),
        test_size=0.2,
        random_state=7,
        stratify=y if task == "classification" else None,
    )

    class Predictor:
        def __init__(self, features, target):
            np.testing.assert_array_equal(target, y[train])

        def predict(self, features):
            if task == "regression":
                return features[:, 0]
            return np.where(features[:, 0] > 0, "up", "down")

    selector = FNSGA(fit_model=Predictor, task=task, random_state=7)
    fitted = clone(selector).fit(X, y)
    assert fitted.best_subset_.indices == (0,)
    assert fitted.best_subset_.score == pytest.approx(1)
    assert fitted.n_evaluations_ == 7
    np.testing.assert_array_equal(fitted.transform(X[valid]), X[valid, :1])


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({}, ValueError, "exactly one"),
        ({"fit_model": object, "estimator": LinearRegression()}, ValueError, "exactly one"),
        ({"fit_model": object}, ValueError, "task"),
        ({"fit_model": 1, "task": "regression"}, TypeError, "fit_model"),
        ({"fit_model": lambda X, y: 1, "task": "classification"}, TypeError, "predict"),
        ({"fit_model": object, "task": "regression", "scoring": "r2"}, TypeError, "scoring"),
        ({"estimator": LinearRegression(), "task": "classification"}, ValueError, "task"),
    ],
)
def test_custom_model_contract(kwargs, error, match):
    X = np.arange(60).reshape(30, 2)
    y = np.arange(30) % 2
    with pytest.raises(error, match=match):
        FNSGA(**kwargs).fit(X, y)
