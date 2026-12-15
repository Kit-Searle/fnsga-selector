from itertools import product

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fnsga_selector import FNSGA
from fnsga_selector._pareto import fronts


def test_exhaustive_front_matches_independent_fits():
    X, y = make_regression(n_samples=70, n_features=4, noise=8, random_state=11)
    selector = FNSGA(LinearRegression(), population_size=20, random_state=7)
    selector.fit(X, y)
    train, valid, train_y, valid_y = train_test_split(X, y, test_size=0.2, random_state=7)
    scores = {}
    for bits in product((False, True), repeat=4):
        indices = tuple(np.flatnonzero(bits))
        if indices:
            model = LinearRegression().fit(train[:, indices], train_y)
            scores[indices] = r2_score(valid_y, model.predict(valid[:, indices]))
    expected = {
        mask: score
        for mask, score in scores.items()
        if not any(
            other_score >= score
            and len(other) <= len(mask)
            and (other_score > score or len(other) < len(mask))
            for other, other_score in scores.items()
        )
    }
    assert {s.indices: s.score for s in selector.pareto_front_} == pytest.approx(expected)
    assert selector.n_evaluations_ == 15
    np.testing.assert_array_equal(selector.transform(X), X[:, selector.best_subset_.indices])


def test_nondominated_sort_handles_ties_and_negative_scores():
    rng = np.random.default_rng(91)
    values = rng.integers(-5, 6, size=(200, 2))
    remaining = set(range(len(values)))
    for front in fronts(values):
        expected = {
            i
            for i in remaining
            if not any(
                all(values[j] <= values[i]) and any(values[j] < values[i]) for j in remaining
            )
        }
        assert set(front) == expected
        remaining -= expected
    assert not remaining


@pytest.mark.parametrize("classification", [True, False])
def test_seeded_search(classification):
    if classification:
        X, y = make_classification(n_samples=80, n_features=12, random_state=11)
        estimator = make_pipeline(StandardScaler(), LogisticRegression())
    else:
        X, y = make_regression(n_samples=80, n_features=12, random_state=11)
        estimator = LinearRegression()
    selector = FNSGA(estimator, population_size=8, generations=3, random_state=123)
    first = selector.solve(X, y)
    assert first is selector.pareto_front_
    assert all(s.indices and np.isfinite(s.score) for s in first)
    assert selector.n_evaluations_ <= 32
    assert selector.n_evaluations_ > 1
    assert not any(
        a.score > b.score
        and len(a.indices) <= len(b.indices)
        or a.score >= b.score
        and len(a.indices) < len(b.indices)
        for a in first
        for b in first
    )
    pipeline_selector = clone(selector)
    assert pipeline_selector.fit(X, y) is pipeline_selector
    assert pipeline_selector.pareto_front_ == first


def test_constant_score_and_single_column():
    X, y = make_regression(n_features=5, n_samples=50, random_state=13)
    selector = FNSGA(
        DummyRegressor(),
        population_size=6,
        generations=2,
        random_state=5,
        search_options={
            "crossover_prob": 0,
            "mutation_prob": 0,
        },
    )
    result = selector.fit_transform(X, y)
    assert result.shape[1] == 1
    selector.fit(X[:, :1], y)
    assert selector.best_subset_.indices == (0,)
    assert selector.n_evaluations_ == 1


def test_scorer_is_cloned_and_loss_is_maximized():
    X, y = make_regression(n_samples=60, n_features=6, noise=5, random_state=0)
    regressor = LinearRegression()
    selector = FNSGA(
        regressor,
        scoring="neg_mean_absolute_error",
        population_size=9,
        generations=3,
        random_state=1,
    )
    pipeline = make_pipeline(selector, LinearRegression())
    pipeline.fit(X, y)
    assert all(s.score <= 0 for s in selector.pareto_front_)
    assert selector.best_subset_.score == max(s.score for s in selector.pareto_front_)
    assert pipeline.predict(X[:3]).shape == (3,)
    assert not hasattr(regressor, "coef_")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"population_size": 1}, "population_size"),
        ({"generations": 1.5}, "generations"),
        ({"algorithm": "random"}, "algorithm"),
        ({"search_options": {"k": 10}}, "search_options"),
        ({"search_options": {"ls_start": 0}}, "ls_start"),
        ({"validation_size": 1}, "validation_size"),
        ({"preset": "typo"}, "preset"),
    ],
)
def test_invalid_parameters(kwargs, message):
    X, y = make_regression(n_samples=40, n_features=3, random_state=4)
    with pytest.raises(ValueError, match=message):
        FNSGA(LinearRegression(), **kwargs).fit(X, y)


def test_ties_and_failed_refit():
    X, y = make_regression(n_samples=40, n_features=3, random_state=4)
    selector = FNSGA(DummyRegressor(), random_state=4).fit(X, y)
    assert [s.indices for s in selector.pareto_front_] == [(0,), (1,), (2,)]
    assert selector.best_subset_.indices == (0,)
    selector.set_params(scoring=lambda est, X, y: float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        selector.fit(X, y)
    with pytest.raises(NotFittedError):
        selector.transform(X)
