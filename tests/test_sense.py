import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from FNSGA import FNSGA


def test_exact_front_honors_direction_and_exports_raw_metric():
    X = np.tile([1, 2, 4], (40, 1))
    y = np.arange(len(X))
    scores = {1: 4, 2: 4, 4: 6, 3: 2, 5: 6, 6: 5, 7: -1}
    selector = FNSGA(
        fit_model=lambda X, y: int(X[0].sum()),
        task="regression",
        scoring=lambda key, X, y: scores[key],
        sense="minimise",
        random_state=3,
    ).fit(X, y)
    assert [(s.indices, s.score) for s in selector.pareto_front_] == [
        ((0,), 4),
        ((1,), 4),
        ((0, 1), 2),
        ((0, 1, 2), -1),
    ]
    assert selector.best_subset_.score == -1
    np.testing.assert_array_equal(selector.get_support(indices=True), [0, 1, 2])
    # Changing the next fit's parameters must not reinterpret an existing result.
    selector.set_params(sense="maximize")
    table = selector.to_dataframe()
    assert table.sense.tolist() == ["min"] * 4
    assert table.score_objective.tolist() == table.validation_score.tolist() == [4, 4, 2, -1]
    assert table.neg_validation_score.tolist() == [-4, -4, -2, 1]
    assert table.selected.tolist() == [False, False, False, True]
    selector.fit(X, y)
    assert [(s.indices, s.score) for s in selector.pareto_front_] == [((2,), 6)]
    assert selector.to_dataframe().score_objective.item() == -6


def test_evolution_visits_same_masks_for_min_loss_and_max_negative_loss():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(100, 12))
    y = 2 * X[:, 1] + X[:, 3] + rng.normal(size=100)

    def run(sense, multiplier):
        visited = []

        def score(model, valid, target):
            visited.append(tuple(valid[0]))
            return multiplier * mean_absolute_error(target, model.predict(valid))

        selector = FNSGA(
            LinearRegression(),
            scoring=score,
            sense=sense,
            random_state=18,
            population_size=16,
            generations=5,
            search_options={"ls_start": 0.5, "ls_end": 0.75},
        ).fit(X, y)
        return selector, visited

    low, low_visited = run("min", 1)
    high, high_visited = run("max", -1)
    assert len(low_visited) > low.population_size
    assert low_visited == high_visited
    assert low.best_subset_.indices == high.best_subset_.indices
    assert [s.indices for s in low.pareto_front_] == [s.indices for s in high.pareto_front_]
    np.testing.assert_allclose(
        low.to_dataframe().score_objective, high.to_dataframe().score_objective
    )
    assert low.best_subset_.score == -high.best_subset_.score
    assert low.best_subset_.score == min(s.score for s in low.pareto_front_)


@pytest.mark.parametrize("sense", [None, "up", 1])
def test_invalid_sense(sense):
    with pytest.raises(ValueError, match="sense"):
        FNSGA(LinearRegression(), sense=sense).fit([[0], [1]], [0, 1])


def test_selector_saved_before_sense_defaults_to_max():
    X = np.arange(40).reshape(20, 2)
    fitted = FNSGA(LinearRegression(), random_state=5).fit(X, X[:, 0])
    del fitted.sense, fitted.sense_
    restored = pickle.loads(pickle.dumps(fitted))
    assert clone(restored).sense == restored.sense_ == "max"
    assert (
        restored.to_dataframe().score_objective == restored.to_dataframe().neg_validation_score
    ).all()
