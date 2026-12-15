import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from FNSGA import FNSGA


@pytest.mark.parametrize(("sense", "sign"), [("max", 1), ("min", -1)])
def test_full_dataset_returns_nondominated_subsets_from_every_generation(sense, sign):
    X = np.tile(np.arange(10), (48, 1))
    y = np.arange(len(X))
    train, valid = train_test_split(y, test_size=0.25, random_state=7)
    observed = {}

    def fit_columns(columns, targets):
        np.testing.assert_array_equal(targets, train)
        return tuple(map(int, columns[0]))

    def score(columns, valid_columns, targets):
        np.testing.assert_array_equal(targets, valid)
        np.testing.assert_array_equal(valid_columns[0], columns)
        # Each added feature improves the metric at the expense of subset size.
        observed[columns] = sign * len(columns)
        return observed[columns]

    selector = FNSGA(
        fit_model=fit_columns,
        task="regression",
        scoring=score,
        sense=sense,
        validation_size=0.25,
        random_state=7,
        population_size=6,
        generations=5,
    )
    front = selector.solve(X, y)
    assert len(observed) == selector.n_evaluations_ > selector.population_size
    assert {s.indices: s.score for s in front} == observed
    table = selector.to_dataframe()
    assert dict(zip(map(tuple, table.feature_indices), table.validation_score)) == observed


def test_pareto_selection_uses_held_out_scores():
    train, valid = train_test_split(np.arange(40), test_size=0.2, random_state=11)
    factorial = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    X = np.empty((40, 2))
    X[train] = np.tile(factorial, (8, 1))
    X[valid] = np.tile(factorial, (2, 1))
    y = 2 * X[:, 0] + X[:, 1]
    y[valid] = X[valid, 1]

    # The full model fits the training rows perfectly. Only column 1 predicts
    # the held-out targets perfectly, and it also uses fewer features.
    estimator = LinearRegression(fit_intercept=False)
    reference = LinearRegression(fit_intercept=False).fit(X[train], y[train])
    assert reference.score(X[train], y[train]) == pytest.approx(1)
    assert reference.score(X[valid], y[valid]) == pytest.approx(-3)
    selector = FNSGA(estimator, random_state=11).fit(X, y)
    assert not hasattr(estimator, "coef_")
    assert [s.indices for s in selector.pareto_front_] == [(1,)]
    frame = selector.to_dataframe()
    assert frame["validation_score"].item() == pytest.approx(1)
    assert frame["neg_validation_score"].item() == pytest.approx(-1)
    assert frame["n_features"].item() == 1


def test_export_retains_ties_labels_and_both_fitness_values(tmp_path):
    names = ["mass, kg", 'height "cm"', "température"]
    X = pd.DataFrame(np.arange(60).reshape(20, 3), columns=names)
    y = np.arange(20)
    selector = FNSGA(DummyRegressor(), scoring="neg_mean_absolute_error", random_state=3).fit(X, y)
    train, valid = train_test_split(y, test_size=0.2, random_state=3)
    expected_mae = np.abs(valid - train.mean()).mean()
    path = tmp_path / "pareto.csv"
    result = selector.to_dataframe(path)
    assert result["subset_id"].tolist() == [1, 2, 3]
    assert result["feature_indices"].tolist() == [[0], [1], [2]]
    assert result["feature_names"].tolist() == [[name] for name in names]
    assert result["selected"].tolist() == [True, False, False]
    assert result["n_features"].tolist() == [1, 1, 1]
    np.testing.assert_allclose(result["validation_score"], -expected_mae)
    np.testing.assert_allclose(result["neg_validation_score"], expected_mae)
    restored = pd.read_csv(
        path, converters={"feature_indices": json.loads, "feature_names": json.loads}
    )
    pd.testing.assert_frame_equal(restored, result)
    pd.testing.assert_frame_equal(selector.to_dataframe(), result)


def test_export_refit_and_label_validation():
    X = np.arange(20).reshape(-1, 1)
    y = X[:, 0]
    selector = FNSGA(LinearRegression(), random_state=4)
    with pytest.raises(NotFittedError):
        selector.to_dataframe()
    selector.fit(pd.DataFrame(X, columns=["old"]), y)
    assert selector.to_dataframe()["feature_names"].item() == ["old"]
    selector.fit(X, y)
    assert "feature_names" not in selector.to_dataframe()
    assert selector.to_dataframe(feature_names=["new"])["feature_names"].item() == ["new"]
    with pytest.raises(ValueError, match="one feature name"):
        selector.to_dataframe(feature_names=["a", "b"])
