import matplotlib
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from FNSGA import FNSGA
from fnsga_selector import FNSGA as DistributionSelector


def test_imports_and_front_with_distinct_subsets_at_the_same_point():
    assert FNSGA is DistributionSelector
    X = np.arange(90).reshape(30, 3)
    selector = FNSGA(DummyRegressor(), scoring="neg_mean_absolute_error", random_state=7)
    selector.fit(X, X[:, 0])
    count = selector.n_evaluations_
    fig, (front, membership) = plt.subplots(1, 2)
    try:
        assert selector.plot_pareto_front(ax=front, score_label="Negative MAE") is front
        assert front.get_ylabel() == "Negative MAE"
        np.testing.assert_allclose(
            front.collections[0].get_offsets(), [[1, selector.best_subset_.score]]
        )
        np.testing.assert_allclose(
            front.collections[1].get_offsets(), front.collections[0].get_offsets()
        )
        assert [t.get_text() for t in front.texts] == ["×3"]
        assert selector.plot_pareto_set(ax=membership, feature_names=["a", "b", "c"]) is membership
        np.testing.assert_array_equal(membership.images[0].get_array(), np.eye(3, dtype=bool))
        assert [t.get_text() for t in membership.get_xticklabels()] == ["a", "b", "c"]
        assert "selected" in membership.get_yticklabels()[0].get_text()
        fig.canvas.draw()
        assert selector.n_evaluations_ == count
    finally:
        plt.close(fig)


@pytest.mark.parametrize(("sense", "direction"), [("min", "lower"), ("max", "higher")])
def test_single_feature_default_axes_and_invalid_labels(sense, direction):
    X = np.arange(20).reshape(-1, 1)
    selector = FNSGA(LinearRegression(), sense=sense, random_state=7)
    with pytest.raises(NotFittedError):
        selector.plot_pareto_set()
    with pytest.raises(NotFittedError):
        selector.plot_pareto_front()
    selector.fit(X, X[:, 0])
    with pytest.raises(ValueError, match="one feature name"):
        selector.plot_pareto_set(feature_names=["a", "b"])
    front = selector.plot_pareto_front()
    membership = selector.plot_pareto_set()
    try:
        assert front.figure is not membership.figure
        assert front.get_ylabel() == f"Validation score ({direction} is better)"
        np.testing.assert_allclose(front.collections[0].get_offsets(), [[1, 1.0]])
        np.testing.assert_array_equal(membership.images[0].get_array(), [[True]])
        assert membership.get_xticklabels()[0].get_text() == "0"
    finally:
        plt.close(front.figure)
        plt.close(membership.figure)
