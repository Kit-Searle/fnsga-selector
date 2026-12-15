"""Minimize raw RMSE for a ridge regression fitted directly with NumPy."""

import numpy as np
from sklearn.model_selection import train_test_split

from FNSGA import FNSGA


def fit_ridge(X, y):
    centre = X.mean(axis=0)
    centred = X - centre
    penalty = 2.0 * np.eye(X.shape[1])
    weights = np.linalg.solve(centred.T @ centred + penalty, centred.T @ (y - y.mean()))
    return weights, y.mean() - centre @ weights


def rmse(model, X, y):
    weights, intercept = model
    errors = X @ weights + intercept - y
    return np.sqrt(np.mean(errors**2))


def main():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(320, 12))
    y = 3 * X[:, 2] - 2 * X[:, 7] + rng.normal(scale=0.5, size=len(X))
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    selector = FNSGA(
        fit_model=fit_ridge,
        task="regression",
        scoring=rmse,
        sense="min",
        population_size=20,
        generations=5,
        random_state=7,
    )
    selector.solve(X_train, y_train)
    model = fit_ridge(selector.transform(X_train), y_train)
    print(
        selector.to_dataframe()[["n_features", "validation_score", "score_objective", "selected"]]
    )
    print(f"Test RMSE: {rmse(model, selector.transform(X_test), y_test):.4f}")


if __name__ == "__main__":
    main()
