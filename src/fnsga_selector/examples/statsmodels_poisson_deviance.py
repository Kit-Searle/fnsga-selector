"""Minimize mean Poisson deviance for a statsmodels GLM fitted to count data."""

import numpy as np
import statsmodels.api as sm
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import train_test_split

from FNSGA import FNSGA


def fit_poisson(X, y):
    design = sm.add_constant(X, has_constant="add")
    return sm.GLM(y, design, family=sm.families.Poisson()).fit()


def deviance(model, X, y):
    predicted_counts = model.predict(sm.add_constant(X, has_constant="add"))
    return mean_poisson_deviance(y, predicted_counts)


def main():
    rng = np.random.default_rng(31)
    X = rng.normal(size=(400, 10))
    y = rng.poisson(np.exp(0.3 + 0.6 * X[:, 1] - 0.4 * X[:, 4]))
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    selector = FNSGA(
        fit_model=fit_poisson,
        task="regression",
        scoring=deviance,
        sense="min",
        population_size=16,
        generations=4,
        random_state=7,
    )
    selector.solve(X_train, y_train)
    model = fit_poisson(selector.transform(X_train), y_train)
    print("Feature indices:", selector.best_subset_.indices)
    print(f"Validation mean Poisson deviance: {selector.best_subset_.score:.4f}")
    print(f"Test mean Poisson deviance: {deviance(model, selector.transform(X_test), y_test):.4f}")


if __name__ == "__main__":
    main()
