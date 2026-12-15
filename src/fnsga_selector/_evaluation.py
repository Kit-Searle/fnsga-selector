"""Fit-local scoring on a fixed validation split."""

import numpy as np
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.metrics import accuracy_score, check_scoring, r2_score
from sklearn.pipeline import Pipeline

from ._pareto import fronts


def model_callbacks(estimator, fit_model, task, scoring):
    """Resolve the training and validation functions once for the whole search."""
    if (estimator is None) == (fit_model is None):
        raise ValueError("Supply exactly one of estimator and fit_model.")
    if fit_model is not None:
        if not callable(fit_model):
            raise TypeError("fit_model must be callable as fit_model(X_train, y_train).")
        if task not in ("classification", "regression"):
            raise ValueError("Set task to 'classification' or 'regression' when using fit_model.")
        if scoring is not None:
            if not callable(scoring):
                raise TypeError("With fit_model, scoring must be a callable (model, X, y).")
            return task, fit_model, scoring
        metric = accuracy_score if task == "classification" else r2_score

        def score_predictions(model, X, y):
            if not callable(getattr(model, "predict", None)):
                raise TypeError("Supply scoring(model, X, y) for a model without predict(X).")
            return metric(y, model.predict(X))

        return task, fit_model, score_predictions

    if is_classifier(estimator):
        inferred = "classification"
    elif is_regressor(estimator):
        inferred = "regression"
    else:
        raise ValueError("Use fit_model and task for models outside scikit-learn.")
    if task is not None and task != inferred:
        raise ValueError(f"task must match the estimator's task ({inferred!r}).")

    def train_clone(X, y):
        return clone(estimator).fit(X, y)

    return inferred, train_clone, check_scoring(estimator, scoring=scoring)


class Evaluator:
    def __init__(self, train, scorer, split, score_sign):
        self.train = train
        self.scorer = scorer
        self.score_sign = score_sign
        self.X_train, self.X_valid, self.y_train, self.y_valid = split
        self.n_features = self.X_train.shape[1]
        self.scores = {}

    def score(self, mask):
        key = mask.tobytes()
        if key not in self.scores:
            if not mask.any():
                raise ValueError("At least one feature must be selected.")
            model = self.train(self.X_train[:, mask], self.y_train)
            score = self.scorer(model, self.X_valid[:, mask], self.y_valid)
            if np.ndim(score) != 0:
                raise ValueError("The validation scorer must return a single scalar score.")
            score = float(score)
            if not np.isfinite(score):
                raise ValueError("The validation scorer returned a non-finite value.")
            self.scores[key] = score
        return self.scores[key]

    def objectives(self, masks):
        return np.array([(self.score_sign * self.score(mask), mask.sum()) for mask in masks])

    def pareto_subsets(self):
        """Yield all nondominated column sets and raw scores observed during this fit."""
        scored = list(self.scores.items())
        objectives = np.array(
            [
                (self.score_sign * score, np.count_nonzero(np.frombuffer(key, dtype=bool)))
                for key, score in scored
            ]
        )
        for i in fronts(objectives)[0]:
            key, score = scored[i]
            yield tuple(map(int, np.flatnonzero(np.frombuffer(key, dtype=bool)))), score

    def importances(self):
        model = self.train(self.X_train, self.y_train)
        estimator = model[-1] if isinstance(model, Pipeline) else model
        # A pipeline may change the feature count or reorder its inputs.
        if isinstance(model, Pipeline) and len(model) > 1:
            names = [f"x{i}" for i in range(self.n_features)]
            try:
                out = model[:-1].get_feature_names_out(names)
            except (AttributeError, NotImplementedError):
                return np.ones(self.n_features)
            if not np.array_equal(names, out):
                return np.ones(self.n_features)
        values = getattr(estimator, "feature_importances_", None)
        coefficients = values is None
        if coefficients:
            values = getattr(estimator, "coef_", None)
        if values is not None:
            try:
                values = np.abs(np.asarray(values, dtype=float))
            except (TypeError, ValueError):
                return np.ones(self.n_features)
            if coefficients and values.ndim == 2:
                values = values.mean(axis=0)
            if values.shape == (self.n_features,) and np.isfinite(values).all():
                return values
        return np.ones(self.n_features)
