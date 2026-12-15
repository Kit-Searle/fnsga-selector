"""Scikit-learn interface to multiobjective feature selection."""

import json
from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from . import _search
from ._evaluation import Evaluator, model_callbacks
from ._params import fraction, integer, normalize_sense, parameters

_SCORE_SIGN = {"max": -1, "min": 1}


@dataclass(frozen=True)
class FeatureSubset:
    """One nondominated solution, with zero-based column indices and validation score."""

    indices: tuple[int, ...]
    score: float


class FNSGA(SelectorMixin, BaseEstimator):
    """Optimize a validation metric and minimize the number of selected features.

    Supply a cloneable scikit-learn estimator, or a function fit_model(X_train,
    y_train) that returns a freshly trained model. For fit_model set task to
    'classification' or 'regression'. Its default scorer uses predict(X) with
    accuracy or R². Supply scoring(model, X_valid, y_valid) for other interfaces
    and metrics. With a scikit-learn estimator, scoring also accepts a scorer
    name and defaults to the estimator's score. Set sense="max" (default) for
    higher-is-better scores or sense="min" for lower-is-better losses.

    The subset with the best score in the fitted sense supplies transform(),
    breaking ties by size and then column indices.
    population_size and generations control the search budget. preset selects
    the research tuning row (LinReg, LogReg, SVC or DT). search_options overrides
    individual operator parameters. validation_size is the fraction reserved for
    scoring. random_state seeds both splitting and search.

    solve(X, y) returns every nondominated subset among the masks scored during
    the run, ordered by size, and stores the tuple in pareto_front_. For
    scikit-learn pipelines, fit(X, y) runs the same search and returns self.
    best_subset_ supplies the transform mask and n_evaluations_ counts distinct
    masks scored on the validation split.
    """

    def __init__(
        self,
        estimator=None,
        *,
        fit_model=None,
        task=None,
        algorithm="fnsga",
        population_size=100,
        generations=20,
        scoring=None,
        sense="max",
        validation_size=0.2,
        random_state=None,
        preset=None,
        search_options=None,
    ):
        self.estimator = estimator
        self.fit_model = fit_model
        self.task = task
        self.algorithm = algorithm
        self.population_size = population_size
        self.generations = generations
        self.scoring = scoring
        self.sense = sense
        self.validation_size = validation_size
        self.random_state = random_state
        self.preset = preset
        self.search_options = search_options

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        return tags

    def solve(self, X, y) -> tuple[FeatureSubset, ...]:
        """Search X and y using the configured training/validation split.

        Return the observed Pareto front as a tuple of FeatureSubset objects.
        Each holds zero-based column indices and the original validation score.
        The results are also available to transform, export, and plot.
        """
        for attr in ("best_subset_", "pareto_front_", "n_evaluations_", "sense_"):
            self.__dict__.pop(attr, None)
        sense = normalize_sense(self.sense)
        score_sign = _SCORE_SIGN[sense]
        if self.algorithm != "fnsga":
            raise ValueError("The supported algorithm is 'fnsga'.")
        task, train, scorer = model_callbacks(
            self.estimator, self.fit_model, self.task, self.scoring
        )
        classification = task == "classification"
        preset = (
            self.preset if self.preset is not None else ("LogReg" if classification else "LinReg")
        )
        params = parameters(preset, self.population_size, self.generations, self.search_options)
        valid_size = fraction("validation_size", self.validation_size, positive=True)
        if valid_size == 1:
            raise ValueError("validation_size must be less than 1.")
        seed = self.random_state
        if seed is not None:
            seed = integer("random_state", seed, 0)
            if seed >= 2**32:
                raise ValueError("random_state must be less than 2**32.")
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=not classification)
        if classification:
            check_classification_targets(y)
        split = train_test_split(
            X, y, test_size=valid_size, random_state=seed, stratify=y if classification else None
        )
        if not classification and self.scoring in (None, "r2") and len(split[1]) < 2:
            raise ValueError("Reserve at least two validation samples for regression scoring.")
        evaluator = Evaluator(train, scorer, split, score_sign)
        n = X.shape[1]
        if (1 << n) - 1 <= params["population_size"]:
            # Exact front costs at most the requested initial population budget.
            masks = product((False, True), repeat=n)
            next(masks)  # Skip the empty subset.
            for mask in masks:
                evaluator.score(np.asarray(mask, dtype=bool))
        else:
            _search.search(evaluator, params, np.random.default_rng(seed))

        solutions = [FeatureSubset(indices, score) for indices, score in evaluator.pareto_subsets()]
        self.pareto_front_ = tuple(sorted(solutions, key=lambda s: (len(s.indices), s.indices)))
        self.best_subset_ = min(
            solutions, key=lambda s: (score_sign * s.score, len(s.indices), s.indices)
        )
        self.sense_ = sense
        self.n_evaluations_ = len(evaluator.scores)
        return self.pareto_front_

    def fit(self, X, y):
        """Run the search and return this selector for scikit-learn pipelines."""
        self.solve(X, y)
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "best_subset_")

    def __setstate__(self, state):
        # Selectors saved before sense was introduced always maximized the score.
        if "sense" not in state:
            state["sense"] = "max"
            if "best_subset_" in state:
                state["sense_"] = "max"
        super().__setstate__(state)

    def _feature_labels(self, feature_names):
        if feature_names is None:
            feature_names = getattr(self, "feature_names_in_", None)
        if feature_names is None:
            return None
        feature_names = np.asarray(feature_names, dtype=object)
        if feature_names.shape != (self.n_features_in_,):
            raise ValueError("Supply one feature name per original input column.")
        return feature_names

    def to_dataframe(self, csv_path=None, *, feature_names=None):
        """Return one row per fitted Pareto subset and optionally write a UTF-8 CSV.

        subset_id counts from one in plot order. feature_indices counts columns
        from zero. validation_score is the held-out score. The two minimization
        objectives are score_objective and n_features. sense records the fitted
        direction. neg_validation_score always contains the negative raw score.
        selected identifies the subset used by transform(). When training or
        supplied feature names are available, feature_names lists the labels
        for each subset. List columns are written as JSON arrays in the CSV.
        """
        check_is_fitted(self, "pareto_front_")
        import pandas as pd

        labels = self._feature_labels(feature_names)
        records = []
        for subset_id, subset in enumerate(self.pareto_front_, start=1):
            row = {
                "subset_id": subset_id,
                "validation_score": subset.score,
                "neg_validation_score": -subset.score,
                "score_objective": _SCORE_SIGN[self.sense_] * subset.score,
                "sense": self.sense_,
                "n_features": len(subset.indices),
                "selected": subset == self.best_subset_,
                "feature_indices": list(subset.indices),
            }
            if labels is not None:
                row["feature_names"] = [str(labels[i]) for i in subset.indices]
            records.append(row)
        frame = pd.DataFrame.from_records(records)
        if csv_path is not None:
            csv_frame = frame.copy()
            for column in ("feature_indices", "feature_names"):
                if column in csv_frame:
                    csv_frame[column] = frame[column].map(
                        lambda items: json.dumps(items, ensure_ascii=False)
                    )
            csv_frame.to_csv(csv_path, index=False, encoding="utf-8")
        return frame

    def plot_pareto_front(self, *, ax=None, score_label=None):
        """Plot validation score against subset size and mark the selected solution.

        Subsets at identical coordinates share a point labeled with their count.
        Pass a Matplotlib Axes to draw on it. Returns the Axes.
        """
        check_is_fitted(self, "pareto_front_")
        from ._plotting import plot_front

        if score_label is None:
            direction = "lower" if self.sense_ == "min" else "higher"
            score_label = f"Validation score ({direction} is better)"
        return plot_front(self.pareto_front_, self.best_subset_, ax, score_label)

    def plot_pareto_set(self, *, ax=None, feature_names=None):
        """Show the features in each Pareto subset, in pareto_front_ order.

        Columns cover features present in at least one subset. Supply one label
        per original input column, or use fitted feature names or zero-based
        indices. Pass a Matplotlib Axes to draw on it. Returns the Axes.
        """
        check_is_fitted(self, "pareto_front_")
        from ._plotting import plot_set

        return plot_set(
            self.pareto_front_, self.best_subset_, ax, self._feature_labels(feature_names)
        )

    def _get_support_mask(self):
        check_is_fitted(self, "best_subset_")
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[list(self.best_subset_.indices)] = True
        return mask
