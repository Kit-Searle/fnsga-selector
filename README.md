# FNSGA Selector

Which features can you leave out without giving up much predictive accuracy? FNSGA searches for feature subsets that improve the validation score while keeping the number of features small. It returns the Pareto front, so you can choose the trade-off that fits your application.

## Install

FNSGA Selector requires Python 3.11 or later. To install from PyPI, run

```shell
python -m pip install "fnsga-selector>=0.2.0"
```

To install with conda, use the publisher's `kitsearle` channel and get the dependencies from conda-forge.

```shell
conda install --override-channels -c kitsearle -c conda-forge fnsga-selector
```

[PyPI releases](https://pypi.org/project/fnsga-selector/) · [Anaconda.org packages](https://anaconda.org/kitsearle/fnsga-selector)

## Find the Pareto front

Pass a dense numeric feature table and a single target to `solve(X, y)`. This example uses the diabetes regression dataset included with scikit-learn.

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

from FNSGA import FNSGA

X, y = load_diabetes(return_X_y=True, as_frame=True)
solver = FNSGA(
    LinearRegression(),
    scoring="r2",
    validation_size=0.25,
    population_size=24,
    generations=5,
    random_state=7,
)
front = solver.solve(X, y)

print(f"{len(front)} nondominated subsets from {solver.n_evaluations_} evaluated")
results = solver.to_dataframe()
print(results[["n_features", "feature_names", "validation_score"]].to_string(index=False))
```

The solver makes one split internally. For each new subset it fits a fresh copy of the estimator on the training rows and scores it on the same held-out 25%, using only the columns in that subset. For classification it stratifies the split by class. Keep a separate test set if you also need a final estimate of predictive performance.

In this run, `bmi` alone gives a validation R² of about 0.370. Adding `s3` and `s5` gives about 0.488. Both appear on the front because no evaluated subset achieves an equal or better score with fewer features, or a better score with the same number. Each entry in `front` has zero-based column `indices` and the original validation `score`.

## Choose a subset, export or plot

Suppose you can measure at most three features. Continuing the example, choose the highest-R² solution within that budget and use its columns.

```python
choice = max((s for s in front if len(s.indices) <= 3), key=lambda s: s.score)
X_small = X.iloc[:, list(choice.indices)]
print(X_small.columns.tolist())
```

Without a feature budget, `solver.transform(X)` uses the best validation score on the front, breaking ties by smaller size and then column indices. `solver.get_support(indices=True)` gives those columns. Use the selector as a transformer in a scikit-learn pipeline when you want this default choice.

```python
import matplotlib.pyplot as plt

solver.to_dataframe("pareto.csv")
fig, (scores, features) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
solver.plot_pareto_front(ax=scores, score_label="Validation R²")
solver.plot_pareto_set(ax=features)
fig.savefig("pareto.png", dpi=180)
```

The first plot shows score against feature count. The second shows which features occur in each solution. Its row numbers match `subset_id` in the CSV.

## Choose a metric or bring your own model

Set `sense` according to the value returned by your scorer.

| Score | Example | `sense` |
| --- | --- | --- |
| Higher is better | `scoring="r2"` or `"roc_auc"` | `"max"` (default) |
| Lower is better | A function returning raw MAE or RMSE | `"min"` |
| Negated scikit-learn loss | `scoring="neg_mean_absolute_error"` | `"max"` |

For a model from another library, supply two functions. `fit_model(X_train, y_train)` trains a new model on the candidate columns. `scoring(model, X_valid, y_valid)` returns one finite number on the held-out rows. Both receive NumPy arrays. This example uses the same diabetes data and minimizes raw mean absolute error.

```python
import numpy as np

def fit_linear(X_train, y_train):
    design = np.column_stack((np.ones(len(X_train)), X_train))
    return np.linalg.lstsq(design, y_train, rcond=None)[0]

def mae(weights, X_valid, y_valid):
    predictions = weights[0] + X_valid @ weights[1:]
    return np.mean(np.abs(y_valid - predictions))

custom = FNSGA(fit_model=fit_linear, task="regression", scoring=mae,
               sense="min", random_state=7)
loss_front = custom.solve(X, y)
```

## Search settings

- `validation_size` defaults to 0.2. A fixed integer `random_state` reproduces the split and the search. Set the model's seed too if training is stochastic.
- `population_size` (default 100) and `generations` (default 20) control the search effort. The front covers all subsets scored during the run. If all nonempty subsets fit in the initial population, FNSGA evaluates them all. For the ten diabetes features, `population_size=1023` gives the exact front for that split.
- `preset` selects tuned search parameters from `LinReg`, `LogReg`, `SVC` or `DT`. The defaults are `LinReg` for regression and `LogReg` for classification. Override individual settings with `search_options`, for example `{"mutation_prob": 0.08}`.

## More examples

Install the example dependencies with `python -m pip install "fnsga-selector[examples]>=0.2.0"`. Each command runs on a bundled or generated dataset.

| Model and metric | Run |
| --- | --- |
| scikit-learn linear regression · R² | `python -m fnsga_selector.examples.diabetes_pareto` |
| scikit-learn logistic regression · ROC AUC | `python -m fnsga_selector.examples.sklearn_roc_auc` |
| NumPy ridge regression · RMSE | `python -m fnsga_selector.examples.numpy_ridge_rmse` |
| SciPy nearest neighbor · balanced accuracy | `python -m fnsga_selector.examples.scipy_balanced_accuracy` |
| statsmodels Poisson regression · mean Poisson deviance | `python -m fnsga_selector.examples.statsmodels_poisson_deviance` |

FNSGA Selector packages the improved FNSGA from Erin Fortin's feature-selection research, including its tuned parameter tables. [Research source](https://github.com/ekfortin9059/feature-selection/tree/96b79688d3f4084adc94687f78a12a96d8ce92fb) · [MIT license](LICENSE)
