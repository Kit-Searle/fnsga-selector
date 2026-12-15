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

Pass a dense numeric feature table and a single target to `solve(X, y)`. In scikit-learn’s diabetes dataset, each row of `X` holds ten baseline measurements for one patient. The corresponding value in `y` measures disease progression one year later.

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

Two rows of the printed table illustrate the choice. The feature names are column labels from the diabetes dataset. Here `bmi` means body mass index, `s3` is the HDL (high-density lipoprotein) measurement, and `s5` is a blood-serum measurement labelled `ltg`, described by scikit-learn as possibly the log of serum triglycerides. [Dataset description](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)

| Number of features | Columns used to fit the model | Validation R² (higher is better) |
| --- | --- | --- |
| 1 | `bmi` | 0.370 |
| 3 | `bmi`, `s3`, `s5` | 0.488 |

The three-feature model scored about 0.118 higher on the same patients, at the cost of two extra measurements. Each row on the **Pareto front** represents a subset for which improving the score would require more features, or using fewer features would cost score, among the subsets evaluated. Each entry in `front` contains the zero-based column positions (`indices`) and the validation metric (`score`).

## Choose which columns to use

**With a feature budget.** Suppose you can collect at most three measurements per patient. Filter the results table to the affordable subsets, find the row with the highest validation R², then use its feature names to select columns from the original DataFrame.

```python
within_budget = results[results["n_features"] <= 3]
best_row = within_budget["validation_score"].idxmax()
feature_names = within_budget.loc[best_row, "feature_names"]
X_budget = X[feature_names]
print(X_budget.columns.tolist())  # ['bmi', 's3', 's5']
```

For a loss you minimize, use `idxmin()` to choose the lowest-scoring eligible row.

**With the solver’s default choice.** After `solve`, the solver remembers the subset with the best validation score across the entire front. It prefers fewer features when scores tie, then uses column order to break any remaining tie. The `selected` column in `results` marks this subset.

```python
mask = solver.get_support()                   # One True/False per original column
positions = solver.get_support(indices=True)  # Zero-based positions of the True entries
print(X.columns[mask].tolist())               # Names of the default subset’s columns
X_selected = solver.transform(X)              # All patients, only the selected columns
print(X.shape, X_selected.shape)              # (442, 10) (442, 8) in this run
```

`get_support` identifies columns. `transform` returns their **data values** in their original order, as a NumPy array by default. You can call `transform` on new rows with the same input columns and order to apply that same selection. To apply your three-feature budget to new rows, use `X_new[feature_names]`.

## Export and plot the front

`solver.to_dataframe()` returns one row per nondominated subset. Pass a filename to save the same results as a CSV. Both plots use the stored results from `solve`.

```python
import matplotlib.pyplot as plt

solver.to_dataframe("pareto.csv")
fig, (scores, features) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
solver.plot_pareto_front(ax=scores, score_label="Validation R²")
solver.plot_pareto_set(ax=features)
fig.savefig("pareto.png", dpi=180)
```

In the first plot, each point shows how many features a subset uses and the validation score it achieved. The ring marks the solver’s default choice. In the second plot, each row is a subset and each coloured cell marks an included feature. The row numbers match `subset_id` in the CSV.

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

**`random_state` seeds both the train/validation split and the evolutionary search.** With the same data in the same order, a fixed integer repeats the split and the solver’s random choices, including initial subsets, parent selection, crossover and mutation. If your estimator or custom training function uses randomness, set its seed separately to reproduce its scores.

Set `validation_size` (default 0.2), `population_size` (default 100) and `generations` (default 20) directly on `FNSGA`. If the population can hold all nonempty subsets, the solver scores every subset once. For the ten diabetes features, `population_size=1023` gives the exact front for that split.

Use `preset` to select a set of operator settings. The default is `LinReg` for regression and `LogReg` for classification. You can also select `SVC` or `DT`. The table lists every key accepted by the `search_options` dictionary, with its value under the regression default.

| Key | `LinReg` value | What it controls |
| --- | ---: | --- |
| `seeding_prop` | 0.30 | Fraction of the initial population reserved for single-feature subsets, starting with the highest-ranked features. The count is rounded and capped at the number of features. |
| `ones_prop` | 0.01 | Adds one subset containing every feature if `round(population_size * ones_prop)` is positive and a slot is available. Use 0 to skip this seed. |
| `crossover_prob` | 0.90 | Probability of crossing two parents at a single cut point. Otherwise the solver flips every inclusion bit in each parent. |
| `mutation_prob` | 0.05 | Probability of flipping one randomly chosen feature in each child produced by crossover. |
| `ls_start` | 0.25 | Fraction of the offspring budget assigned to local search in the first generation. |
| `ls_end` | 0.30 | Final local-search fraction when there are at least two generations. The fraction progresses geometrically from `ls_start` to `ls_end`. |

The first four settings accept values from 0 to 1, inclusive. The local-search fractions must satisfy `0 < ls_start <= ls_end <= 1`. Supply just the settings you want to override. For example, this run raises the mutation probability to 0.10 and increases the local-search share from 20% to 50% over five generations.

```python
tuned_solver = FNSGA(
    LinearRegression(),
    scoring="r2",
    validation_size=0.25,
    random_state=7,
    population_size=24,
    generations=5,
    preset="LinReg",
    search_options={"mutation_prob": 0.10, "ls_start": 0.20, "ls_end": 0.50},
)
tuned_front = tuned_solver.solve(X, y)
```

## More examples

Install the example dependencies with `python -m pip install "fnsga-selector[examples]>=0.2.0"`. Each command runs on a bundled or generated dataset.

| Model and metric | Run |
| --- | --- |
| scikit-learn linear regression · R² | `python -m fnsga_selector.examples.diabetes_pareto` |
| scikit-learn logistic regression · ROC AUC | `python -m fnsga_selector.examples.sklearn_roc_auc` |
| NumPy ridge regression · RMSE | `python -m fnsga_selector.examples.numpy_ridge_rmse` |
| SciPy nearest neighbor · balanced accuracy | `python -m fnsga_selector.examples.scipy_balanced_accuracy` |
| statsmodels Poisson regression · mean Poisson deviance | `python -m fnsga_selector.examples.statsmodels_poisson_deviance` |
