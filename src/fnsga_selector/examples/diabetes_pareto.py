"""Solve on the full diabetes dataset and print every nondominated feature subset found."""

from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

from FNSGA import FNSGA


def main():
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    selector = FNSGA(
        LinearRegression(),
        validation_size=0.25,
        scoring="r2",
        sense="max",
        population_size=24,
        generations=5,
        random_state=7,
    )
    front = selector.solve(X, y)
    print(f"{len(front)} nondominated subsets from {selector.n_evaluations_} evaluated")
    table = selector.to_dataframe()
    print(table[["n_features", "feature_names", "validation_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
