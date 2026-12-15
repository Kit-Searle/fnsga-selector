"""Maximize balanced accuracy with a SciPy nearest-neighbor classifier."""

from scipy.spatial import KDTree
from sklearn.datasets import load_wine
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from FNSGA import FNSGA


class NearestNeighbor:
    def __init__(self, X, y):
        self.scaler = StandardScaler().fit(X)
        self.tree = KDTree(self.scaler.transform(X))
        self.labels = y

    def predict(self, X):
        _, indices = self.tree.query(self.scaler.transform(X))
        return self.labels[indices]


def balanced_accuracy(model, X, y):
    return balanced_accuracy_score(y, model.predict(X))


def main():
    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    selector = FNSGA(
        fit_model=NearestNeighbor,
        task="classification",
        scoring=balanced_accuracy,
        sense="max",
        population_size=16,
        generations=4,
        random_state=7,
    )
    selector.solve(X_train, y_train)
    model = NearestNeighbor(selector.transform(X_train), y_train)
    print("Feature indices:", selector.best_subset_.indices)
    print(f"Validation balanced accuracy: {selector.best_subset_.score:.4f}")
    print(
        f"Test balanced accuracy: {balanced_accuracy(model, selector.transform(X_test), y_test):.4f}"
    )


if __name__ == "__main__":
    main()
