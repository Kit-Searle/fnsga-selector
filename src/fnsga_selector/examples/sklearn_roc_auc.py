"""Maximize ROC AUC for logistic regression on the breast cancer dataset."""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from FNSGA import FNSGA


def main():
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    selector = FNSGA(
        classifier,
        scoring="roc_auc",
        sense="max",
        population_size=16,
        generations=4,
        random_state=7,
    )
    # Fit scaling on the training rows of each candidate, then refit the final
    # classifier on all outer training rows with the selected columns.
    model = make_pipeline(selector, classifier).fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    print("Features:", selector.get_feature_names_out().tolist())
    print(f"Validation ROC AUC: {selector.best_subset_.score:.4f}")
    print(f"Test ROC AUC: {roc_auc_score(y_test, probabilities):.4f}")


if __name__ == "__main__":
    main()
