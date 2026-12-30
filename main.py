"""Run BESS on a synthetic binary classification problem."""

import random

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from bess import BalancedEvolutionarySemiStacking


def main():
    random.seed(7)
    np.random.seed(7)

    X, y = make_classification(
        n_samples=300, n_features=10, n_informative=6,
        weights=[0.75, 0.25], random_state=7,
    )
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=7,
    )
    unlabeled = np.random.default_rng(7).choice(len(y_train), size=48, replace=False)
    y_train[unlabeled] = -1
    model = BalancedEvolutionarySemiStacking(
        clf_1=DecisionTreeClassifier(max_depth=4, random_state=7),
        n_splits=3, population_size=6, iteration=2,
        sampling_ratio=0.5, verbose=False,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    print(predictions.shape, probabilities.shape)


if __name__ == "__main__":
    main()
