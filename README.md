# Balanced Evolutionary Semi-Stacking (BESS)

BESS learns from a mix of labeled and unlabeled samples when the labeled classes are imbalanced. It combines balanced bagging with evolutionary co-training to assign pseudo-labels, then stacks predictions from complementary training views.

**Paper** · [BESS: Balanced evolutionary semi-stacking for disease detection using partially labeled imbalanced data](https://doi.org/10.1016/j.ins.2022.02.026) · *Information Sciences*, 2022

## Installation

Install directly from GitHub.

```bash
python -m pip install "git+https://github.com/CUHKSZ-NING/Balanced-Evolutionary-Semi-Stacking.git"
```

For a local checkout, run this command from the repository root.

```bash
python -m pip install '.'
```

## Quickstart

```python
import random

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from bess import BalancedEvolutionarySemiStacking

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
```

Existing scripts can still use `from BalancedEvolutionarySemiStacking import BalancedEvolutionarySemiStacking`.

## Inputs and outputs

- `X` is a dense numeric array of shape `(n_samples, n_features)`.
- `y` is a one-dimensional array with `-1` for an unlabeled sample, `0` for the majority class, and `1` for the minority class. The labeled data must contain both classes and enough samples per class for `n_splits`. With evolution enabled, use a `population_size` of at least 5.
- `predict(X)` returns class labels. `predict_proba(X)` returns an array of shape `(n_samples, 2)` with columns for classes `0` and `1` when using the default meta-learner.
- `clf_1` and optional `clf_2` supply the base classifiers. Both need `fit` and `predict_proba`. `predict` and `predict_proba` also accept a `strategy` argument for the stacking variants.

## Reproducing the paper

BESS uses the paper implementation's SVC probability estimates for the default meta-learner. The package constrains scikit-learn to versions that support that API.

The [experiment script](main.py) loads [`dataset/biomedical.pkl`](dataset/biomedical.pkl) relative to the repository root. Install the experiment dependencies and run it from a full checkout. The [dataset directory](dataset/) also contains `biomedical_larger.zip`.

```bash
python -m pip install '.[experiments]'
python main.py
```

## Citation

```bibtex
@article{ning2022bess,
  title = {BESS: Balanced evolutionary semi-stacking for disease detection using partially labeled imbalanced data},
  author = {Ning, Zhihan and Ye, Ziqing and Jiang, Zhixing and Zhang, David},
  journal = {Information Sciences},
  year = {2022},
  volume = {594},
  pages = {233--248},
  doi = {10.1016/j.ins.2022.02.026}
}
```
