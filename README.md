# Balanced Evolutionary Semi-Stacking (BESS)

BESS learns from a mix of labeled and unlabeled samples when the labeled classes are imbalanced. It combines balanced bagging with evolutionary co-training to assign pseudo-labels, then stacks predictions from complementary training views.

## Run the synthetic example

Use Python 3.10 or later. From the repository root, install BESS in a virtual environment and run the example.

```sh
python -m pip install .
python main.py
```

[main.py](main.py) generates 300 samples with 10 features using scikit-learn.
It reserves 75 samples for testing and hides 48 labels in the training set.
The two output shapes are `(75,)` for class predictions and `(75, 2)` for class probabilities.

## Use your own data

The original research datasets are restricted and are excluded from this release.
The example generates all inputs in memory and needs no data files.
To work with your own data, keep it outside the repository and supply your arrays to the model.

```python
from sklearn.tree import DecisionTreeClassifier
from bess import BalancedEvolutionarySemiStacking

model = BalancedEvolutionarySemiStacking(
    clf_1=DecisionTreeClassifier(max_depth=4, random_state=7),
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
```

## Inputs and outputs

- `X` is a dense numeric array of shape `(n_samples, n_features)`.
- `y` is a one-dimensional array with `-1` for an unlabeled sample, `0` for the majority class, and `1` for the minority class. The labeled data must contain both classes and enough samples per class for `n_splits`. With evolution enabled, use a `population_size` of at least 5.
- `predict(X)` returns class labels. `predict_proba(X)` returns an array of shape `(n_samples, 2)` with columns for classes `0` and `1` when using the default meta-learner.
- `clf_1` and optional `clf_2` supply the base classifiers. Both need `fit` and `predict_proba`. `predict` and `predict_proba` also accept a `strategy` argument for the stacking variants.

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
