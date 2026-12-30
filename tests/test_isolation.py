import random
import unittest

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from bess import BalancedEvolutionarySemiStacking


def make_model():
    return BalancedEvolutionarySemiStacking(
        DecisionTreeClassifier(random_state=7), n_splits=3, population_size=5,
        iteration=2, sampling_ratio=.5, learning_rate=.2,
        meta_learner=DecisionTreeClassifier(random_state=9), verbose=False)


class IsolationTests(unittest.TestCase):
    def setUp(self):
        random.seed(7)
        np.random.seed(7)
        self.X = np.random.default_rng(7).normal(size=(90, 6))
        self.y = np.array([0, 0, 1] * 20 + [-1] * 30)

    def test_fitness_uses_only_outer_training_rows(self):
        model = make_model()
        holdouts = model.initialize(self.X, self.y)
        for key, (train, held) in enumerate(StratifiedKFold(3).split(self.X[:60], self.y[:60])):
            np.testing.assert_array_equal(holdouts[key][0], self.X[held])
            data = model.population[key]['data']
            selection = set(data['X_selection'][:, 0])
            training = set(data['X_positive'][:, 0]) | set(data['X_negative'][:, 0])
            self.assertTrue(selection)
            self.assertTrue(selection.isdisjoint(training))
            self.assertEqual(selection | training, set(self.X[train, 0]))
        model.evolutionary_cotraining()
        votes = [fold['data']['pseudo'] for fold in model.population.values()]
        self.assertTrue(all(np.any(row != -1) for row in votes))
        self.assertFalse(np.shares_memory(votes[0], votes[1]))
        self.assertFalse(np.array_equal(votes[0], votes[1]))

    def test_balanced_data_can_have_an_extra_positive_in_one_fold(self):
        model = make_model()
        model.fit(self.X[:16], np.array([1] * 8 + [0] * 8))
        self.assertEqual(model.X_meta['default'].shape, (16, 6))

    def test_all_strategies_and_refit_without_unlabeled_rows(self):
        model = make_model()
        for n in (90, 60):
            model.fit(self.X[:n], self.y[:n])
            self.assertEqual(model.X_meta['default'].shape, (60, 6))
            for strategy in model.meta_learner_:
                prob = model.predict_proba(self.X[:4], strategy)
                np.testing.assert_allclose(prob.sum(axis=1), 1)
            if n == 60:
                np.testing.assert_array_equal(model.X_meta['safe'], model.X_meta['pseudo'])
