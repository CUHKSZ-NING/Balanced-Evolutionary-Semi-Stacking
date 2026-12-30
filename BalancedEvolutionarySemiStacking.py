import math
import time
import numpy as np
import random
from copy import deepcopy
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from imblearn.metrics import geometric_mean_score as gmean
from imblearn.ensemble import BalancedBaggingClassifier as BBC


class BalancedEvolutionarySemiStacking(object):
    def __init__(self, clf_1, clf_2=None, n_splits=5, population_size=10, iteration=10, learning_rate='auto',
                 sampling_ratio=0.1, meta_learner=BBC(estimator=SVC(probability=True), replacement=True),
                 evolve=True, verbose=True):
        self.clf_1_ = deepcopy(clf_1)
        if clf_2 is not None:
            self.clf_2_ = deepcopy(clf_2)
        else:
            self.clf_2_ = self.clf_1_
        self.n_splits_ = n_splits
        self.population_size_ = population_size
        self.iteration_ = iteration
        self.learning_rate_ = learning_rate
        self.sampling_ratio_ = sampling_ratio
        self.evolve_ = evolve
        self.verbose_ = verbose

        self.population = {}
        self.num_features = 0
        self.X_unlabeled = None

        # base_estimators: 1) multi-view; 2) single-view
        # base_samples: 1) safe samples; 2) pseudo samples
        # meta_samples: 1) safe samples; 2) pseudo samples

        # s: safe
        # u: unsafe
        # v: views

        self.meta_learner_ = {'default': deepcopy(meta_learner),  # suv
                              'safe': deepcopy(meta_learner),  # safe-stacking via only safe samples
                              'unsafe': deepcopy(meta_learner),  # safe-stacking via pseudo samples
                              'views': deepcopy(meta_learner),  # multi-view stacking via only safe samples
                              'pseudo': deepcopy(meta_learner),  # pseudo-stacking via only safe samples
                              'su': deepcopy(meta_learner),
                              'sv': deepcopy(meta_learner),
                              'uv': deepcopy(meta_learner),
                              }
        self.X_meta = {}
        self.y_meta = {}

    def fit(self, X_train, y_train):
        start = time.time()
        self.population = {}
        self.X_meta = {}
        self.y_meta = {}
        holdouts = self.initialize(X_train, y_train)
        self.evolutionary_cotraining()
        self._restore_fitness_rows()
        for option in ('views', 'safe', 'unsafe'):
            self.train_all(option=option)
        self.stacking(holdouts)
        if self.verbose_:
            print('Training time: %.1fs.' % (time.time() - start))
        return self

    def co_training(self, iteration):
        for key, fold in self.population.items():
            data = fold['data']
            labels = data['pseudo']
            available = np.flatnonzero(labels == -1)
            rate = data['rate'] * math.exp(iteration / self.iteration_)
            budget = len(labels) * rate / 2 + data['remainder']
            data['remainder'] = budget - int(budget)
            pool_size = min(len(available), int(len(labels) * self.sampling_ratio_))
            count = min(int(budget), pool_size // 2)
            if not count:
                continue
            # Every fold labels its own pool. Assign the two classes to disjoint rows.
            pool = np.array(random.sample(available.tolist(), pool_size))
            left, right = self.predict_proba_one_split('views', key, self.X_unlabeled[pool])
            scores = left * right
            positive = np.argsort(-scores[:, 1])[:count]
            scores[positive, 0] = -np.inf
            negative = np.argsort(-scores[:, 0])[:count]
            for label, group, rows in ((1, 'X_positive', positive), (0, 'X_negative', negative)):
                selected = pool[rows]
                labels[selected] = label
                data[group] = np.concatenate((data[group], self.X_unlabeled[selected]))

    def update(self):
        for key in self.population:
            units = self.population[key]['chromosome']
            for i in range(0, len(units)):
                samples_temp = np.zeros(len(self.population[key]['data']['X_negative']), dtype=int)
                samples_index = np.where(units[i]['samples'] == 1)[0]
                samples_temp[samples_index] = 1
                num_positive = min(len(self.population[key]['data']['X_positive']), len(samples_temp))
                num_negative = len(samples_index)

                if num_negative < num_positive:
                    samples_index = np.where(samples_temp == 0)[0]
                    samples_index_new = random.sample(range(0, len(samples_index)), num_positive - num_negative)
                    samples_temp[samples_index[samples_index_new]] = 1
                if num_negative > num_positive:
                    samples_index = np.where(samples_temp == 1)[0]
                    samples_index_new = random.sample(range(0, len(samples_index)), num_negative - num_positive)
                    samples_temp[samples_index[samples_index_new]] = 0

                units[i]['samples'] = deepcopy(samples_temp)

                if sum(units[i]['views']) in [0, len(units[i]['views'])]:
                    units[i]['views'] = np.zeros(self.num_features, dtype=int)
                    views_1 = np.array(random.sample(range(0, self.num_features),
                                                     int((self.num_features + random.randint(0, 1)) / 2)))
                    units[i]['views'][views_1] = 1

    def evolutionary_cotraining(self):
        for i in range(0, self.iteration_):
            self.train_all(option='views')
            self.co_training(i)
            if self.evolve_:
                self.get_fitness()
                self.cross_over()
            self.update()

    def initialize(self, X_train, y_train):
        if self.learning_rate_ != 'auto' and not 0 <= self.learning_rate_ <= 1:
            raise ValueError("learning_rate must be 'auto' or a fraction in [0, 1]")
        if not 0 <= self.sampling_ratio_ <= 1:
            raise ValueError("sampling_ratio must be in [0, 1]")
        if self.evolve_ and self.population_size_ < 5:
            raise ValueError("Evolution requires population_size >= 5")
        if X_train.shape[1] < 2:
            raise ValueError("Two views require at least two features")
        labeled = y_train != -1
        X, y = X_train[labeled], y_train[labeled]
        self.X_unlabeled = X_train[~labeled]
        self.num_features = X.shape[1]
        counts = np.bincount(y.astype(int), minlength=2)
        if len(counts) != 2 or not self.n_splits_ <= counts[1] <= counts[0]:
            raise ValueError("Need at least n_splits rows per class and 1 as the minority class")

        holdouts = {}
        outer = StratifiedKFold(n_splits=self.n_splits_)
        for key, (train, held) in enumerate(outer.split(X, y)):
            holdouts[key] = X[held], y[held]
            # The outer holdout is inaccessible to evolution and pseudo-labeling.
            selection = train[:0]
            if self.evolve_:
                n_inner = min(self.n_splits_, np.bincount(y[train].astype(int)).min())
                if n_inner < 2:
                    raise ValueError("Evolution requires two rows per class inside each training fold")
                inner = StratifiedKFold(n_splits=n_inner, shuffle=True)
                fit, valid = next(inner.split(X[train], y[train]))
                train, selection = train[fit], train[valid]
            positives = X[train[y[train] == 1]]
            negatives = X[train[y[train] == 0]]
            num_positive, num_negative = len(positives), len(negatives)
            rate = self.learning_rate_
            if rate == 'auto':
                ratio = num_negative / num_positive
                rate = 0.1 * math.sqrt(num_positive / (len(self.X_unlabeled) * ratio + 1))
            self.population[key] = {'data': {
                'X_positive': positives, 'X_negative': negatives,
                'safe_positive': num_positive, 'safe_negative': num_negative,
                'X_selection': X[selection], 'y_selection': y[selection],
                'pseudo': np.full(len(self.X_unlabeled), -1, dtype=int),
                'rate': rate, 'remainder': 0.0,
            }}
            self.population[key]['chromosome'] = []
            for i in range(0, self.population_size_):
                self.population[key]['chromosome'].append({'clf_1': deepcopy(self.clf_1_),
                                                           'clf_2': deepcopy(self.clf_2_),
                                                           'clf_1_safe': deepcopy(self.clf_1_),
                                                           'clf_2_safe': deepcopy(self.clf_2_),
                                                           'clf_1_pseudo': deepcopy(self.clf_1_),
                                                           'clf_2_pseudo': deepcopy(self.clf_2_),
                                                           'views': np.zeros(self.num_features, dtype=int),
                                                           'samples': np.zeros(num_negative, dtype=int),
                                                           'fitness': 0,
                                                           })
                views_1 = np.array(random.sample(range(0, self.num_features),
                                                 int((self.num_features + random.randint(0, 1)) / 2)))
                self.population[key]['chromosome'][i]['views'][views_1] = 1
                random_i = random.sample(range(num_negative), min(num_positive, num_negative))
                self.population[key]['chromosome'][i]['samples'][random_i] = 1

        return holdouts

    def _restore_fitness_rows(self):
        # Final refitting uses all labeled training rows. Preserve indices of
        # selected pseudo-negatives when inserting the held-back labeled rows.
        for fold in self.population.values():
            data = fold['data']
            for label, name in enumerate(('negative', 'positive')):
                rows = data['X_selection'][data['y_selection'] == label]
                if not len(rows):
                    continue
                count = data['safe_' + name]
                values = data['X_' + name]
                data['X_' + name] = np.concatenate((values[:count], rows, values[count:]))
                data['safe_' + name] += len(rows)
                if label == 0:
                    for unit in fold['chromosome']:
                        unit['samples'] = np.insert(unit['samples'], count, np.zeros(len(rows), dtype=int))
        self.update()

    def train_all(self, option):
        for fold in self.population.values():
            data = fold['data']
            positives, negatives = data['X_positive'], data['X_negative']
            if option == 'safe':
                positives = positives[:data['safe_positive']]
                negatives = negatives[:data['safe_negative']]
            # Stratification can leave one extra positive in a nearly balanced fold.
            count = min(len(positives), len(negatives))
            y = np.repeat([1, 0], count)
            for unit in fold['chromosome']:
                selected = np.flatnonzero(unit['samples'])
                if option == 'safe':
                    selected = resample(selected, len(negatives), count)
                pos = positives
                if len(pos) > count:
                    pos = pos[random.sample(range(len(pos)), count)]
                X = np.vstack((pos, negatives[selected]))
                if option == 'views':
                    unit['clf_1'].fit(X[:, unit['views'] == 0], y)
                    unit['clf_2'].fit(X[:, unit['views'] == 1], y)
                else:
                    suffix = 'safe' if option == 'safe' else 'pseudo'
                    for i in (1, 2):
                        unit[f'clf_{i}_{suffix}'].fit(X, y)

    def predict_proba_one_split(self, option, key, X_test):
        units = self.population[key]['chromosome']
        outputs = []
        for i in (1, 2):
            if option == 'views':
                preds = [unit[f'clf_{i}'].predict_proba(X_test[:, unit['views'] == i - 1])
                         for unit in units]
            else:
                suffix = 'safe' if option == 'safe' else 'pseudo'
                preds = [unit[f'clf_{i}_{suffix}'].predict_proba(X_test) for unit in units]
            outputs.append(np.mean(preds, axis=0))
        return tuple(outputs)

    _columns = {
        'default': [0, 1, 2, 3, 4, 5], 'safe': [0, 1], 'pseudo': [0, 1],
        'unsafe': [2, 3], 'views': [4, 5], 'su': [0, 1, 2, 3],
        'sv': [0, 1, 4, 5], 'uv': [2, 3, 4, 5],
    }

    def _features(self, key, X, options=('safe', 'unsafe', 'views')):
        return np.column_stack([prediction[:, 0] for option in options
                                for prediction in self.predict_proba_one_split(option, key, X)])

    def stacking(self, holdouts):
        # No selection or pseudo-label assignment takes place after this point.
        rows = np.vstack([self._features(key, X) for key, (X, _) in holdouts.items()])
        labels = np.concatenate([y for _, y in holdouts.values()])
        self.y_meta['default'] = labels
        for strategy, columns in self._columns.items():
            self.X_meta[strategy] = rows[:, columns]

        # For the pseudo variant use only folds that assigned a label. Each
        # unlabeled row contributes at most once, and conflicting votes abstain.
        votes = np.stack([fold['data']['pseudo'] for fold in self.population.values()])
        positive = np.any(votes == 1, axis=0)
        negative = np.any(votes == 0, axis=0)
        agreed = positive ^ negative
        pseudo_rows = np.zeros((len(self.X_unlabeled), 2))
        for key, assigned in enumerate(votes):
            mask = agreed & (assigned != -1)
            if mask.any():
                pseudo_rows[mask] += self._features(key, self.X_unlabeled[mask], ('safe',))
        counts = np.sum(votes[:, agreed] != -1, axis=0)
        self.X_meta['pseudo'] = np.vstack((self.X_meta['safe'], pseudo_rows[agreed] / counts[:, None]))
        self.y_meta['pseudo'] = np.concatenate((labels, positive[agreed].astype(int)))
        for strategy, model in self.meta_learner_.items():
            target = 'pseudo' if strategy == 'pseudo' else 'default'
            model.fit(self.X_meta[strategy], self.y_meta[target])

    def predict_proba(self, X_test, strategy='default'):
        columns = self._columns[strategy]
        features = np.mean([self._features(key, X_test)[:, columns] for key in self.population], axis=0)
        return self.meta_learner_[strategy].predict_proba(features)

    def predict(self, X_test, strategy='default'):
        label_pred_proba = self.predict_proba(X_test, strategy)
        label_pred = np.zeros(len(label_pred_proba), dtype=int)
        positive_pred = np.where(label_pred_proba[..., 1] > 0.5)
        label_pred[positive_pred] = 1

        return label_pred

    def get_fitness(self):
        for key in self.population:
            X_test = self.population[key]['data']['X_selection']
            y_test = self.population[key]['data']['y_selection']
            for i in range(0, len(self.population[key]['chromosome'])):
                unit = self.population[key]['chromosome'][i]
                y_pred_1 = unit['clf_1'].predict(X_test[..., np.where(unit['views'] == 0)[0]])
                y_pred_2 = unit['clf_2'].predict(X_test[..., np.where(unit['views'] == 1)[0]])
                unit['fitness'] = gmean(y_test, y_pred_1) * gmean(y_test, y_pred_2)

    def cross_over(self):
        ratio_elite = 0.2
        ratio_cross = 0.2
        ratio_diverse = 0.3
        # ratio_mutate = 0.02

        num_elite = int(self.population_size_ * ratio_elite)

        population_new = {}
        for key in self.population:
            population_new[key] = []
            units = self.population[key]['chromosome']
            units.sort(key=lambda x: x['fitness'], reverse=True)
            # print('%.3f' % units[0]['fitness'])
            for i in range(0, len(units)):
                population_new[key].append({'views': None,
                                            'samples': None})

        for key in population_new:
            for i in range(0, self.population_size_):
                units = self.population[key]['chromosome']
                if i < num_elite:
                    population_new[key][i]['views'] = deepcopy(units[i]['views'])
                    population_new[key][i]['samples'] = deepcopy(units[i]['samples'])
                else:
                    pair = random.sample(range(0, int(self.population_size_ / 2)), 2)
                    vector_views = deepcopy(units[pair[0]]['views'])
                    vector_samples = deepcopy(units[pair[0]]['samples'])
                    for j in range(0, len(vector_views)):
                        if random.random() < ratio_cross:
                            vector_views[j] = units[pair[1]]['views'][j]
                    for j in range(0, len(vector_samples)):
                        if random.random() < ratio_cross:
                            vector_samples[j] = units[pair[1]]['samples'][j]
                        if random.random() < ratio_diverse:
                            key_elite = random.randint(0, num_elite - 1)
                            if vector_samples[j] == units[key_elite]['samples'][j]:
                                vector_samples[j] = np.abs(units[key_elite]['samples'][j] - 1)  # only 0 and 1

                    population_new[key][i]['views'] = deepcopy(vector_views)
                    population_new[key][i]['samples'] = deepcopy(vector_samples)

        for key in population_new:
            for i in range(0, self.population_size_):
                self.population[key]['chromosome'][i]['views'] = deepcopy(population_new[key][i]['views'])
                self.population[key]['chromosome'][i]['samples'] = deepcopy(population_new[key][i]['samples'])


# Tools
def resample(samples, limit_zone, limit_num):  # Resampling balanced safe data
    if type(samples) == list:
        samples = np.array(samples)

    num_keep = len(np.where(samples < limit_zone)[0])
    new_samples = limit_num - num_keep
    new_zone = np.zeros(limit_zone, dtype=int)
    new_zone[samples[np.where(samples < limit_zone)[0]]] = 1
    if new_samples > 0:
        change_zone = np.where(new_zone == 0)[0]
        changes = random.sample(range(0, len(change_zone)), new_samples)
        new_zone[change_zone[changes]] = 1
    elif new_samples == 0:
        pass
    else:
        change_zone = np.where(new_zone == 1)[0]
        changes = random.sample(range(0, len(change_zone)), new_samples * (-1))
        new_zone[change_zone[changes]] = 0

    return np.where(new_zone == 1)[0]
