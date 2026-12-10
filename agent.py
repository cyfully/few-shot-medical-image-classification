"""Support-only routing and fixed-head comparators for few-shot classification."""

from itertools import product

import numpy as np
from scipy.linalg import solve
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC


REPRESENTATIONS = ('cls', 'patch', 'texture', 'stain', 'joint')
HEADS = ('prototype', 'ridge', 'kernel-ridge')
EXPERTS = tuple(product(REPRESENTATIONS, HEADS))
BASELINES = ('Prototype', 'SimpleShot', '5-NN', 'Matching head', 'Linear ridge',
             'Kernel ridge', 'Logistic probe', 'RBF SVM (CV)')
ABLATIONS = ('Uniform fusion', 'Global routing', 'Hard selection', 'No stain')
AGENT = 'Routing agent'


def unit_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def make_views(train, query):
    support, evaluation = {}, {}
    for name, features in train.items():
        center = features.mean(axis=0)
        support[name] = unit_rows(features - center)
        evaluation[name] = unit_rows(query[name] - center)
    weights = {'cls': 1.0, 'patch': 1.0, 'texture': 1.0, 'stain': 0.5}
    for bank in (support, evaluation):
        bank['joint'] = unit_rows(np.column_stack([weights[name] * bank[name] for name in bank]))
    return support, evaluation


def squared_distances(x, z):
    distances = (x * x).sum(axis=1)[:, None] + (z * z).sum(axis=1)[None, :] - 2 * (x @ z.T)
    return np.maximum(distances, 0)


def head_scores(head, support, query, targets):
    prototypes = (targets.T @ support) / targets.sum(axis=0)[:, None]
    if head == 'prototype':
        return -squared_distances(query, prototypes)
    if head == 'ridge':
        gram = support @ support.T
        cross = query @ support.T
        regularizer = 0.5
    else:
        gram = np.exp(-squared_distances(support, support))
        cross = np.exp(-squared_distances(query, support))
        regularizer = 0.1
    system = gram + regularizer * np.eye(len(support), dtype=gram.dtype)
    return cross @ solve(system, targets, assume_a='pos')


def standardized(scores):
    centered = scores - scores.mean(axis=-1, keepdims=True)
    scale = np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True))
    return 1.5 * centered / np.maximum(scale, 1e-8)


def expert_logits(train, query, labels, classes, experts):
    support, evaluation = make_views(train, query)
    targets = np.eye(classes, dtype=np.float32)[labels]
    return np.stack([
        standardized(head_scores(head, support[view], evaluation[view], targets))
        for view, head in experts
    ])


def subset(views, indices):
    return {name: features[indices] for name, features in views.items()}


def folds(labels, seed):
    return list(StratifiedKFold(n_splits=3, shuffle=True, random_state=1000 + seed).split(labels, labels))


class RoutingAgent:
    """Evaluate specialist tools on held-out support, commit a route, then predict."""

    def __init__(self, classes, seed):
        self.classes = classes
        self.seed = seed

    def fit(self, train, labels, *, experts=EXPERTS):
        self.train = train
        self.labels = labels
        self.experts = experts
        counts = np.bincount(labels, minlength=self.classes)
        if np.any(counts < 3):
            raise ValueError('At least three support examples per class are required')
        held_out = np.empty((len(experts), len(labels), self.classes), dtype=np.float32)
        for before, after in folds(labels, self.seed):
            held_out[:, after] = expert_logits(
                subset(train, before), subset(train, after), labels[before], self.classes, experts
            )
        loss = -log_softmax(held_out, axis=2)[:, np.arange(len(labels)), labels]
        average = loss.mean(axis=1)
        per_class = (loss @ np.eye(self.classes)[labels]) / counts
        shrunk = (per_class * counts + 8 * average[:, None]) / (counts + 8)
        prior = np.array([0.5 if view == 'stain' else 1.0 for view, _ in experts])
        self.class_weights = softmax(np.log(prior[:, None]) - 5 * shrunk, axis=0)
        self.global_weights = softmax(np.log(prior) - 5 * average)
        self.best = int(average.argmin())
        self.audit = dict(
            experts=['/'.join(expert) for expert in experts],
            oof_nll=average.tolist(), class_oof_nll=per_class.tolist(),
            weights=self.class_weights.tolist(), hard_choice='/'.join(experts[self.best]),
        )
        return self

    def predict(self, query, *, controls=False):
        logits = expert_logits(self.train, query, self.labels, self.classes, self.experts)
        result = {AGENT: softmax(np.einsum('eqc,ec->qc', logits, self.class_weights), axis=1)}
        if controls:
            result['Uniform fusion'] = softmax(logits.mean(axis=0), axis=1)
            result['Global routing'] = softmax(np.einsum('eqc,e->qc', logits, self.global_weights), axis=1)
            result['Hard selection'] = softmax(logits[self.best], axis=1)
        return result


def tune_svm(train, labels, seed):
    settings = list(product((10.0, 1.0, 100.0), (1.0, 0.25, 4.0)))
    correct = np.zeros(len(settings), dtype=int)
    for before, after in folds(labels, seed):
        support, query = make_views(subset(train, before), subset(train, after))
        for index, (penalty, gamma) in enumerate(settings):
            model = SVC(C=penalty, gamma=gamma)
            model.fit(support['joint'], labels[before])
            correct[index] += (model.predict(query['joint']) == labels[after]).sum()
    return settings[int(correct.argmax())]


def baseline_scores(train, query, labels, classes, seed):
    support, evaluation = make_views(train, query)
    x, z = support['joint'], evaluation['joint']
    targets = np.eye(classes, dtype=np.float32)[labels]
    prototypes = (targets.T @ x) / targets.sum(axis=0)[:, None]
    cos = z @ x.T
    neighbors = np.argsort(-cos, axis=1, kind='stable')[:, :5]
    neighbor_scores = targets[neighbors].sum(axis=1)
    # Distance breaks equal-vote ties while preserving the vote ordering.
    neighbor_scores += 0.001 * ((np.take_along_axis(cos, neighbors, axis=1) + 1)[:, :, None]
                                * targets[neighbors]).sum(axis=1)
    logreg = LogisticRegression(C=10.0, max_iter=500).fit(x, labels)
    penalty, gamma = tune_svm(train, labels, seed)
    svm = SVC(C=penalty, gamma=gamma, decision_function_shape='ovr', break_ties=True).fit(x, labels)
    scores = {
        'Prototype': z @ unit_rows(prototypes).T,
        'SimpleShot': head_scores('prototype', x, z, targets),
        '5-NN': neighbor_scores,
        'Matching head': softmax(10 * cos, axis=1) @ targets,
        'Linear ridge': head_scores('ridge', x, z, targets),
        'Kernel ridge': head_scores('kernel-ridge', x, z, targets),
        'Logistic probe': logreg.decision_function(z),
        'RBF SVM (CV)': svm.decision_function(z),
    }
    return {name: softmax(standardized(score), axis=1) for name, score in scores.items()}, (penalty, gamma)
