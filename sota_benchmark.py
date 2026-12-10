"""Compare strong pretrained probes and support-validated pseudo-labeling on official test splits."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from agent import folds
from benchmark import metrics, write_csv
from features import DATASETS, SEEDS, SHOTS
from sota_features import feature_path


OUTPUT = Path('results/sota')
SPECIALISTS = {'bloodmnist': 'dinobloom', 'pathmnist': 'phikon'}
REFERENCES = {'bloodmnist': {5: .887, 10: .907, 20: .939}, 'pathmnist': {5: .778, 10: .873, 20: .909}}
METHODS = ('DINOv2 linear', 'Specialist linear', 'Joint linear', 'Uniform fusion',
           'Fixed-threshold SSL', 'Consistency SSL', 'Support-selected SSL agent')
ACTIONS = ('supervised', 'consensus1', 'consensus2', 'majority1', 'majority2')
PROBE_CHOICES = ('general', 'specialist', 'joint', 'uniform')


def combine(experts, head):
    if head == 'uniform':
        return experts.mean(axis=0)
    return experts[PROBE_CHOICES.index(head)]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def representation(data, prefix):
    parts = [(unit(data[f'{prefix}_{kind}']), weight) for kind, weight in (
        ('cls', 1.), ('patch', .60), ('texture', .25),
    )]
    return unit(np.concatenate([vectors * weight for vectors, weight in parts], axis=-1))


def load_data(dataset, native_size, input_size, pool_size):
    keys = ('train_ids', 'train_labels', 'test_labels', 'episodes')
    banks, metadata = {}, []
    shared = None
    for encoder in ('dinov2', SPECIALISTS[dataset]):
        path = feature_path(dataset, native_size, encoder, input_size, pool_size)
        with np.load(path, allow_pickle=False) as cache:
            identity = {key: cache[key] for key in keys}
            if shared is None:
                shared = identity
            elif any(not np.array_equal(identity[key], shared[key]) for key in keys):
                raise ValueError(f'Embedding cache indices do not align: {path}')
            banks[encoder] = {split: representation(cache, split) for split in ('train', 'test')}
            metadata.append(json.loads(str(cache['metadata'])))
    joint = {split: unit(np.concatenate([b[split] for b in banks.values()], axis=-1)) for split in ('train', 'test')}
    banks['joint'] = joint
    return list(banks.values()), shared, metadata


def train_probes(banks, indices, target, pseudo=None):
    true_weights = np.ones(len(indices))
    if pseudo is not None:
        chosen, pseudo_y, confidence = pseudo
        shot_count = np.bincount(target, minlength=np.unique(target).size)
        pseudo_count = np.bincount(pseudo_y, minlength=len(shot_count))
        adjustment = np.minimum(1., 5 * shot_count / np.maximum(1, pseudo_count))
        pseudo_weights = .55 * confidence * adjustment[pseudo_y]
        indices = np.concatenate((indices, chosen))
        target = np.concatenate((target, pseudo_y))
        true_weights = np.concatenate((true_weights, pseudo_weights))
    probes = []
    for bank in banks:
        images = bank['train'][indices]
        model = LogisticRegression(C=30., max_iter=150, tol=.0002)
        model.fit(images.reshape(-1, images.shape[-1]), np.repeat(target, 2), sample_weight=np.repeat(true_weights, 2))
        probes.append(model)
    return probes


def probabilities(probes, bank, split, indices):
    votes = []
    for probe, features in zip(probes, bank, strict=True):
        images = features[split] if indices is None else features[split][indices]
        scores = probe.decision_function(images.reshape(-1, images.shape[-1]))
        votes.append(softmax(scores.reshape(len(images), 2, -1) / .7, axis=-1))
    return np.stack(votes)


def select_pseudo(votes, pool, max_per_class, rule):
    average = votes.mean(axis=(0, 2))
    predicted = average.argmax(axis=-1)
    confidence = average.max(axis=-1)
    encoder_votes = votes[:2].argmax(axis=-1)
    agrees = (encoder_votes == predicted[None, :, None]).sum(axis=(0, 2))
    specialist = (votes[1].argmax(axis=-1) == predicted[:, None]).all(axis=1)
    if rule == 'fixed':
        allowed = confidence >= .78
    elif rule == 'consensus':
        allowed = (confidence >= .64) & (agrees == 4)
    else:
        allowed = (confidence >= .64) & (agrees >= 3) & specialist
    candidates = []
    for label in range(average.shape[-1]):
        current = np.flatnonzero(allowed & (predicted == label))
        order = np.argsort(-confidence[current], kind='stable')
        candidates.append(current[order[:max_per_class]])
    chosen = np.concatenate(candidates)
    return pool[chosen], predicted[chosen], confidence[chosen]


def proposal(banks, base, pool, support, targets, steps, rule):
    probes = base
    trace = []
    cap = 12 * int(np.bincount(targets).min())
    for _ in range(steps):
        votes = probabilities(probes, banks, 'train', pool)
        pseudo = select_pseudo(votes, pool, cap, rule)
        trace.append(dict(count=int(len(pseudo[0])), by_class=np.bincount(pseudo[1], minlength=len(np.unique(targets))).tolist(),
                          mean_confidence=float(pseudo[2].mean()) if len(pseudo[0]) else None,
                          train_positions=pseudo[0].tolist(), labels=pseudo[1].tolist()))
        probes = train_probes(banks, support, targets, pseudo)
        yield probes, trace


def evaluate_outputs(probes, banks, split, indices=None):
    expert = probabilities(probes, banks, split, indices).mean(axis=2)
    return expert, expert.mean(axis=0)


def select_action(banks, support, targets, pool, seed):
    classes = len(np.unique(targets))
    out_of_fold = {action: np.empty((3, len(support), classes)) for action in ACTIONS}
    for fit, held_out in folds(targets, seed):
        known = support[fit]
        base = train_probes(banks, known, targets[fit])
        out_of_fold['supervised'][:, held_out] = evaluate_outputs(base, banks, 'train', support[held_out])[0]
        for method in ('consensus', 'majority'):
            for iteration, (probes, _) in enumerate(proposal(banks, base, pool, known, targets[fit], 2, method), 1):
                out_of_fold[f'{method}{iteration}'][:, held_out] = evaluate_outputs(probes, banks, 'train', support[held_out])[0]

    def score(prediction):
        p_true = np.clip(prediction[np.arange(len(targets)), targets], 1e-12, 1.)
        return dict(accuracy=float((prediction.argmax(axis=-1) == targets).mean()),
                    nll=float(-np.log(p_true).mean()))

    heads = {head: score(combine(out_of_fold['supervised'], head)) for head in PROBE_CHOICES}
    head = max(('specialist', 'joint', 'uniform', 'general'), key=lambda item: heads[item]['accuracy'])
    scores = {action: score(combine(prediction, head)) for action, prediction in out_of_fold.items()}
    best = max(ACTIONS, key=lambda item: (scores[item]['accuracy'], -scores[item]['nll']))
    minimum_improvement = 1 / len(support) - 1e-10
    if scores[best]['accuracy'] - scores['supervised']['accuracy'] < minimum_improvement:
        best = 'supervised'
    return head, best, heads, scores


def benchmark(args):
    banks, shared, metadata = load_data(args.dataset, args.native_size, args.input_size, args.pool_size)
    classes = DATASETS[args.dataset][1]
    ids, labels, test_labels = shared['train_ids'], shared['train_labels'], shared['test_labels']
    episodes = json.loads(str(shared['episodes']))
    rows, audit, confusion = [], [], []
    for shots in args.shots:
        for seed in SEEDS:
            support_ids = np.array(episodes[f'{seed}:{shots}'])
            support = np.searchsorted(ids, support_ids)
            if not np.array_equal(ids[support], support_ids):
                raise ValueError('Missing support images in embedding cache')
            target = labels[support]
            if not np.all(np.bincount(target, minlength=classes) == shots):
                raise ValueError('Invalid few-shot support counts')
            pool = np.setdiff1d(np.arange(len(ids)), support, assume_unique=True)
            base = train_probes(banks, support, target)
            experts, uniform = evaluate_outputs(base, banks, 'test')
            scores = dict(zip(METHODS[:4], (*experts, uniform), strict=True))
            record = dict(shots=shots, seed=seed, support_ids=support_ids.tolist(), unlabeled_pool_size=len(pool))
            if args.supervised_only:
                output_methods = METHODS[:4]
            else:
                output_methods = METHODS
                head, action, head_validation, validation = select_action(banks, support, target, pool, seed)
                fixed, trace = next(proposal(banks, base, pool, support, target, 1, 'fixed'))
                scores['Fixed-threshold SSL'] = evaluate_outputs(fixed, banks, 'test')[1]
                record.update(head=head, action=action, head_validation=head_validation,
                              validation=validation, fixed_trace=trace)
                agents = {'supervised': experts}
                versions = {'supervised': []}
                requested = {'consensus1', action}
                for mode in ('consensus', 'majority'):
                    rounds = max((int(item[-1]) for item in requested if item.startswith(mode)), default=0)
                    for step, (model, trace) in enumerate(proposal(banks, base, pool, support, target, rounds, mode), 1):
                        key = f'{mode}{step}'
                        if key in requested:
                            agents[key] = evaluate_outputs(model, banks, 'test')[0]
                            versions[key] = list(trace)
                scores['Consistency SSL'] = combine(agents['consensus1'], 'uniform')
                scores['Support-selected SSL agent'] = combine(agents[action], head)
                record.update(consistency_trace=versions['consensus1'], agent_trace=versions[action])
                for key in ('fixed_trace', 'consistency_trace', 'agent_trace'):
                    for entry in record[key]:
                        indices = np.array(entry['train_positions'], dtype=int)
                        if np.intersect1d(indices, support).size:
                            raise ValueError('Pseudo-labeled training samples overlap gold support')
                        entry['train_ids'] = ids[indices].tolist()
            audit.append(record)
            for method in output_methods:
                measures = metrics(test_labels, scores[method], classes)
                rows.append(dict(dataset=args.dataset, native_size=args.native_size, shots=shots, seed=seed,
                                 method=method, **measures))
                matrix = confusion_matrix(test_labels, scores[method].argmax(axis=-1), labels=np.arange(classes))
                confusion.append(dict(shots=shots, seed=seed, method=method, counts=matrix.tolist()))
            values = '  '.join(f'{method}: {100 * measures:.2f}' for method, measures in
                               ((row['method'], row['balanced_accuracy']) for row in rows[-len(output_methods):]))
            print(f'{shots}-shot seed {seed}: {values}', flush=True)

    name = f'{args.dataset}_{args.native_size}p_{args.input_size}i_{args.pool_size}pool_{"probe" if args.supervised_only else "ssl"}'
    run = OUTPUT / name
    run.mkdir(parents=True, exist_ok=True)
    write_csv(run / 'trials.csv', rows)
    (run / 'audit.json').write_text(json.dumps(audit, separators=(',', ':')), encoding='utf-8')
    (run / 'confusions.json').write_text(json.dumps(confusion, separators=(',', ':')), encoding='utf-8')
    (run / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    summaries = []
    for shots in args.shots:
        print(f'[{args.dataset} / {args.native_size}px / {shots}-shot, SPARSE published {REFERENCES[args.dataset][shots]:.1%}]')
        for method in output_methods:
            collected = [row for row in rows if row['shots'] == shots and row['method'] == method]
            assert len(collected) == len(SEEDS)
            summary = dict(shots=shots, method=method, sparse=100 * REFERENCES[args.dataset][shots])
            for metric in ('balanced_accuracy', 'accuracy', 'macro_f1', 'macro_auc'):
                values = 100 * np.array([row[metric] for row in collected])
                summary[f'{metric}_mean'] = values.mean()
                summary[f'{metric}_sd'] = values.std(ddof=1)
            summaries.append(summary)
            print(f"  {method:<27} {summary['balanced_accuracy_mean']:.2f} +/- {summary['balanced_accuracy_sd']:.2f}")
    write_csv(run / 'summary.csv', summaries)
    print(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--native-size', type=int, choices=(28, 64, 128), default=64)
    parser.add_argument('--input-size', type=int, default=224)
    parser.add_argument('--pool-size', type=int, default=-1)
    parser.add_argument('--shots', type=int, choices=SHOTS, nargs='+', default=list(SHOTS))
    parser.add_argument('--supervised-only', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        benchmark(args)


if __name__ == '__main__':
    main()
