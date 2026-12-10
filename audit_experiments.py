"""Audit completed high-resolution experiment runs and report paired contrasts."""

from collections import Counter
import csv
import json

import numpy as np

from agent import BASELINES
from benchmark import write_csv
from features import DATASETS, SEEDS
from sota_benchmark import METHODS, OUTPUT, REFERENCES


AGENT = METHODS[-1]
SUPERVISED_SPECIALIST = METHODS[1]


def method_results(records, shots, method, metric='balanced_accuracy'):
    by_seed = {int(row['seed']): float(row[metric]) * 100 for row in records
               if int(row['shots']) == shots and row['method'] == method}
    if set(by_seed) != set(SEEDS):
        raise ValueError(f'Incomplete seed coverage: {shots} {method}')
    return np.array([by_seed[seed] for seed in SEEDS])


def main():
    summaries, paired_rows = [], []
    resolution_groups = {}
    rng = np.random.default_rng(2026)
    draws = rng.integers(0, len(SEEDS), size=(10_000, len(SEEDS)))
    for summary_file in sorted(OUTPUT.glob('*/summary.csv')):
        folder = summary_file.parent
        trials = folder / 'trials.csv'
        with trials.open(newline='', encoding='utf-8') as stream:
            records = list(csv.DictReader(stream))
        audits = json.loads((folder / 'audit.json').read_text(encoding='utf-8'))
        metadata = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
        dataset, native = records[0]['dataset'], int(records[0]['native_size'])
        shots_list = sorted({int(row['shots']) for row in records})
        methods = [method for method in METHODS if any(row['method'] == method for row in records)]
        expected = {(shots, seed, method) for shots in shots_list for seed in SEEDS for method in methods}
        actual = {(int(row['shots']), int(row['seed']), row['method']) for row in records}
        if len(records) != len(expected) or actual != expected or len(audits) != len(shots_list) * len(SEEDS):
            raise ValueError(f'Count or seed mismatch in {folder}')
        n_classes, n_train = DATASETS[dataset][1:3]
        for audit in audits:
            support = set(audit['support_ids'])
            if len(support) != n_classes * audit['shots'] or not support.issubset(range(n_train)):
                raise ValueError(f'Invalid labeled indices in {folder}')
            for key in ('fixed_trace', 'consistency_trace', 'agent_trace'):
                for step in audit.get(key, []):
                    pseudo = set(step['train_ids'])
                    if pseudo & support or len(pseudo) != step['count'] or not pseudo.issubset(range(n_train)):
                        raise ValueError(f'Invalid pseudo-label provenance in {folder}')
        resolution_key = dataset, metadata[0]['input_size'], metadata[0]['pool_size'], tuple(methods)
        resolution_groups.setdefault(resolution_key, {})[native] = (records, audits, methods)
        for shots in shots_list:
            published = REFERENCES[dataset][shots] * 100
            for method in methods:
                values = method_results(records, shots, method)
                mean = values.mean()
                accuracy = method_results(records, shots, method, 'accuracy').mean()
                summaries.append(dict(run=folder.name, dataset=dataset, native_size=native, shots=shots,
                                      method=method, balanced_accuracy=mean, sample_sd=values.std(ddof=1),
                                      accuracy=accuracy,
                                      published_sparse=published, difference_from_reference=mean - published,
                                      pool_size=metadata[0]['pool_size']))
            if AGENT in methods:
                agent = method_results(records, shots, AGENT)
                actions = Counter(audit['action'] for audit in audits if audit['shots'] == shots)
                for comparator in (SUPERVISED_SPECIALIST, 'Uniform fusion', 'Fixed-threshold SSL'):
                    delta = agent - method_results(records, shots, comparator)
                    lo, hi = np.quantile(delta[draws].mean(axis=1), [.025, .975])
                    paired_rows.append(dict(run=folder.name, dataset=dataset, native_size=native, shots=shots,
                                            comparator=comparator, delta=delta.mean(), lower=lo, upper=hi,
                                            action_counts=json.dumps(actions, separators=(',', ':'))))
    if not summaries:
        raise FileNotFoundError('No completed experiments were found')
    write_csv(OUTPUT / 'comparison.csv', summaries)
    if paired_rows:
        write_csv(OUTPUT / 'paired_differences.csv', paired_rows)
    resolution_rows = []
    for (dataset, input_size, pool_size, _), by_size in resolution_groups.items():
        sizes = sorted(by_size)
        for lower_size, upper_size in zip(sizes, sizes[1:]):
            before, before_audit, methods = by_size[lower_size]
            after, after_audit, _ = by_size[upper_size]
            for shots in sorted({int(row['shots']) for row in before} & {int(row['shots']) for row in after}):
                support_sets = [{r['seed']: r['support_ids'] for r in a if r['shots'] == shots}
                                for a in (before_audit, after_audit)]
                if support_sets[0] != support_sets[1]:
                    raise ValueError(f'Resolution comparison has different support examples: {dataset} {shots}')
                for method in methods:
                    delta = method_results(after, shots, method) - method_results(before, shots, method)
                    lo, hi = np.quantile(delta[draws].mean(axis=1), [.025, .975])
                    resolution_rows.append(dict(dataset=dataset, input_size=input_size, pool_size=pool_size,
                                                lower_size=lower_size, upper_size=upper_size, shots=shots,
                                                method=method, delta=delta.mean(), lower=lo, upper=hi))
    if resolution_rows:
        write_csv(OUTPUT / 'paired_resolution.csv', resolution_rows)
    classical_rows = []
    for trial_file in sorted(OUTPUT.glob('*_classical.csv')):
        with trial_file.open(newline='', encoding='utf-8') as stream:
            records = list(csv.DictReader(stream))
        dataset, native = records[0]['dataset'], int(records[0]['native_size'])
        shots_list = sorted({int(row['shots']) for row in records})
        expected = {(shots, seed, method) for shots in shots_list for seed in SEEDS for method in BASELINES}
        actual = {(int(row['shots']), int(row['seed']), row['method']) for row in records}
        if actual != expected or len(records) != len(expected):
            raise ValueError(f'Baseline coverage mismatch: {trial_file}')
        for shots in shots_list:
            for method in BASELINES:
                values = method_results(records, shots, method)
                classical_rows.append(dict(run=trial_file.stem, dataset=dataset, native_size=native,
                                           shots=shots, method=method, balanced_accuracy=values.mean(),
                                           sample_sd=values.std(ddof=1)))
    if classical_rows:
        write_csv(OUTPUT / 'classical_summary.csv', classical_rows)
    print(f'Validated {len(summaries)} aggregate cells and {len(paired_rows)} paired contrasts.')


if __name__ == '__main__':
    main()
