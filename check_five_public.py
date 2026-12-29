"""Recompute the public summaries from per-draw records with the Python standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'five'


def read(name):
    with (OUT / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(actual, expected):
    if not math.isclose(float(actual), float(expected), abs_tol=1e-8, rel_tol=1e-10):
        raise ValueError(f'Expected {expected}, got {actual}')


def main():
    for name, value in json.loads((OUT / 'sealed.json').read_text('utf8')).items():
        if not name.endswith('.npz') and hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != value:
            raise ValueError(f'Archived input differs: {name}')
    data = read('trials')
    table = read('summary')
    paired = read('paired')
    scores = {(r['dataset'], r['shot'], r['method'], int(r['seed'])): r for r in data}
    check(len(data), 900)
    check(len(scores), 900)
    check(len({(r['dataset'], r['shot'], r['method']) for r in table}), 90)
    check(len(paired), 108)

    def vector(row, method, metric='ba'):
        return [float(scores[row['dataset'], row['shot'], method, s][metric]) for s in range(10)]

    for row in table:
        for m in ('ba', 'acc', 'macro_f1'):
            v = vector(row, row['method'], m)
            check(mean(v), row[m])
            check(stdev(v), row[m + '_sd'])
    for row in paired:
        a, b = vector(row, row['model']), vector(row, row['control'])
        v = [x - y for x, y in zip(a, b, strict=True)]
        # Two-sided 95% Student interval for ten paired draws (nine degrees of freedom).
        width = 2.2621571628540993 * stdev(v) / math.sqrt(10)
        for field, result in [('delta', mean(v)), ('lo', mean(v) - width), ('hi', mean(v) + width),
                              ('wins', sum(x > 0 for x in v)), ('ties', v.count(0)),
                              ('losses', sum(x < 0 for x in v))]:
            check(result, row[field])
    swaps = read('swap_trials')
    check(len(swaps), 600)
    summaries = read('swap_summary')
    check(len(summaries), 6)
    for row in summaries:
        group = {(int(r['seed']), int(r['weights_from_seed'])): float(r['ba'])
                 for r in swaps if (r['dataset'], r['shot']) == (row['dataset'], row['shot'])}
        check(len(group), 100)
        own = vector(row, 'agent')
        other = []
        for seed in range(10):
            check(own[seed], group[seed, seed])
            other.append(mean(group[seed, i] for i in range(10) if i != seed))
        check(mean(own), row['own'])
        check(mean(other), row['other'])
        check(mean(own) - mean(other), row['delta'])
        check(sum(x > y for x, y in zip(own, other, strict=True)), row['positive'])
    print('Passed: 900 trial records, 90 aggregate rows, 108 paired contrasts and 600 weight checks.')


if __name__ == '__main__':
    main()
