"""Offline consistency check for the public selection study. Python 3.10+, no dependencies."""
from pathlib import Path
from statistics import mean
from math import isclose, tanh
import csv
import json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'learned_policy'
METHODS = ['Random', 'Rule', 'Uniform switch', 'Learned Q']
SEEDS = range(80101, 80181)


def rows(name):
    with (OUT / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def forward(state, w):
    x = [max(-2.5, min(2.5, (v - m) / sd))
         for v, m, sd in zip(state, w['mean'], w['scale'], strict=True)]

    def affine(v, weights, bias):
        return [b + sum(a * row[j] for a, row in zip(v, weights, strict=True))
                for j, b in enumerate(bias)]

    h = [tanh(a) for a in affine(x, w['w1'], w['b1'])]
    return [10 * q for q in affine(h, w['w2'], w['b2'])]


def check():
    primary = [r for r in rows('trials.csv') if r['group'] == 'fresh' and r['split'] == 'test']
    results = primary + rows('extension_trials.csv')
    scores = {(r['dataset'], int(r['budget']), int(r['seed']), r['method']): float(r['acc'])
              for r in results}
    assert len(scores) == len(results) == 1920
    combined = rows('combined_80.csv')
    assert len(combined) == 6
    for r in combined:
        task, n = r['dataset'], int(r['budget'])
        for method in METHODS:
            m = mean(scores[task, n, seed, method] for seed in SEEDS)
            assert isclose(m, float(r[method]), abs_tol=1e-9)
        for control, column in zip(METHODS[:3], ['random', 'rule', 'uniform_switch'], strict=True):
            gain = mean(scores[task, n, i, 'Learned Q'] - scores[task, n, i, control] for i in SEEDS)
            assert isclose(gain, float(r['delta_vs_' + column]), abs_tol=1e-9)
    html = (ROOT / 'docs' / 'replay.html').read_text(encoding='utf-8')
    db, _ = json.JSONDecoder().raw_decode(html.split('const db=', 1)[1])
    count = 0
    for task in ('pathmnist', 'bloodmnist'):
        records = json.loads((OUT / (task + '_extended.json')).read_text(encoding='utf-8'))
        runs = {r['seed']: r['rounds'] for r in records if r['method'] == 'Learned Q'}
        assert set(runs) == set(SEEDS)
        weights = db[task]['w']
        for seed, rounds in runs.items():
            replay = db[task]['runs'][str(seed)]
            assert len(rounds) == len(replay) == 7
            for j, (s, step) in enumerate(zip(replay, rounds, strict=True)):
                assert s['k'] == step['budget'] and s['counts'] == step['counts']
                assert s['s'] == step['state'] and s['a'] == step['action']
                if j in (2, 4, 6):
                    assert s['acc'] == [round(scores[task, s['k'], seed, m], 5) for m in METHODS]
                if j:
                    q = forward(s['s'], weights)
                    assert all(isclose(x, y, abs_tol=1e-8) for x, y in zip(q, step['q'], strict=True))
                    assert q.index(max(q)) == step['action']
                    count += 1
    assert count == 960
    print('Verified 1,920 recorded accuracies against the aggregate tables and replayed 960 decisions.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so the consistency checks are enabled.')
    check()
