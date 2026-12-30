"""Offline standard-library audit of the paired feature-selection study."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parent
GAIN = ROOT / 'results/agent_gain'
SCALE = ROOT / 'results/scale'

def load(p):
    return json.loads(p.read_text(encoding='utf8'))

def rows(name):
    with (GAIN / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def verify(p, expected):
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Unexpected content: {p.name}')

def match(x, y):
    if not math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f'{x} differs from {y}')

def main():
    audit = load(GAIN / 'audit.json')
    verify(ROOT / 'agent_gain.py', audit['script'])
    verify(ROOT / 'scale_eval.py', audit['scoring'])
    for name, sha in audit['outputs'].items():
        verify(GAIN / (name + '.csv'), sha)
    design = load(SCALE / 'design.json')
    trials = rows('trials')
    summary = rows('summary')
    match(len(trials), 90)
    match(len(summary), 6)
    decisions = {}
    for model, sha in audit['plans'].items():
        path = SCALE / model / 'sealed_30.json'
        verify(path, sha)
        seal = load(path)
        verify(SCALE / 'design.json', seal['design'])
        for task in design['tasks']:
            record = path.parent / (task['name'] + '.json')
            verify(record, seal['files'][task['name']])
            data = load(record)
            if any(data[k] != v for k, v in task.items()) or data['prompt'] != design['prompts'][task['dataset']]:
                raise ValueError('Plan and task differ')
            decisions[task['dataset'], model, task['draw']] = '+'.join(data['tools'])
    match(len(decisions), 90)
    for t in trials:
        if t['tools'] != decisions[t['dataset'], t['agent'], int(t['draw'])]:
            raise ValueError('Inconsistent action')
        match(t['delta'], float(t['hybrid']) - float(t['base']))
        match(t['delta'], float(t['random_gain']) + float(t['vs_random']))
        match(t['net'], int(t['corrected']) - int(t['spoiled']))
    for s in summary:
        def same(t):
            return (t['dataset'], t['agent']) == (s['dataset'], s['agent'])
        sample = [t for t in trials if same(t)]
        match(len(sample), 15)
        for key in ('base', 'direct', 'hybrid', 'delta'):
            match(s[key], statistics.mean(float(t[key]) for t in sample))
        x = [float(t['delta']) for t in sample]
        half_width = 2.1447866879169273 * statistics.stdev(x) / math.sqrt(15)
        match(s['lo'], statistics.mean(x) - half_width)
        match(s['hi'], statistics.mean(x) + half_width)
        match(s['delta'], sum(float(t['delta']) for t in rows('attribution') if same(t)))
        match(s['delta'], sum(float(t['contribution']) for t in rows('classes') if same(t)))
        print(s['dataset'], s['agent'], 'BA %.2f, gain %+.2f pp' % (float(s['hybrid']), float(s['delta'])))
    for t in rows('gating'):
        match(t['gain_retained'], 100*float(t['gain'])/(float(t['full'])-float(t['base'])))
        match(t['random'], float(t['base'])+int(t['count'])/int(t['total'])*(float(t['full'])-float(t['base'])))
    print('Verified 90 saved decisions, six paired summaries, class and feature totals, and routing controls.')

if __name__ == '__main__':
    main()
