"""Generate course report tables and plots from audited experiment measurements."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path('.runtime/matplotlib').resolve()))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from agent import BASELINES
from benchmark import metrics
from sota_benchmark import METHODS, OUTPUT, combine, evaluate_outputs, load_data, proposal, train_probes


PAPER = Path('paper')
FIGURES = PAPER / 'figures'
SHOTS = (5, 10, 20)
DATASETS = ('pathmnist', 'bloodmnist')
TITLES = {'pathmnist': 'PathMNIST', 'bloodmnist': 'BloodMNIST'}
NAMES = {'pathmnist': ('Adipose', 'Background', 'Debris', 'Lymphocytes', 'Mucus', 'Smooth muscle',
                      'Normal mucosa', 'Stroma', 'Tumor epithelium'),
         'bloodmnist': ('Basophil', 'Eosinophil', 'Erythroblast', 'Immature granulocyte', 'Lymphocyte',
                       'Monocyte', 'Neutrophil', 'Platelet')}
POOLS = {'pathmnist': 4096, 'bloodmnist': -1}
AGENT, SPECIALIST = METHODS[-1], METHODS[1]
TEAL, COPPER, GRAY = '#0d6570', '#a84b2a', '#61758b'


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def run_path(dataset, native):
    return OUTPUT / f'{dataset}_{native}p_224i_{POOLS[dataset]}pool_ssl'


def write_rows(name, rows):
    (PAPER / name).write_text('\n'.join(' & '.join(row) + r' \\' for row in rows) + '\n', encoding='utf-8')


def save_figure(fig, name):
    for extension in ('pdf', 'png'):
        fig.savefig(FIGURES / f'{name}.{extension}', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_performance(detail):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.75), sharey=True, layout='constrained')
    for axis, dataset in zip(axes, DATASETS, strict=True):
        conditions = detail[dataset]['conditions']
        for method, color, marker, label in ((AGENT, TEAL, 'o', 'Support-set agent'),
                                             (SPECIALIST, GRAY, 's', 'Specialist probe')):
            point = [conditions[k]['methods'][method] for k in SHOTS]
            axis.errorbar(SHOTS, [p['balanced'] for p in point], [p['sd'] for p in point],
                          color=color, marker=marker, label=label, capsize=3, markersize=4)
        axis.plot(SHOTS, [conditions[k]['reference'] for k in SHOTS], '--^', color=COPPER, label='SPARSE (reported)')
        axis.set(title=TITLES[dataset], xlabel='Labeled images per class', xticks=SHOTS, ylim=(74, 100))
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.22)
    axes[0].set_ylabel('Balanced accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, fontsize=8, frameon=False)
    save_figure(fig, 'sota-performance')


def plot_resolution(detail):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.55), sharey=True, layout='constrained')
    for axis, dataset in zip(axes, DATASETS, strict=True):
        profiles = detail[dataset]['resolution']
        native = sorted(profiles)
        for shots, color, marker in zip(SHOTS, (GRAY, COPPER, TEAL), ('s', '^', 'o'), strict=True):
            axis.plot(native, [profiles[n][shots] for n in native], marker=marker, color=color, label=f'{shots} shots')
        axis.set(title=TITLES[dataset], xlabel='Native image side (pixels)', xticks=native, ylim=(80, 100))
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.22)
    axes[0].set_ylabel('Balanced accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, fontsize=8, frameon=False)
    save_figure(fig, 'sota-resolution')


def plot_method():
    fig, ax = plt.subplots(figsize=(6.2, 2.65))
    ax.set(xlim=(0, 6.2), ylim=(0, 2.65))
    ax.axis('off')
    boxes = [(0.05, 1.59, 'Gold support\nThree-fold split'), (2.2, 1.59, 'Score heads and\nadaptation actions'),
             (4.35, 1.59, 'Commit head\nand action'), (0.05, .25, 'Unlabeled train\nTwo encoders × two views'),
             (2.2, .25, 'Filter pseudo-labels\nand refit if selected'), (4.35, .25, 'Evaluate once on\nofficial test images')]
    for x, y, caption in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 1.77, .72, boxstyle='round,pad=0.025,rounding_size=.055',
                                   facecolor='#eaf4f3' if y > 1 else '#f1f4f7', edgecolor=TEAL))
        ax.text(x + .885, y + .36, caption, ha='center', va='center', fontsize=8.6, color='#173442')
    arrows = [((1.87, y), (2.14, y)) for y in (1.95, .61)]
    arrows += [((4.02, y), (4.30, y)) for y in (1.95, .61)]
    arrows += [((5.19, 1.53), (5.19, 1.03)), ((3.12, 1.02), (3.12, 1.55))]
    for start, end in arrows:
        ax.annotate('', end, start, arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.2))
    save_figure(fig, 'sota-method')


def collect_confusion(dataset, trial_rows):
    run = run_path(dataset, 128)
    source = run / 'confusions.json'
    if source.exists():
        entries = json.loads(source.read_text(encoding='utf-8'))
        selected = sorted((entry for entry in entries if entry['shots'] == 20 and entry['method'] == AGENT),
                          key=lambda entry: entry['seed'])
        if len(selected) == 10:
            return np.array([entry['counts'] for entry in selected])

    banks, share, _ = load_data(dataset, 128, 224, POOLS[dataset])
    ids, labels, test = share['train_ids'], share['train_labels'], share['test_labels']
    audit = json.loads((run / 'audit.json').read_text(encoding='utf-8'))
    trials = {int(row['seed']): row for row in trial_rows if int(row['shots']) == 20 and row['method'] == AGENT}
    selected = []
    with threadpool_limits(limits=4):
        for entry in sorted((r for r in audit if r['shots'] == 20), key=lambda r: r['seed']):
            support = np.searchsorted(ids, entry['support_ids'])
            gold = labels[support]
            model = train_probes(banks, support, gold)
            action = entry['action']
            if action != 'supervised':
                pool = np.setdiff1d(np.arange(len(ids)), support, assume_unique=True)
                for model, _ in proposal(banks, model, pool, support, gold, int(action[-1]), action[:-1]):
                    pass
            probability = combine(evaluate_outputs(model, banks, 'test')[0], entry['head'])
            n_classes = len(NAMES[dataset])
            result = metrics(test, probability, n_classes)
            assert abs(result['balanced_accuracy'] - float(trials[entry['seed']]['balanced_accuracy'])) < 1e-8
            selected.append(confusion_matrix(test, probability.argmax(axis=1), labels=np.arange(n_classes)))
    return np.array(selected)


def plot_confusion(counts):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.35), layout='constrained')
    for axis, dataset in zip(axes, DATASETS, strict=True):
        matrix = counts[dataset] / counts[dataset].sum(axis=1, keepdims=True)
        colored = axis.imshow(matrix, vmin=0, vmax=1, cmap='Blues')
        ids = np.arange(len(matrix))
        axis.set(title=TITLES[dataset], xticks=ids, yticks=ids, xlabel='Predicted class ID', ylabel='True class ID')
        for a, b in np.ndindex(matrix.shape):
            if a == b or matrix[a, b] >= .035:
                axis.text(b, a, format(matrix[a, b] * 100, '.0f'), fontsize=7.2, ha='center', va='center',
                          color='white' if matrix[a, b] > .55 else '#173442')
    fig.colorbar(colored, ax=axes, fraction=.035, pad=.02, label='Fraction within true class')
    save_figure(fig, 'sota-confusion')


def collect():
    comparison = read_csv(OUTPUT / 'comparison.csv')
    paired = read_csv(OUTPUT / 'paired_differences.csv')
    classical_rows = read_csv(OUTPUT / 'classical_summary.csv')
    detail, confusions = {}, {}
    for dataset in DATASETS:
        run = run_path(dataset, 128)
        records = read_csv(run / 'summary.csv')
        audits = json.loads((run / 'audit.json').read_text(encoding='utf-8'))
        strategies = [r for r in paired if r['dataset'] == dataset and r['native_size'] == '128']
        conditions = {}
        for k in SHOTS:
            rows = [r for r in records if int(r['shots']) == k]
            stats = {r['method']: dict(balanced=float(r['balanced_accuracy_mean']), sd=float(r['balanced_accuracy_sd']),
                                      accuracy=float(r['accuracy_mean']), f1=float(r['macro_f1_mean']),
                                      auc=float(r['macro_auc_mean'])) for r in rows}
            baselines = [r for r in classical_rows if r['dataset'] == dataset and r['native_size'] == '128' and int(r['shots']) == k]
            assert len(baselines) == len(BASELINES)
            conditions[k] = dict(reference=float(rows[0]['sparse']), methods=stats,
                                 classical={r['method']: [float(r['balanced_accuracy']), float(r['sample_sd'])] for r in baselines},
                                 paired={r['comparator']: [float(r[key]) for key in ('delta', 'lower', 'upper')]
                                         for r in strategies if int(r['shots']) == k},
                                 supervised=sum(r['shots'] == k and r['action'] == 'supervised' for r in audits))
        matrix = collect_confusion(dataset, read_csv(run / 'trials.csv')).sum(axis=0)
        confusions[dataset] = matrix
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        recall = normalized.diagonal().copy()
        np.fill_diagonal(normalized, -1)
        a, b = np.unravel_index(normalized.argmax(), matrix.shape)
        resolutions = {}
        for row in comparison:
            if row['dataset'] == dataset and row['method'] == AGENT:
                resolutions.setdefault(int(row['native_size']), {})[int(row['shots'])] = float(row['balanced_accuracy'])
        detail[dataset] = dict(conditions=conditions, resolution=resolutions,
                               error=dict(true=NAMES[dataset][a], predicted=NAMES[dataset][b], rate=float(normalized[a, b]),
                                          min_recall=float(recall.min()), min_label=NAMES[dataset][int(recall.argmin())]))
    return detail, confusions


def make_tables(detail):
    agent_label = 'Support-set agent'
    rows, classical, secondary, pairs = [], [], [], []
    grid = [(dataset, k) for dataset in DATASETS for k in SHOTS]
    for method in METHODS:
        cells = [agent_label if method == AGENT else method]
        for dataset, k in grid:
            value = detail[dataset]['conditions'][k]['methods'][method]
            cells.append(f"{value['balanced']:.2f} $\\pm$ {value['sd']:.2f}")
        rows.append(cells)
    rows.append(['SPARSE ensemble (reported)'] + [f"{detail[d]['conditions'][k]['reference']:.1f}" for d, k in grid])
    for method in BASELINES:
        cells = [method]
        for dataset, k in grid:
            mean, sd = detail[dataset]['conditions'][k]['classical'][method]
            cells.append(f'{mean:.2f} $\\pm$ {sd:.2f}')
        classical.append(cells)
    for dataset, k in grid:
        condition = detail[dataset]['conditions'][k]
        measures = condition['methods'][AGENT]
        gap = measures['balanced'] - condition['reference']
        secondary.append([TITLES[dataset], str(k), *(f'{measures[name]:.2f}' for name in ('accuracy', 'f1', 'auc')), f'{gap:+.2f}'])
        cells = [TITLES[dataset], str(k)]
        for control in (SPECIALIST, 'Uniform fusion', 'Fixed-threshold SSL'):
            difference, lo, hi = condition['paired'][control]
            cells.append(f'{difference:+.2f} [{lo:+.2f}, {hi:+.2f}]')
        pairs.append([*cells, f"{condition['supervised']}/10"])
    for name, table in [('sota-main-rows.tex', rows), ('sota-classical-rows.tex', classical),
                        ('sota-secondary-rows.tex', secondary), ('sota-pair-rows.tex', pairs)]:
        write_rows(name, table)


def main():
    FIGURES.mkdir(exist_ok=True)
    detail, confusion = collect()
    make_tables(detail)
    plot_performance(detail)
    plot_resolution(detail)
    plot_method()
    plot_confusion(confusion)
    (OUTPUT / 'report.json').write_text(json.dumps(detail, indent=2), encoding='utf-8')
    for dataset, result in detail.items():
        print(dataset, [round(row['methods'][AGENT]['balanced'], 2) for row in result['conditions'].values()], result['error'])


if __name__ == '__main__':
    main()
