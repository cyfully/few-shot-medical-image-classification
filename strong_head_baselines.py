"""Re-run existing classifier heads with the same high-resolution foundation features."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from agent import BASELINES, baseline_scores
from benchmark import metrics, write_csv
from features import DATASETS, SEEDS, SHOTS
from sota_benchmark import OUTPUT, SPECIALISTS, unit
from sota_features import VIEWS, feature_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--native-size', type=int, choices=(28, 64, 128), default=64)
    parser.add_argument('--input-size', type=int, default=224)
    parser.add_argument('--pool-size', type=int, default=-1)
    args = parser.parse_args()
    names = ('dinov2', SPECIALISTS[args.dataset])
    archives = [feature_path(args.dataset, args.native_size, model, args.input_size, args.pool_size) for model in names]
    with np.load(archives[0], allow_pickle=False) as general, np.load(archives[1], allow_pickle=False) as specialist:
        for key in ('train_ids', 'train_labels', 'test_labels', 'episodes'):
            if not np.array_equal(general[key], specialist[key]):
                raise ValueError(f'Embedding cache mismatch: {key}')
        ids, labels, test_labels = (general[key] for key in ('train_ids', 'train_labels', 'test_labels'))
        episodes = json.loads(str(general['episodes']))
        bank = {split: {view: np.concatenate([unit(archive[f'{split}_{view}'].mean(axis=1))
                                             for archive in (general, specialist)], axis=1)
                        for view in VIEWS} for split in ('train', 'test')}
    classes = DATASETS[args.dataset][1]
    rows = []
    with threadpool_limits(limits=4):
        for shots in SHOTS:
            for seed in SEEDS:
                support = np.searchsorted(ids, episodes[f'{seed}:{shots}'])
                features = {view: values[support] for view, values in bank['train'].items()}
                scores, _ = baseline_scores(features, bank['test'], labels[support], classes, seed)
                for name in BASELINES:
                    rows.append(dict(dataset=args.dataset, native_size=args.native_size, shots=shots, seed=seed,
                                     method=name, **metrics(test_labels, scores[name], classes)))
            print(f'{args.dataset} {args.native_size}px {shots}-shot: {len(BASELINES)} heads checked', flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f'{args.dataset}_{args.native_size}p_{args.input_size}i_{args.pool_size}pool_classical.csv'
    write_csv(path, rows)
    print(path)


if __name__ == '__main__':
    main()
