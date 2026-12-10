"""Run matched official-test evaluation and record trial metrics and routing decisions."""

import argparse
import csv
import json
import platform
import time

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from agent import AGENT, EXPERTS, RoutingAgent, baseline_scores, subset
from features import DATA, DATASETS, RESULTS, VIEWS, dataset_stem


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(labels, probability, classes):
    predicted = probability.argmax(axis=1)
    return dict(
        accuracy=accuracy_score(labels, predicted),
        balanced_accuracy=balanced_accuracy_score(labels, predicted),
        macro_f1=f1_score(labels, predicted, average='macro'),
        macro_auc=roc_auc_score(labels, probability, average='macro', multi_class='ovr', labels=np.arange(classes)),
    )


def benchmark(data_name, native_size):
    classes = DATASETS[data_name][1]
    stem = dataset_stem(data_name, native_size)
    path = DATA / 'features' / f'{stem}.npz'
    with np.load(path, allow_pickle=False) as cache:
        ids, labels, test_labels = cache['train_ids'], cache['y_train'], cache['y_test']
        episodes = json.loads(str(cache['episode_ids']))
        local_train = {view: cache[view][:len(ids)] for view in (*VIEWS, 'stain')}
        test = {view: cache[view][len(ids):] for view in (*VIEWS, 'stain')}
        metadata = {key: cache[key].item() for key in (
            'model_sha256', 'data_md5', 'image_size', 'extraction_seconds', 'encoder_threads', 'encoder_batch_size'
        )}
    metadata.update(n_train_encoded=len(ids), n_test=len(test_labels), platform=platform.platform(),
                    python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                    native_size=native_size)
    metric_rows, audits, confusions, examples = [], [], [], []
    for key, episode_ids in episodes.items():
        seed, shots = (int(value) for value in key.split(':'))
        index = np.searchsorted(ids, episode_ids)
        y = labels[index]
        if not np.array_equal(ids[index], episode_ids) or not np.all(np.bincount(y, minlength=classes) == shots):
            raise ValueError(f'Invalid support episode: {data_name} {key}')
        support = subset(local_train, index)
        start = time.perf_counter()
        agent = RoutingAgent(classes, seed).fit(support, y)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        outputs = agent.predict(test, controls=True)
        predict_seconds = time.perf_counter() - start
        stainfree = RoutingAgent(classes, seed).fit(
            {view: support[view] for view in VIEWS}, y,
            experts=tuple(expert for expert in EXPERTS if expert[0] != 'stain'),
        )
        outputs['No stain'] = stainfree.predict({view: test[view] for view in VIEWS})[AGENT]
        baselines, svm = baseline_scores(support, test, y, classes, seed)
        outputs.update(baselines)
        for name, probability in outputs.items():
            scores = metrics(test_labels, probability, classes)
            metric_rows.append(dict(dataset=data_name, shots=shots, seed=seed, method=name, **scores))
            matrix = confusion_matrix(test_labels, probability.argmax(axis=1), labels=np.arange(classes))
            confusions.append(dict(shots=shots, seed=seed, method=name, counts=matrix.tolist()))
        audits.append(dict(shots=shots, seed=seed, train_ids=episode_ids, train_labels=y.tolist(),
                           fit_seconds=fit_seconds, predict_seconds=predict_seconds,
                           svm_C=svm[0], svm_gamma=svm[1], **agent.audit))
        if seed == 0 and shots == 20:
            for idx, (true, probability) in enumerate(zip(test_labels, outputs[AGENT], strict=True)):
                examples.append(dict(test_index=idx, label=int(true), prediction=int(probability.argmax()),
                                     **{f'p{i}': float(score) for i, score in enumerate(probability)}))
        print(f'{data_name:11} {shots:2}-shot seed {seed}: agent {metric_rows[-len(outputs)]["accuracy"]:.2%}', flush=True)
    write_csv(RESULTS / f'{stem}_trials.csv', metric_rows)
    write_csv(RESULTS / f'{stem}_seed0_20shot.csv', examples)
    for label, content in [('audit', audits), ('confusions', confusions), ('metadata', metadata)]:
        (RESULTS / f'{stem}_{label}.json').write_text(
            json.dumps(content, ensure_ascii=False, separators=(',', ':')), encoding='utf-8'
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--native-size', type=int, choices=(28, 64), default=28)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        for name in args.datasets:
            benchmark(name, args.native_size)


if __name__ == '__main__':
    main()
