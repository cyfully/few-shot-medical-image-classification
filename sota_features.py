"""Cache aligned frozen features for the high-resolution and semi-supervised experiments."""

import argparse
import json
import sys
import time
from pathlib import Path

for dependency in ('.runtime/directml', '.runtime/experiment-packages'):
    sys.path.insert(0, str(Path(dependency).resolve()))

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

from features import DATA, DATASETS, MD5_64, MODEL_SHA256, SEEDS, make_episodes, read_selected_images, resize_position_grid, sha
from vit_export import export_vit, summaries


MD5_128 = {'pathmnist': 'ac42d08fb904d92c244187169d1fd1d9', 'bloodmnist': 'adace1e0ed228fccda1f39692059dd4c'}
CHECKPOINTS = {
    'dinov2': ('dinov2-small.onnx', MODEL_SHA256),
    'dinobloom': ('dinobloom-small.safetensors', 'a7aa4f35e0fdc34c1ce25962db2511df895a96201f2cebe19dd3b3539ab93b26'),
    'phikon': ('phikon-v2.safetensors', '261ae680fa699b3b951597fd57aa19c02ef735805acb104b93af69b36d928569'),
}
POOL_SEED = 41098
VIEWS = ('cls', 'patch', 'texture')
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def feature_path(dataset, native_size, encoder, input_size, pool_size):
    return DATA / 'sota_features' / f'{dataset}_{native_size}_{encoder}_{input_size}_{pool_size}.npz'


def choose_training_indices(labels, classes, pool_size):
    episode_ids = make_episodes(labels, classes)
    support = np.unique(np.concatenate(list(episode_ids.values())))
    remaining = np.setdiff1d(np.arange(len(labels)), support, assume_unique=True)
    if pool_size < 0:
        selected = np.arange(len(labels))
    else:
        rng = np.random.default_rng(POOL_SEED)
        pool = rng.choice(remaining, min(pool_size, len(remaining)), replace=False)
        selected = np.sort(np.concatenate((support, pool)))
    return selected, episode_ids


def compiled_graph(name, size, half=False):
    filename, expected_hash = CHECKPOINTS[name]
    source = DATA / filename
    if sha(source, 'sha256') != expected_hash:
        raise ValueError(f'Checkpoint SHA256 mismatch: {source}')
    precision = '_half' if half else ''
    target = DATA / 'sota_features' / f'{name}_{size}_{expected_hash[:8]}{precision}.onnx'
    if not target.exists():
        if name == 'dinov2':
            model = onnx.load_model_from_string(resize_position_grid(source, size))
            graph = model.graph
            for dim, value in zip(graph.input[0].type.tensor_type.shape.dim[1:], (3, size, size), strict=True):
                dim.dim_value = value
            summaries(graph, 384, graph.output[0].name, model.opset_import[0].version)
        else:
            model = export_vit(source, name, size, half)
        onnx.checker.check_model(model)
        temporary = target.with_suffix('.tmp.onnx')
        onnx.save_model(model, temporary)
        temporary.replace(target)
    return target, expected_hash


class Encoder:
    def __init__(self, name, size, batch_size, threads, provider):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        self.gpu = provider != 'cpu' and 'DmlExecutionProvider' in ort.get_available_providers()
        if provider == 'directml' and not self.gpu:
            raise RuntimeError('DirectML package is unavailable to this process')
        self.half = self.gpu and name == 'phikon'
        graph, self.model_hash = compiled_graph(name, size, self.half)
        if self.gpu:
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.add_free_dimension_override_by_name('batch' if name != 'dinov2' else 'batch_size', batch_size)
        providers = ['DmlExecutionProvider', 'CPUExecutionProvider'] if self.gpu else ['CPUExecutionProvider']
        self.session = ort.InferenceSession(str(graph), options, providers=providers)
        if provider == 'directml' and 'DmlExecutionProvider' not in self.session.get_providers():
            raise RuntimeError('ONNX Runtime failed to initialize DirectML')
        self.input_name = self.session.get_inputs()[0].name
        self.size, self.batch = size, batch_size

    def encode(self, images, split):
        parts = {view: [] for view in VIEWS}
        for start in range(0, len(images), self.batch):
            chunk = images[start:start + self.batch]
            resized = np.stack([
                np.asarray(Image.fromarray(img).resize((self.size, self.size), Image.Resampling.BICUBIC))
                for img in chunk
            ]).astype(np.float32) / 255
            if self.gpu and len(chunk) < self.batch:
                resized = np.concatenate((resized, np.repeat(resized[-1:], self.batch - len(chunk), axis=0)))
            features = []
            for pixels in (resized, resized[:, ::-1, ::-1]):
                input_array = ((pixels - MEAN) / STD).transpose(0, 3, 1, 2).copy()
                if self.half:
                    input_array = input_array.astype(np.float16)
                features.append(self.session.run(list(VIEWS), {self.input_name: input_array}))
            for index, name in enumerate(VIEWS):
                parts[name].append(np.stack((features[0][index][:len(chunk)], features[1][index][:len(chunk)]), axis=1))
            if start % (self.batch * 50) == 0:
                print(f'{split}: {start + len(chunk)}/{len(images)}', flush=True)
        result = {view: np.concatenate(pieces) for view, pieces in parts.items()}
        if not all(np.isfinite(x).all() for x in result.values()):
            raise ValueError('Encoder produced non-finite embeddings')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--encoder', required=True, choices=CHECKPOINTS)
    parser.add_argument('--native-size', type=int, choices=(28, 64, 128), default=64)
    parser.add_argument('--input-size', type=int, default=224)
    parser.add_argument('--pool-size', type=int, default=-1, help='Random training pool outside all support episodes, -1 uses all train images')
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--provider', choices=['auto', 'cpu', 'directml'], default='auto')
    args = parser.parse_args()
    if args.pool_size < -1 or args.batch_size < 1:
        parser.error('Invalid pool or batch size')
    target = feature_path(args.dataset, args.native_size, args.encoder, args.input_size, args.pool_size)
    if target.exists():
        print(f'Reusing {target}', flush=True)
        return
    target.parent.mkdir(exist_ok=True)
    md5, classes, n_train, n_test = DATASETS[args.dataset]
    stem = args.dataset if args.native_size == 28 else f'{args.dataset}_{args.native_size}'
    expected = {28: md5, 64: MD5_64[args.dataset], 128: MD5_128[args.dataset]}[args.native_size]
    source = DATA / f'{stem}.npz'
    if sha(source, 'md5') != expected:
        raise ValueError(f'Official archive did not pass MD5 verification: {source}')

    start = time.perf_counter()
    encoder = Encoder(args.encoder, args.input_size, args.batch_size, args.threads, args.provider)
    print(f'Session providers: {encoder.session.get_providers()}', flush=True)
    with np.load(source, allow_pickle=False) as archive, np.load(DATA / f'{args.dataset}.npz', allow_pickle=False) as reference:
        train_labels = archive['train_labels'].reshape(-1)
        test_labels = archive['test_labels'].reshape(-1)
        if (len(train_labels), len(test_labels)) != (n_train, n_test):
            raise ValueError('Unexpected official split sizes')
        if not (np.array_equal(train_labels, reference['train_labels'].reshape(-1))
                and np.array_equal(test_labels, reference['test_labels'].reshape(-1))):
            raise ValueError('Official class label order differs at this resolution')
        train_ids, episodes = choose_training_indices(train_labels, classes, args.pool_size)
        train_embeddings = encoder.encode(read_selected_images(archive, train_ids, args.native_size), 'train')
        test_embeddings = encoder.encode(archive['test_images'], 'test')

    metadata = dict(dataset=args.dataset, encoder=args.encoder, native_size=args.native_size,
                    input_size=args.input_size, clone_seed=POOL_SEED, seed_count=len(SEEDS), pool_size=args.pool_size,
                    model_sha256=encoder.model_hash, data_md5=expected, batches=args.batch_size,
                    providers=encoder.session.get_providers(), precision='fp16' if encoder.half else 'fp32',
                    seconds=time.perf_counter() - start)
    temporary = target.with_suffix('.tmp.npz')
    np.savez_compressed(
        temporary, train_ids=train_ids, train_labels=train_labels[train_ids], test_labels=test_labels,
        episodes=json.dumps({f'{seed}:{shots}': ids.tolist() for (seed, shots), ids in episodes.items()}),
        metadata=json.dumps(metadata), **{f'train_{name}': x for name, x in train_embeddings.items()},
        **{f'test_{name}': x for name, x in test_embeddings.items()},
    )
    temporary.replace(target)
    print(f'Complete in {metadata["seconds"]:.0f}s: {target}', flush=True)


if __name__ == '__main__':
    main()
