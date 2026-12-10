"""Extract frozen, per-image features for the predeclared benchmark episodes."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from PIL import Image


DATA = Path('data')
RESULTS = Path('results')
SEEDS = tuple(range(10))
SHOTS = (5, 10, 20)
DATASETS = {
    'pathmnist': ('a8b06965200029087d5bd730944a56c1', 9, 89996, 7180),
    'bloodmnist': ('7053d0359d879ad8a5505303e11de1dc', 8, 11959, 3421),
}
MD5_64 = {'pathmnist': '55aa9c1e0525abe5a6b9d8343a507616', 'bloodmnist': '2b94928a2ae4916078ca51e05b6b800b'}
VIEWS = ('cls', 'patch', 'texture')
MODEL_SHA256 = '83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea'
ENCODER_SIZE = 112


def sha(path, algorithm):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def make_episodes(labels, classes):
    populations = [np.flatnonzero(labels == label) for label in range(classes)]
    episodes = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        sampled = [rng.choice(pool, max(SHOTS), replace=False) for pool in populations]
        for shots in SHOTS:
            episodes[seed, shots] = np.sort(np.concatenate([ids[:shots] for ids in sampled]))
    return episodes


def color_features(images):
    rgb = images.astype(np.float32) / 255
    red, green, blue = np.moveaxis(rgb, -1, 0)
    channels = np.stack((red, green, blue, red - green, blue - green), axis=-1)
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    whole = np.quantile(channels, quantiles, axis=(1, 2)).transpose(1, 0, 2)
    quarter = images.shape[1] // 4
    center = np.quantile(channels[:, quarter:-quarter, quarter:-quarter], quantiles, axis=(1, 2)).transpose(1, 0, 2)
    return np.concatenate((whole.reshape(len(images), -1), center.reshape(len(images), -1)), axis=1)


def resize_position_grid(source, size):
    """Update the traced resize scale while retaining the export's interpolation rule."""
    graph = onnx.load(source)
    resize = next(node for node in graph.graph.node if node.name == '/embeddings/Resize')
    scale_node = next(node for node in graph.graph.node if resize.input[2] in node.output)
    scale_tensor = next(attribute.t for attribute in scale_node.attribute if attribute.name == 'value')
    scales = numpy_helper.to_array(scale_tensor)
    if not np.allclose(scales, (1, 1, 16.1 / 37, 16.1 / 37)):
        raise ValueError(f'Unexpected traced position interpolation scales: {scales}')
    side = size // 14
    scale = (side + 0.1) / 37
    scale_tensor.CopyFrom(numpy_helper.from_array(np.array([1, 1, scale, scale], dtype=np.float32)))
    graph.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 1 + side * side
    return graph.SerializeToString()


class DinoEncoder:
    def __init__(self, model, threads):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            resize_position_grid(model, ENCODER_SIZE), options, providers=['CPUExecutionProvider']
        )
        self.input = self.session.get_inputs()[0]
        self.size = ENCODER_SIZE
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def encode(self, images, batch_size):
        blocks = {view: [] for view in VIEWS}
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            resized = np.stack([
                np.asarray(Image.fromarray(image).resize((self.size, self.size), Image.Resampling.BICUBIC))
                for image in batch
            ]).astype(np.float32) / 255
            views = []
            for pixels in (resized, resized[:, ::-1, ::-1]):
                tensor = ((pixels - self.mean) / self.std).transpose(0, 3, 1, 2).copy()
                tokens = self.session.run(['last_hidden_state'], {self.input.name: tensor})[0]
                patches = tokens[:, 1:]
                views.append((tokens[:, 0], patches.mean(axis=1), patches.std(axis=1)))
            for index, view in enumerate(VIEWS):
                blocks[view].append((views[0][index] + views[1][index]) * 0.5)
            if start % (batch_size * 25) == 0:
                print(f'Encoded {start + len(batch)}/{len(images)} images at {self.size} px', file=sys.stderr, flush=True)
        features = {view: np.concatenate(parts) for view, parts in blocks.items()}
        features['stain'] = np.concatenate([
            color_features(images[start:start + 128]).astype(np.float32)
            for start in range(0, len(images), 128)
        ])
        return features


def read_selected_images(archive, indices, native_size):
    # Stream the compressed training member so the 64-pixel archive does not require a full RAM copy.
    with archive.zip.open('train_images.npy') as stream:
        version = np.lib.format.read_magic(stream)
        read_header = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        shape, fortran_order, dtype = read_header[version](stream)
        if fortran_order or shape[1:] != (native_size, native_size, 3) or dtype != np.uint8:
            raise ValueError(f'Unexpected MedMNIST array layout: {shape}, {dtype}, {fortran_order}')
        offset = stream.tell()
        image_bytes = native_size * native_size * 3
        images = np.empty((len(indices), *shape[1:]), dtype=dtype)
        for target, image_id in zip(images, indices, strict=True):
            stream.seek(offset + int(image_id) * image_bytes)
            target[:] = np.frombuffer(stream.read(image_bytes), dtype=dtype).reshape(shape[1:])
    return images


def dataset_stem(dataset, native_size):
    return dataset if native_size == 28 else f'{dataset}_{native_size}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--native-size', type=int, choices=(28, 64), default=28)
    args = parser.parse_args()
    cache = DATA / 'features'
    cache.mkdir(parents=True, exist_ok=True)
    model = DATA / 'dinov2-small.onnx'
    model_hash = sha(model, 'sha256')
    if model_hash != MODEL_SHA256:
        raise ValueError('Unexpected DINOv2 checkpoint SHA-256')
    encoder = DinoEncoder(model, args.threads)
    for dataset in args.datasets:
        stem = dataset_stem(dataset, args.native_size)
        target = cache / f'{stem}.npz'
        if target.exists():
            with np.load(target, allow_pickle=False) as existing:
                if str(existing['model_sha256']) != model_hash or int(existing['image_size']) != encoder.size:
                    raise ValueError(f'Cached features do not match encoder: {target}')
            print(f'Reusing {target}', flush=True)
            continue
        checksum, classes, n_train, n_test = DATASETS[dataset]
        if args.native_size == 64:
            checksum = MD5_64[dataset]
        source = DATA / f'{stem}.npz'
        if sha(source, 'md5') != checksum:
            raise ValueError(f'MedMNIST checksum mismatch: {source}')
        with np.load(source, allow_pickle=False) as archive:
            y_train = archive['train_labels'].reshape(-1)
            y_test = archive['test_labels'].reshape(-1)
            if (len(y_train), len(y_test)) != (n_train, n_test):
                raise ValueError(f'Unexpected split sizes for {dataset}')
            if args.native_size == 64:
                with np.load(DATA / f'{dataset}.npz', allow_pickle=False) as original:
                    if (not np.array_equal(y_train, original['train_labels'].reshape(-1))
                            or not np.array_equal(y_test, original['test_labels'].reshape(-1))):
                        raise ValueError(f'Label order differs between resolutions for {dataset}')
            episodes = make_episodes(y_train, classes)
            selected = np.unique(np.concatenate(list(episodes.values())))
            train_images = read_selected_images(archive, selected, args.native_size)
            images = np.concatenate((train_images, archive['test_images']))
        print(f'{dataset}: {len(selected)} unique training images, {n_test} test images', flush=True)
        start = time.perf_counter()
        vectors = encoder.encode(images, args.batch_size)
        seconds = time.perf_counter() - start
        temporary = target.with_suffix('.tmp.npz')
        np.savez_compressed(
            temporary, **vectors, train_ids=selected, y_train=y_train[selected], y_test=y_test,
            episode_ids=json.dumps({f'{seed}:{shots}': ids.tolist() for (seed, shots), ids in episodes.items()}),
            model_sha256=model_hash, data_md5=checksum, image_size=encoder.size,
            extraction_seconds=seconds, encoder_threads=args.threads, encoder_batch_size=args.batch_size,
            native_size=args.native_size,
        )
        temporary.replace(target)
        print(f'{dataset}: feature extraction completed in {seconds:.1f}s', flush=True)


if __name__ == '__main__':
    main()
