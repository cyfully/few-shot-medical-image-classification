"""Export frozen ViT embeddings from the pinned DinoBloom and Phikon weights to ONNX."""

import math

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


class Graph:
    def __init__(self, float_dtype=np.float32):
        self.nodes = []
        self.tensors = {}
        self.float_dtype = float_dtype

    def tensor(self, name, value):
        if name not in self.tensors:
            array = np.asarray(value)
            if np.issubdtype(array.dtype, np.floating):
                array = array.astype(self.float_dtype, copy=False)
            self.tensors[name] = numpy_helper.from_array(array, name)
        return name

    def op(self, kind, name, *inputs, **attrs):
        self.nodes.append(helper.make_node(kind, list(inputs), [name], name=name, **attrs))
        return name

    def affine(self, name, x, weight, bias):
        return self.op('Add', name,
                       self.op('MatMul', f'{name}.mm', x, self.tensor(f'{name}.weight', weight.T)),
                       self.tensor(f'{name}.bias', bias))

    def norm(self, name, x, weight, bias, epsilon):
        return self.op('LayerNormalization', name, x, self.tensor(f'{name}.weight', weight),
                       self.tensor(f'{name}.bias', bias), axis=-1, epsilon=epsilon)


def cubic_weights(source, target):
    """Bicubic sampling coefficients with aligned pixel centers and border clamping."""
    position = (np.arange(target) + .5) * source / target - .5
    indices = np.floor(position).astype(int)[:, None] + np.arange(-1, 3)
    distance = np.abs(position[:, None] - indices)
    a = -.75
    weights = np.where(distance <= 1, (a + 2) * distance ** 3 - (a + 3) * distance ** 2 + 1,
                       a * distance ** 3 - 5 * a * distance ** 2 + 8 * a * distance - 4 * a)
    result = np.zeros((target, source), dtype=np.float32)
    np.add.at(result, (np.arange(target)[:, None], np.clip(indices, 0, source - 1)), weights)
    return result


def resize_position(position, side):
    original = math.isqrt(position.shape[1] - 1)
    if original ** 2 != position.shape[1] - 1:
        raise ValueError(f'Expected a square position grid: {position.shape}')
    if original == side:
        return position
    patch = position[0, 1:].reshape(original, original, -1)
    weights = cubic_weights(original, side)
    resized = np.einsum('ih,jw,hwd->ijd', weights, weights, patch, optimize=True)
    return np.concatenate((position[:, :1], resized.reshape(1, side ** 2, -1)), axis=1)


def summarize_tokens(g, sequence, opset=17):
    g.op('Gather', 'cls', sequence, g.tensor('cls.index', np.int64(0)), axis=1)
    patches = g.op('Slice', 'summary.patches', sequence, g.tensor('patch.start', [1]),
                   g.tensor('patch.end', [np.iinfo(np.int64).max]), g.tensor('token.axis', [1]))
    g.op('ReduceMean', 'patch', patches, axes=[1], keepdims=0)
    if opset < 13:
        mean = g.op('Unsqueeze', 'patch.mean', 'patch', axes=[1])
    else:
        mean = g.op('Unsqueeze', 'patch.mean', 'patch', g.tensor('token.axis', [1]))
    centered = g.op('Sub', 'patch.centered', patches, mean)
    square = g.op('Mul', 'patch.square', centered, centered)
    variance = g.op('ReduceMean', 'patch.variance', square, axes=[1], keepdims=0)
    g.op('Sqrt', 'texture', variance)


def summaries(graph, dimension, sequence, opset):
    g = Graph()
    summarize_tokens(g, sequence, opset)
    graph.node.extend(g.nodes)
    graph.initializer.extend(g.tensors.values())
    del graph.output[:]
    graph.output.extend([helper.make_tensor_value_info(name, TensorProto.FLOAT, ['batch', dimension])
                         for name in ('cls', 'patch', 'texture')])


def export_vit(path, kind, size, half=False):
    from safetensors import safe_open

    g = Graph(np.float16 if half else np.float32)
    if kind == 'dinobloom':
        dimension, patch, heads, depth, eps = 384, 14, 6, 12, 1e-6
    elif kind == 'phikon':
        dimension, patch, heads, depth, eps = 1024, 16, 16, 24, 1e-6
    else:
        raise ValueError(f'Unknown ViT checkpoint layout: {kind}')
    if size % patch:
        raise ValueError(f'Input side {size} must be divisible by patch size {patch}')
    side = size // patch
    tokens = side ** 2 + 1
    width = dimension // heads

    with safe_open(path, framework='np') as weights:
        def tensor(key):
            return weights.get_tensor(key).astype(np.float32, copy=False)

        def pair(key):
            return tensor(key + '.weight'), tensor(key + '.bias')

        if kind == 'dinobloom':
            projection = 'patch_embed.proj'
            position_key, cls_key, output_norm = 'pos_embed', 'cls_token', 'norm'
        else:
            prefix = 'dinov2.' if 'dinov2.embeddings.cls_token' in weights.keys() else ''
            projection = prefix + 'embeddings.patch_embeddings.projection'
            position_key = prefix + 'embeddings.position_embeddings'
            cls_key, output_norm = prefix + 'embeddings.cls_token', prefix + 'layernorm'
        kernels, bias = pair(projection)
        patch_grid = g.op('Conv', 'stem.grid', 'pixel_values', g.tensor('stem.kernels', kernels),
                          g.tensor('stem.bias', bias), strides=[patch, patch], kernel_shape=[patch, patch])
        folded = g.op('Reshape', 'stem.folded', patch_grid, g.tensor('stem.shape', [0, dimension, side ** 2]))
        patches = g.op('Transpose', 'stem.tokens', folded, perm=[0, 2, 1])
        first = g.op('Slice', 'stem.first', patches, g.tensor('cls.start', [0]), g.tensor('cls.end', [1]),
                     g.tensor('token.axis', [1]))
        zero = g.op('Mul', 'stem.zero', first, g.tensor('scalar.zero', np.float32(0)))
        cls = g.op('Add', 'stem.cls', zero, g.tensor('stem.cls.value', tensor(cls_key)))
        sequence = g.op('Concat', 'stem.sequence', cls, patches, axis=1)
        x = g.op('Add', 'stem.positioned', sequence, g.tensor('stem.pos', resize_position(tensor(position_key), side)))
        for layer in range(depth):
            stem = f'blocks.{layer}' if kind == 'dinobloom' else f'{prefix}encoder.layer.{layer}'
            layer_name = f'layer.{layer}'
            if kind == 'dinobloom':
                qkv = pair(f'{stem}.attn.qkv')
                attn_name = f'{stem}.attn.proj'
                norm1, norm2 = f'{stem}.norm1', f'{stem}.norm2'
                scale1, scale2 = f'{stem}.ls1.gamma', f'{stem}.ls2.gamma'
            else:
                projections = [pair(f'{stem}.attention.attention.{key}') for key in ('query', 'key', 'value')]
                qkv = tuple(np.concatenate(items) for items in zip(*projections, strict=True))
                attn_name = f'{stem}.attention.output.dense'
                norm1, norm2 = f'{stem}.norm1', f'{stem}.norm2'
                scale1, scale2 = f'{stem}.layer_scale1.lambda1', f'{stem}.layer_scale2.lambda1'
            normed = g.norm(f'{layer_name}.norm1', x, *pair(norm1), eps)
            fused = g.affine(f'{layer_name}.qkv', normed, *qkv)
            heads_tensor = g.op('Reshape', f'{layer_name}.heads', fused,
                                g.tensor('attention.heads', [0, tokens, 3, heads, width]))

            projections = []
            for number, key in enumerate(('q', 'k', 'v')):
                part = g.op('Gather', f'{layer_name}.{key}.raw', heads_tensor,
                            g.tensor(f'attention.{key}.index', np.int64(number)), axis=2)
                perm = [0, 2, 3, 1] if key == 'k' else [0, 2, 1, 3]
                projections.append(g.op('Transpose', f'{layer_name}.{key}', part, perm=perm))
            q, k, v = projections
            attn = g.op('MatMul', f'{layer_name}.attention', q, k)
            scaled = g.op('Mul', f'{layer_name}.scaled', attn,
                          g.tensor('attention.scale', np.float32(width ** -.5)))
            probabilities = g.op('Softmax', f'{layer_name}.softmax', scaled, axis=-1)
            context = g.op('MatMul', f'{layer_name}.context', probabilities, v)
            context = g.op('Transpose', f'{layer_name}.permuted', context, perm=[0, 2, 1, 3])
            context = g.op('Reshape', f'{layer_name}.joined', context,
                           g.tensor('attention.joined', [0, tokens, dimension]))
            out = g.affine(f'{layer_name}.attention.out', context, *pair(attn_name))
            out = g.op('Mul', f'{layer_name}.attention.gamma', out, g.tensor(f'{layer_name}.scale1', tensor(scale1)))
            residual = g.op('Add', f'{layer_name}.residual1', x, out)
            normed = g.norm(f'{layer_name}.norm2', residual, *pair(norm2), eps)
            hidden = g.affine(f'{layer_name}.mlp1', normed, *pair(f'{stem}.mlp.fc1'))
            divided = g.op('Mul', f'{layer_name}.gelu.div', hidden, g.tensor('gelu.invSqrt2', np.float32(2 ** -.5)))
            erf = g.op('Erf', f'{layer_name}.gelu.erf', divided)
            cdf = g.op('Add', f'{layer_name}.gelu.plus', erf, g.tensor('gelu.one', np.float32(1)))
            cdf = g.op('Mul', f'{layer_name}.gelu.half', cdf, g.tensor('gelu.half', np.float32(.5)))
            hidden = g.op('Mul', f'{layer_name}.gelu', hidden, cdf)
            out = g.affine(f'{layer_name}.mlp2', hidden, *pair(f'{stem}.mlp.fc2'))
            out = g.op('Mul', f'{layer_name}.mlp.gamma', out, g.tensor(f'{layer_name}.scale2', tensor(scale2)))
            x = g.op('Add', f'{layer_name}.residual2', residual, out)
        sequence = g.norm('normalized', x, *pair(output_norm), eps)
        if half:
            sequence = g.op('Cast', 'normalized.fp32', sequence, to=TensorProto.FLOAT)
        summarize_tokens(g, sequence)
    graph = helper.make_graph(
        g.nodes, 'FrozenViT', [helper.make_tensor_value_info(
            'pixel_values', TensorProto.FLOAT16 if half else TensorProto.FLOAT, ['batch', 3, size, size]
        )],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, ['batch', dimension])
         for name in ('cls', 'patch', 'texture')], list(g.tensors.values()),
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9)
