"""Cache generic-only DINOv2-S observations. No evaluation labels or medical weights."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import copy
import time
from sota_features import (np, onnx, ort, Image, MEAN, STD, VIEWS, compiled_graph,
                           read_selected_images)
from five_protocol import ROOT, CL, DATA, load, dump, sha, target
from pixel_tools import region, extract, TOOLS

CACHE = ROOT/'.runtime'/'glimpse'
OUT = ROOT/'results'/'glimpse'
SPLITS = ROOT/'results'/'pair_features'
LEVELS = (4, 8, 11)
EXTRA = ('zoom','small','tone','sharp')
BATCH = 48


def splits(ds):
    return load(SPLITS/(ds+'_support.json'))


def image_bank(ds):
    ids = np.unique(np.concatenate([r['ids'] for r in splits(ds)]))
    with np.load(target(ds)) as data:
        train = read_selected_images(data, ids, 128)
        test = data['test_images']
        labels = data['train_labels'].ravel()[ids]
    assert train.shape[1:] == test.shape[1:] == (128,128,3)
    return ids,labels,np.concatenate((train,test))


def view(pixels, name):
    if name == 'zoom':
        return np.rint(region(pixels,True)*255).astype('uint8')
    if name == 'tone':
        # Per-image channel adjustment, preserving part of the original colour.
        x = pixels.astype('f')
        low,high = np.percentile(x,[2,98],axis=(1,2),keepdims=True)
        adj = (x-low)*255/np.maximum(high-low,35.)
        return np.rint(.35*x+.65*adj.clip(0,255)).astype('uint8')
    if name == 'sharp':
        from scipy.ndimage import gaussian_filter
        x = pixels.astype('f')
        smooth = gaussian_filter(x,(0,1.5,1.5,0))
        return np.rint((2*x-smooth).clip(0,255)).astype('uint8')
    assert name in ('full','small')
    return pixels


def tapped_model(path):
    model = onnx.load(path)
    graph = model.graph
    pool = list(graph.node)[-8:]
    assert pool[0].output[0]=='cls' and pool[-1].output[0]=='texture'
    existing = {v for n in graph.node for v in n.output}
    for level in LEVELS:
        # Normalized residual stream after block level, before attention in level+1.
        source = f'/encoder/layer.{level}/norm1/Add_1_output_0'
        assert source in existing
        prefix = f'b{level}_'
        mapping = {'last_hidden_state':source}
        for old in pool:
            new = copy.deepcopy(old)
            new.name = prefix + old.name
            for j,s in enumerate(old.input):
                new.input[j] = mapping.get(s,s)
            for j,s in enumerate(old.output):
                new.output[j] = mapping[s] = prefix+s
            graph.node.append(new)
        for k in VIEWS:
            graph.output.append(onnx.helper.make_tensor_value_info(
                prefix+k,onnx.TensorProto.FLOAT,['batch',384]))
    onnx.checker.check_model(model)
    return model.SerializeToString()


class Generic:
    def __init__(self, size=224, taps=False):
        self.size = size
        path, self.model_hash = compiled_graph('dinov2',size,False)
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = 5
        cfg.log_severity_level = 3
        providers = ['CPUExecutionProvider']
        if 'DmlExecutionProvider' in ort.get_available_providers():
            cfg.enable_mem_pattern = False
            cfg.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            cfg.add_free_dimension_override_by_name('batch_size', BATCH)
            providers.insert(0,'DmlExecutionProvider')
        self.session = ort.InferenceSession(tapped_model(path) if taps else str(path),
                                             cfg,providers=providers)
        self.provider = self.session.get_providers()[0]
        self.input = self.session.get_inputs()[0].name

    def run(self, imgs, action):
        assert len(imgs) <= BATCH and (action=='small') == (self.size==140)
        x = view(imgs,action)
        x = np.stack([np.asarray(Image.fromarray(im).resize(
            (self.size,self.size),Image.Resampling.BICUBIC)) for im in x]).astype('f') / 255
        if len(x) < BATCH:
            x = np.concatenate((x,np.repeat(x[-1:],BATCH-len(x),axis=0)))
        z = np.ascontiguousarray(((x-MEAN)/STD).transpose(0,3,1,2))
        names = None if action=='full' else list(VIEWS)
        values = self.session.run(names,{self.input:z})
        ans = np.stack(values,axis=1)[:len(imgs)]
        assert ans.shape == (len(imgs),12 if action=='full' else 3,384)
        assert np.isfinite(ans).all()
        return ans


def save_view(ds, rgb, ids, model, action):
    dest = CACHE/f'{ds}_{action}.npy'
    stamp = CACHE/f'{ds}_{action}.json'
    if dest.exists() and stamp.exists():
        rec = load(stamp)
        if (rec['script']==sha(__file__) and rec['sha']==sha(dest) and
            rec['ids']==ids.tolist() and rec['count']==len(rgb)):
            print(ds,action,'reusing completed cache',flush=True)
            return rec
    t = time.monotonic()
    if action=='pixel':
        pieces = extract(rgb,TOOLS)
        arr = np.hstack([pieces[k] for k in TOOLS])
    else:
        ans = []
        for i in range(0,len(rgb),BATCH):
            ans.append(model.run(rgb[i:i+BATCH],action))
            if i and i%(BATCH*100)==0:
                print(ds,action,i,len(rgb),round(time.monotonic()-t,1),flush=True)
        arr = np.concatenate(ans)
    elapsed = time.monotonic()-t
    assert len(rgb)==len(arr) and np.isfinite(arr).all()
    np.save(dest,arr)
    rec = dict(ids=ids.tolist(),count=len(rgb),shape=list(arr.shape),
               script=sha(__file__),sha=sha(dest),seconds=elapsed,
               provider=model.provider if model else 'CPU',
               checkpoint=model.model_hash if model else 'none')
    dump(stamp,rec)
    print(ds,action,arr.shape,round(elapsed,1),flush=True)
    return rec


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    log={}
    for ds in CL:
        ids, y, rgb = image_bank(ds)
        np.savez(CACHE/f'{ds}_index.npz',ids=ids,y=y)
        print(ds,len(ids),len(rgb),'RGB ready',flush=True)
        model = Generic(224,True)
        for act in ('full','zoom','tone','sharp','small','pixel'):
            if act=='small':
                del model
                model=Generic(140)
            rec = save_view(ds,rgb,ids,model if act!='pixel' else None,act)
            log[ds+'_'+act]={k:v for k,v in rec.items() if k!='ids'}
            dump(OUT/'observations.json',log)
        del model,rgb


if __name__=='__main__':
    main()
