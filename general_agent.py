"""Learn when to supplement the frozen DINOv2-S final layer. No test labels."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from glimpse_agent import (ROOT, OUT as PRIOR, CL, splits, np, load_blocks,
                           kernels, classify, loss, softmax, threadpool_limits,
                           dump, load, sha)

OUT = ROOT/'results'/'general_agent'
TOOLS = ('mid', 'pixel')
BASE = {'general': 1.}
QUOTA = 4


def state(z):
    p = softmax(z, axis=1)
    s = np.sort(p, axis=1)
    return np.column_stack((s[:,-1], s[:,-1]-s[:,-2],
                            -(p*np.log(p+1.e-12)).sum(1), s[:,-2]-s[:,-3]))


def extra(mats, y, tool):
    return classify(mats, y, {'general': .60, tool: .40})


def fit(blocks, ix, y, folds):
    x = np.full((len(y),4), np.nan)
    gains = np.full((len(y),len(TOOLS)), np.nan)
    for k in range(5):
        t, v = folds!=k, folds==k
        assert not np.intersect1d(ix[t],ix[v]).size
        assert np.array_equal(np.unique(y[t]),np.unique(y[v]))
        mats = kernels(blocks,ix[t],ix[v])
        base = classify(mats,y[t],BASE)
        x[v] = state(base)
        for a,tool in enumerate(TOOLS):
            gains[v,a] = loss(base,y[v])-loss(extra(mats,y[t],tool),y[v])
    assert np.isfinite(x).all() and np.isfinite(gains).all()
    mu, sd = x.mean(0), x.std(0).clip(.08)
    x = (x-mu)/sd
    b = gains.mean(0)
    w = np.linalg.solve(x.T@x+len(y)*np.eye(x.shape[1]), x.T@(gains-b))
    return dict(mu=mu,sd=sd,b=b,w=w)


def route(x, model):
    gain = (x-model['mu'])/model['sd']@model['w']+model['b']
    best = gain.argmax(1)
    action = np.full(len(x),-1,dtype='i1')
    ids = np.argsort(-gain.max(1),kind='stable')[:len(x)//QUOTA]
    action[ids] = best[ids]
    return action, gain


def build(ds):
    ids, labels, blocks, n = load_blocks(ds)
    blocks = {k:blocks[k] for k in ('general',*TOOLS)}
    plans = []
    for d in splits(ds):
        ix = np.searchsorted(ids,d['ids'])
        assert np.array_equal(ids[ix],d['ids']) and len(np.unique(ix))==len(ix)
        y = labels[ix].astype(int)
        assert np.all(np.bincount(y,minlength=CL[ds])==d['shot'])
        model = fit(blocks,ix,y,np.asarray(d['folds']))
        # Query policy sees only the output of the final-layer classifier.
        m = kernels({'general':blocks['general']},ix,slice(len(ids),n))
        z = classify(m,y,BASE)
        x = state(z)
        action, gain = route(x,model)
        plans.append(dict(**model,action=action,base=z.argmax(1).astype('u1'),
                          margin=x[:,1],gain=gain))
    path = OUT/f'{ds}_plan.npz'
    np.savez_compressed(path, **{k:np.stack([r[k] for r in plans]) for k in plans[0]})
    print(ds,len(plans),'support-trained policies, actions sealed',flush=True)
    return path


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    for name,h in load(PRIOR/'sealed.json').items():
        assert sha(ROOT/name)==h,name
    design = OUT/'design.json'
    dump(design,dict(primary='5 shots, 15 repeat support draws: policy vs DINOv2-S final layer',
        status='Exploratory reuse of existing splits and previously evaluated official tests.',
        tools=TOOLS,weights=[.60,.40],quota='floor(N/4) highest predicted gain, one tool each',
        inputs=['confidence','margin','entropy','second_gap'],
        controls=['all stop','same counts randomized','same selected images, shuffled tools',
                  'same tool counts, smallest margins','fixed pixel or mid, smallest margins',
                  'always use pixel','always use mid','always use both'],
        training='5-fold support-only clipped loss reduction, ridge regression',
        source=sha(__file__)))
    with threadpool_limits(limits=4):
        files = [build(ds) for ds in CL]
    files.extend([design,ROOT/'general_agent.py',PRIOR/'sealed.json'])
    dump(OUT/'sealed.json',{f.relative_to(ROOT).as_posix():sha(f) for f in files})
