"""Train an image-conditioned active observer on support-only five-fold feedback.

No evaluation labels or specialist embeddings enter this file. Replay uses
precomputed counterfactual views. live_observer.py executes the chosen branches.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import time
from itertools import combinations
from glimpse_views import (CACHE, OUT, SPLITS, LEVELS, EXTRA, ROOT, CL, DATA,
                           np, VIEWS, dump, load, sha, splits)
from five_protocol import episodes, save
from scipy.special import softmax, logsumexp
from threadpoolctl import threadpool_limits

RAW = ('general','pixel','mid','zoom','small','tone','sharp')
BASE = {'general':.40, 'mid':.30, 'pixel':.30}
PENALTY = .015
PRICE = np.array([1.,(140/224)**2,1.,1.])
DEPTH = 2
HIST = [h for k in range(DEPTH+1) for h in combinations(range(len(EXTRA)), k)]
PREFIX = HIST[:1+len(EXTRA)]
FEATURES = ('confidence','margin','entropy','second_gap','source_disagreement',
            'source_spread','general_margin','mid_margin','pixel_margin',
            'posterior_shift','added_agrees','added_margin')
WIDTHS = (528,480,768)*2


def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-9)


def encode_blocks(data):
    # Each view is a weighted sum of centered feature kernels, not of predictions.
    w = (.45,.35,.20)
    mid = np.array([.25,.45,.30])[:,None]*np.array([.15,.45,.40])[None,:]
    weights = dict(general=w, mid=mid.ravel(),pixel=[1/6]*6)
    weights.update({a:w for a in EXTRA})
    blocks={}
    for key,items in data.items():
        pieces = np.split(items,np.cumsum(WIDTHS)[:-1],axis=1) if key=='pixel' else items.transpose(1,0,2)
        blocks[key]=[(float(q),unit(x.astype('f',copy=False)))
                     for q,x in zip(weights[key],pieces,strict=True)]
    return blocks


def load_blocks(ds):
    with np.load(CACHE/f'{ds}_index.npz') as z:
        ids,y=z['ids'],z['y']
    views={}
    for key in ('full',*EXTRA,'pixel'):
        f=CACHE/f'{ds}_{key}.npy'
        rec=load(f.with_suffix('.json'))
        assert rec['ids']==ids.tolist() and rec['sha']==sha(f)
        assert rec['script']==sha(ROOT/'glimpse_views.py')
        views[key]=np.load(f,mmap_mode='r')
    full=views.pop('full')
    views['mid']=full[:,3:]
    # Keep the original two-orientation generic representation for comparability.
    path,=(DATA/'sota_features').glob(f'{ds}_128_dinov2_224_*.npz')
    general=[]
    with np.load(path) as z:
        ix=np.searchsorted(z['train_ids'],ids)
        assert np.array_equal(z['train_ids'][ix],ids)
        assert np.array_equal(z['train_labels'].ravel()[ix],y)
        for j,k in enumerate(VIEWS):
            v=np.concatenate([z['train_'+k][ix],z['test_'+k]])
            cos=(unit(v[:,0])*unit(full[:,j])).sum(1)
            assert cos.min()>.999, (ds,k,cos.min())
            general.append(v.mean(1))
    views['general']=np.stack(general,axis=1)
    assert all(len(x)==len(full) for x in views.values())
    return ids,y,encode_blocks(views),len(full)


def kernels(blocks,tr,va,query=None):
    mats={}
    for key,items in blocks.items():
        for j,(q,x) in enumerate(items):
            xt=x[tr]
            center=xt.mean(0)
            u=unit(xt-center)
            v=unit((x[va] if query is None else query[key][j][1])-center)
            kt,kv=q*(u@u.T),q*(v@u.T)
            if j==0:
                mats[key]=(kt,kv)
            else:
                mats[key][0][:]+=kt
                mats[key][1][:]+=kv
    return mats


def recipe(h):
    return {**BASE,**{EXTRA[a]:.60 for a in h}}


def classify(mats,y,weights):
    K,T=(sum(w*mats[k][j] for k,w in weights.items()) / sum(weights.values())
         for j in (0,1))
    Y=np.eye(int(y.max())+1)[y]
    return 8.*(T@np.linalg.solve(K+.3*np.eye(len(y)),Y))


def all_scores(mats,y):
    out={k:classify(mats,y,{k:1.}) for k in RAW}
    out['previous']=classify(mats,y,{'general':.60,'pixel':.40})
    out['mid_only_add']=classify(mats,y,{'general':.60,'mid':.40})
    for h in HIST:
        out[h]=classify(mats,y,recipe(h))
    out['all']=classify(mats,y,recipe(range(len(EXTRA))))
    return out


def observed(z,h):
    # NEVER access an unchosen view. All 12 state components use the current
    # posterior, the initial sources, and (after one action) the acquired view.
    p=softmax(z[h],axis=1)
    s=np.sort(p,axis=1)
    top=p.argmax(1)
    def margin(prob):
        t=np.sort(prob,axis=1)
        return t[:,-1]-t[:,-2]
    sources=[softmax(z[k],axis=1) for k in ('general','mid','pixel')]
    disagree=np.mean([v.argmax(1)!=top for v in sources],axis=0)
    spread=np.stack(sources).std(0).sum(1)
    shift=np.abs(p-softmax(z[()],axis=1)).sum(1)
    last=softmax(z[EXTRA[h[0]]],axis=1) if h else p
    return np.column_stack([s[:,-1],margin(p),-(p*np.log(p+1.e-12)).sum(1),
        s[:,-2]-s[:,-3],disagree,spread,*[margin(v) for v in sources],
        shift,last.argmax(1)==top,margin(last)])


def loss(z,y):
    return (logsumexp(z,axis=1)-z[np.arange(len(y)),y]).clip(max=4.)


def learn(z,y):
    # Greedy contextual decisions, not an RL claim. Each prefix gets its own
    # action-gain regressor, including the option to stop with value zero.
    policy={}
    for h in PREFIX:
        x=observed(z,h)
        mu=x.mean(0)
        sd=x.std(0).clip(.08)
        x=(x-mu)/sd
        base=loss(z[h],y)
        r=np.stack([base-loss(z[tuple(sorted(h+(a,)))],y) if a not in h
                    else -np.ones(len(y)) for a in range(len(EXTRA))],axis=1)
        b=r.mean(0)
        w=np.linalg.solve(x.T@x+len(x)*np.eye(x.shape[1]),x.T@(r-b))
        policy[h]=(mu,sd,w,b)
    return policy


def choose(policy,z,h,price=PENALTY):
    mu,sd,w,b=policy[h]
    gain=(observed(z,h)-mu)/sd@w+b-price*PRICE
    if h:
        gain[:,h[0]]=-1.
    return np.where(gain.max(1)>0,gain.argmax(1),-1).astype('i1'),gain


def route(policy,z):
    # Evaluation replay: explicit masks deny access to unobserved features.
    init={k:z[k] for k in [(),'general','mid','pixel']}
    first,_=choose(policy,init,())
    second=np.full_like(first,-1)
    for a,k in enumerate(EXTRA):
        idx=first==a
        if idx.any():
            sub={name:z[name][idx] for name in [*init,k,(a,)]}
            second[idx]=choose(policy,sub,(a,))[0]
    return np.stack([first,second],axis=1)


def fit(blocks,idx,y,folds):
    oof={}
    for k in range(5):
        tr=folds!=k
        assert np.all(np.bincount(y[~tr],minlength=int(y.max())+1)>0)
        assert not np.intersect1d(idx[tr],idx[~tr]).size
        z=all_scores(kernels(blocks,idx[tr],idx[~tr]),y[tr])
        for name,v in z.items():
            if name not in oof:
                oof[name]=np.full((len(y),v.shape[1]),np.nan)
            oof[name][~tr]=v
    assert all(np.isfinite(x).all() for x in oof.values())
    fixed=min(range(4),key=lambda a:loss(oof[(a,)],y).mean())
    return learn(oof,y),fixed


def run(ds):
    ids,labels,blocks,n=load_blocks(ds)
    draws=splits(ds)
    fitted=[]
    for d in draws:
        ix=np.searchsorted(ids,d['ids'])
        assert np.array_equal(ids[ix],d['ids']) and len(np.unique(ix))==len(ix)
        y=labels[ix].astype(int)
        assert np.all(np.bincount(y,minlength=CL[ds])==d['shot'])
        fitted.append((*fit(blocks,ix,y,np.array(d['folds'])),ix,y))
    np.savez_compressed(OUT/f'{ds}_policy.npz',
        **{key:np.stack([[p[h][j] for h in PREFIX] for p,_,_,_ in fitted])
           for j,key in enumerate(('mu','sd','w','b'))},
        fixed=np.array([f[1] for f in fitted]))
    print(ds,'policy fit complete',len(fitted),flush=True)
    pred=[];paths=[];margin=[]
    for j,(policy,best,ix,y) in enumerate(fitted):
        mats=kernels(blocks,ix,slice(len(ids),n))
        z=all_scores(mats,y)
        actions=route(policy,z)
        paths.append(actions)
        margin.append(observed(z,())[:,1])
        scores={'general':z['general'],'previous':z['previous'],
                'mid':z['mid'],'mid_added':z['mid_only_add'],'core':z[()],
                'support_best':z[(best,)],'all':z['all']}
        scores.update({'+'.join(EXTRA[a] for a in h):z[h] for h in HIST[1:]})
        first=z[()].copy()
        final=z[()].copy()
        for h in HIST[1:]:
            if len(h)==1:
                m=actions[:,0]==h[0]
                first[m]=z[h][m]
                m=m & (actions[:,1]<0)
            else:
                m=(np.sort(actions,axis=1)==h).all(1)
            final[m]=z[h][m]
        scores.update(one_step=first,agent=final)
        if j==0:
            names=list(scores)
        assert list(scores)==names
        pred.append(np.stack([v.argmax(1) for v in scores.values()]).astype('u1'))
        if j%15==14:
            print(ds,'predicted',j+1,flush=True)
    np.savez_compressed(OUT/f'{ds}_pred.npz',names=names,pred=np.stack(pred),
                        actions=np.stack(paths),margin=np.stack(margin))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/'design.json',dict(
        status='Exploratory on previously seen test sets. No medical encoders in agent.',
        selection='Same support folds and ids. No scores or losses from previous study used.',
        reference='Original 10 draws; replication uses 15 disjoint supports per shot on same tests.',
        primary='5-shot BA vs core, matched random, matched uncertainty and medical reference',
        state=FEATURES, choices=EXTRA, cost=PRICE.tolist(),penalty=PENALTY,
        base=BASE, depth=DEPTH, additions=.60, levels=LEVELS,
        control='Repeated stratified cross-fitting on support, 2 orientation base, one per extra view.',
        diagnostic='Pixel descriptors plus the generic base and pooled layer taps incur no new encoder call.'))
    with threadpool_limits(limits=4):
        for ds in CL:
            run(ds)
    files=[Path(__file__).resolve(),ROOT/'glimpse_views.py',ROOT/'pixel_tools.py',
           OUT/'design.json',OUT/'observations.json']
    for ds in CL:
        files += [SPLITS/f'{ds}_support.json',OUT/f'{ds}_policy.npz',OUT/f'{ds}_pred.npz']
    dump(OUT/'sealed.json',{p.relative_to(ROOT).as_posix():sha(p) for p in files})


if __name__=='__main__':
    main()
