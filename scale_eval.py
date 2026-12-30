"""A fully paired comparison with no DINO dependency in the direct route."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
from itertools import combinations
import numpy as np
from scale_plan import OUT,ROOT,P,B,TOOLS,read,write,digest,prompt
from five_protocol import CL,target,save,rows,DATA
from five_score import paired
from threadpoolctl import threadpool_limits

TRIPLETS=list(combinations(range(6),3))
MODES=('direct','hybrid')
CACHE=ROOT/'.runtime'/'glimpse'
SUPPORT=ROOT/'results'/'pair_features'
WIDTHS=(528,480,768)*2

def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-9)

def similarity(values,support,test):
    train=values[support]
    mu=train.mean(0)
    train=unit(train-mu)
    return train@train.T,unit(values[test]-mu)@train.T

def combine(blocks,weights):
    return tuple(sum(v[j]*w for v,w in zip(blocks,weights,strict=True)) for j in (0,1))

def classify(mats,y):
    K,Q=mats
    weights=np.linalg.solve(K+.30*np.eye(len(y)),np.eye(y.max()+1)[y])
    return (Q@weights).argmax(1)

def raw_bank(ds):
    with np.load(CACHE/f'{ds}_index.npz') as z:
        ids,y=z['ids'],z['y'].astype(int)
    path=CACHE/f'{ds}_pixel.npy'
    meta=read(path.with_suffix('.json'))
    assert digest(path)==meta['sha'] and ids.tolist()==meta['ids']
    x=np.load(path,mmap_mode='r')
    assert x.shape[1]==sum(WIDTHS)
    return ids,y,[unit(t) for t in np.split(x,np.cumsum(WIDTHS)[:-1],axis=1)]

def encoder_bank(ds,ids,y):
    from glimpse_agent import VIEWS
    path,=(DATA/'sota_features').glob(f'{ds}_128_dinov2_224_*.npz')
    with np.load(path) as z:
        ix=np.searchsorted(z['train_ids'],ids)
        assert np.array_equal(ids,z['train_ids'][ix])
        assert np.array_equal(y,z['train_labels'].ravel()[ix])
        return [unit(np.concatenate([z['train_'+k][ix],z['test_'+k]]).mean(1)) for k in VIEWS]

def build(ds):
    # Generate counterfactual predictions for all masks, *before* applying any LLM plans.
    tasks=[r for r in read(OUT/'design.json')['tasks'] if r['dataset']==ds]
    records=read(SUPPORT/f'{ds}_support.json')
    ids,y,groups=raw_bank(ds)
    test=slice(len(ids),None)
    data=[]
    for t in tasks:
        d=records[t['draw']]
        ix=np.searchsorted(ids,d['ids'])
        assert d['group']=='fresh' and d['seed']==t['seed'] and d['shot']==5
        assert np.array_equal(ids[ix],d['ids']) and np.all(np.bincount(y[ix])==5)
        raw=[similarity(g,ix,test) for g in groups]
        data.append((ix,raw))
    allsets=TRIPLETS+[tuple(range(6))]
    # No tentative predictions, test confidences or encoder features enter this calculation.
    direct=np.stack([[classify(combine([parts[a] for a in picks],[1/len(picks)]*len(picks)),y[ix])
                     for picks in allsets] for ix,parts in data]).astype('u1')
    del groups
    enc=encoder_bank(ds,ids,y)
    base=[];hybrid=[]
    for ix,parts in data:
        general=combine([similarity(e,ix,test) for e in enc],[.45,.35,.20])
        base.append(classify(general,y[ix]))
        arms=[]
        for picks in allsets:
            hand=combine([parts[a] for a in picks],[1/len(picks)]*len(picks))
            arms.append(classify(combine([general,hand],[.6,.4]),y[ix]))
        hybrid.append(np.stack(arms))
    base=np.stack(base).astype('u1')
    hybrid=np.stack(hybrid).astype('u1')
    with np.load(ROOT/'results'/'glimpse'/f'{ds}_pred.npz') as z:
        names=list(z['names'])
        draws=[t['draw'] for t in tasks]
        assert np.array_equal(base,z['pred'][draws,names.index('general')])
        assert np.array_equal(hybrid[:,-1],z['pred'][draws,names.index('previous')])
    np.savez_compressed(OUT/f'{ds}_bank.npz',draws=draws,base=base,direct=direct,hybrid=hybrid)
    print(ds,direct.shape,'direct and hybrid controls saved',flush=True)

def verify(size,n):
    folder=OUT/size
    records=read(OUT/'design.json')['tasks'][:n]
    seal=read(folder/f'sealed_{n}.json')
    assert seal['design']==digest(OUT/'design.json')
    assert len(seal['files'])==n
    for task in records:
        key=task['name']
        f=folder/(key+'.json')
        assert seal['files'][key]==digest(f)
        rec=read(f)
        assert all(task[k]==rec[k] for k in task)
        assert rec['prompt']==prompt(task['dataset'])
        assert sorted(x.strip() for x in rec['answer'].split(','))==sorted(rec['tools'])
        assert len(set(rec['tools']))==3

def score(sizes,n=30):
    if n<4 or n>30 or n%2:raise ValueError('Use 2 to 15 paired draws per dataset.')
    if len(set(sizes))!=len(sizes):raise ValueError('Duplicate planner')
    for size in sizes:verify(size,n)
    tasks=read(OUT/'design.json')['tasks'][:n]
    trials=[];summary=[];compare=[];frequencies=[]
    for ds,c in CL.items():
        subset=[t for t in tasks if t['dataset']==ds]
        with np.load(target(ds)) as z:
            truth=z['test_labels'].ravel().astype(int)
        w=100./(c*np.bincount(truth)[truth])
        with np.load(OUT/f'{ds}_bank.npz') as z:
            methods={m:z[m] for m in MODES}
            base=z['base']
            draws=list(z['draws'])
        used={s:[] for s in sizes}
        for t in subset:
            for size in sizes:
                rec=read(OUT/size/(t['name']+'.json'))
                used[size].append(TRIPLETS.index(tuple(TOOLS.index(z) for z in rec['tools'])))
        for j,t in enumerate(subset):
            ix=draws.index(t['draw'])
            r=dict(dataset=ds,draw=t['draw'],seed=t['seed'],base=w@(base[ix]==truth))
            for size in sizes:
                chosen=read(OUT/size/(t['name']+'.json'))['tools']
                r[size+'_tools']='+'.join(chosen)
            for mode in MODES:
                scores=(methods[mode][ix]==truth)@w
                r[mode+'_random']=scores[:-1].mean()
                r[mode+'_all']=scores[-1]
                r[mode+'_field']=scores[TRIPLETS.index((0,1,2))]
                for size in sizes:
                    r[mode+'_'+size]=scores[used[size][j]]
                    other=used[size][:j]+used[size][j+1:]
                    r[mode+'_'+size+'_other']=scores[other].mean()
            trials.append(r)
        sub=[r for r in trials if r['dataset']==ds]
        v={k:np.array([r[k] for r in sub]) for k in sub[0] if k=='base' or k.startswith(('direct_','hybrid_'))}
        summary.append(dict(dataset=ds,draws=len(sub),**{k:a.mean() for k,a in v.items()}))
        print(ds,' '.join(f'{k}={a.mean():.3f}' for k,a in v.items()))
        for s in sizes:
            for i,tool in enumerate(TOOLS):
                frequencies.append(dict(dataset=ds,size=s,tool=tool,
                        times=sum(i in TRIPLETS[k] for k in used[s])))
        contrasts=[]
        for mode in MODES:
            contrasts.extend((mode+'_'+s,mode+'_'+a) for s in sizes for a in ('random','all','field'))
            contrasts.extend((mode+'_'+s,mode+'_'+s+'_other') for s in sizes)
            contrasts.extend((mode+'_'+b,mode+'_'+a) for a,b in combinations(sizes,2))
        for s in sizes:
            contrasts.extend([('hybrid_'+s,'base'),('hybrid_'+s,'direct_'+s),('direct_'+s,'base')])
        for a,b in contrasts:
            x=v[a]-v[b]
            x[np.abs(x)<1.e-10]=0.
            if len(x)>1:
                stats=paired(x)
                # Borrowed plans couple the draws. Keep this check descriptive.
                if b.endswith('_other'):stats.update(lo='',hi='')
                compare.append(dict(dataset=ds,model=a,control=b,**stats))
    dest=OUT/('_'.join(sizes)+f'_{n}')
    dest.mkdir(exist_ok=True)
    for name,table in [('trials',trials),('summary',summary),('paired',compare),('usage',frequencies)]:
        if table:save(dest/f'{name}.csv',table)
    write(dest/'checks.json',dict(plans_verified=True,script=digest(__file__),trials=len(trials),
                inputs={ds:digest(OUT/f'{ds}_bank.npz') for ds in CL}))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',action='store_true')
    p.add_argument('--sizes',nargs='+')
    p.add_argument('--limit',type=int,default=30)
    args=p.parse_args()
    with threadpool_limits(limits=4):
        if args.build:
            for ds in CL:build(ds)
        if args.sizes:score(args.sizes,args.limit)
