"""Separate encoder, acquisition and class-balanced comparisons. Uses frozen caches only."""
import csv,json,gc
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import active_pool as ap
from active_evaluate import g,base,episodes,batch_predict,paired
F=Path('results/feature_study')
BALANCED=tuple(range(73001,73021))
FEATS=('DINOv2-S','Specialist','Fusion')
MODES=('Random','Balanced',ap.AGENT)
def write(name,rows):
    with (F/name).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def dump(name,obj):
    (F/name).write_text(json.dumps(obj,ensure_ascii=False),encoding='utf8')
def read(name):return json.loads((F/name).read_text(encoding='utf8'))
def cases(ds,ids):
    c=ap.CLASSES[ds]
    eps=[(r,s,y) for r,s,y in episodes(ds) if r['policy'] in ('Random',ap.AGENT)]
    with np.load('data/'+ds+'_128.npz') as f:lab=f['train_labels'].ravel()[ids]
    # Separate oracle-balanced benchmark; the acquisition algorithm never sees these class-indexed lists.
    for seed in BALANCED:
        rng=np.random.default_rng(seed)
        groups=np.array([rng.choice(np.flatnonzero(lab==i),20,replace=False) for i in range(c)])
        for k in ap.BUDGETS:
            ix=groups[:,:k].ravel()
            assert np.array_equal(lab[ix],np.repeat(np.arange(c),k))
            eps.append((dict(seed=seed,policy='Balanced',budget=k*c),ix,np.eye(c,dtype='f')[lab[ix]]))
    for r,ix,y in eps:
        assert np.array_equal(lab[ix],y.argmax(1))
    dump(ds+'_support.json',[dict(seed=r['seed'],policy=r['policy'],budget=r['budget'],train_ids=ids[s].tolist()) for r,s,y in eps])
    return eps
def infer(ds):
    ids,x,_,q,nv=ap.representations(ds,True)
    q=q[nv:].copy()
    eps=cases(ds,ids)
    with np.load(ap.paths(ds)[0]) as raw:cut=3*raw['train_cls'].shape[-1]
    pred=[];order=[]
    for feature in FEATS:
        if feature=='Fusion':
            xx,qq=x,q
        else:
            sl=slice(0,cut) if feature=='DINOv2-S' else slice(cut,None)
            xx=g.norm(np.ascontiguousarray(x[:,sl]));qq=g.norm(np.ascontiguousarray(q[:,sl]))
        print(ds,feature,xx.shape,flush=True)
        w,_,to,_,_=g.graphs(xx,qq)
        rank=base.novelty(xx,qq,to)
        banks=g.diffuse(xx,qq,w,to)
        batch=[e for e in eps if feature=='Fusion' or e[0]['policy']!=ap.AGENT]
        for j in range(0,len(batch),30):
            pred.extend(batch_predict(batch[j:j+30],banks,rank))
        order.extend(dict(dataset=ds,feature=feature,policy=r['policy'],seed=r['seed'],budget=r['budget']) for r,s,y in batch)
        del banks,xx,qq,w,to,rank
        gc.collect()
    assert len(pred)==len(order)==420
    dump(ds+'_order.json',order)
    np.savez_compressed(F/(ds+'_predictions.npz'),predictions=np.stack(pred))
def compute():
    rows=[];summary=[];contrasts=[]
    for ds,c in ap.CLASSES.items():
        y=np.load(f'data/{ds}_128.npz')['test_labels'].ravel().astype(int)
        p=np.load(F/(ds+'_predictions.npz'))['predictions']
        with np.load(ap.OUT/(ds+'_predictions.npz')) as old:
            prev=old['predictions'][:,int(old['nval']):]
        previous={(r['seed'],r['budget'],r['policy']):v for r,v in zip(json.loads((ap.OUT/(ds+'_order.json')).read_text()),prev)}
        diff=0
        for r,v in zip(read(ds+'_order.json'),p,strict=True):
            if r['feature']=='Fusion' and r['policy']!='Balanced':
                diff+=np.count_nonzero(previous[r['seed'],r['budget'],r['policy']]!=v)
            cm=np.bincount(c*y+v,minlength=c*c).reshape(c,c)
            rows.append(dict(**r,acc=100*(v==y).mean(),ba=g.ba(y,v),macro_f1=100*(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()))
        print(ds,'old vs rerun mismatched labels',diff,flush=True)
        for k in ap.BUDGETS:
            sub=[r for r in rows if r['dataset']==ds and r['budget']==c*k]
            def vec(feat,m,metric):
                seq=sorted((r for r in sub if r['feature']==feat and r['policy']==m),key=lambda r:r['seed'])
                assert tuple(r['seed'] for r in seq)==(BALANCED if m=='Balanced' else ap.SEEDS)
                return np.array([r[metric] for r in seq])
            for m in MODES:
                for feat in FEATS:
                    if m==ap.AGENT and feat!='Fusion':continue
                    v=vec(feat,m,'acc')
                    summary.append(dict(dataset=ds,budget=k*c,feature=feat,policy=m,n=len(v),acc=v.mean(),sd=v.std(ddof=1),ba=vec(feat,m,'ba').mean(),macro_f1=vec(feat,m,'macro_f1').mean()))
            for m in MODES:
                for f,b in ([('Fusion','Random')] if m==ap.AGENT else [('DINOv2-S',m),('Specialist',m)]):
                    for metric in ('acc','ba'):
                        x=vec('Fusion',m,metric)-vec(f,b,metric)
                        mu,lo,hi=paired(x)
                        contrasts.append(dict(dataset=ds,budget=c*k,policy=m,base_policy=b,base_feature=f,metric=metric,delta=mu,lo=lo,hi=hi,wins=int((x>0).sum())))
    write('trials.csv',rows);write('summary.csv',summary);write('contrasts.csv',contrasts)
if __name__=='__main__':
    F.mkdir(exist_ok=True,parents=True)
    dump('design.json',dict(balanced_starts=BALANCED,active_starts=ap.SEEDS,shots=ap.BUDGETS,
        primary='Test ACC on the same random supports, varying the encoder only. Then compare the active agent with random using joint features.',
        secondary='Separate per-class stratified supports with no active acquisition. Report BA for comparison with SPARSE and other methods in its appendix.',
        hashes={s:ap.digest(s) for s in ['feature_study.py','active_pool.py','active_evaluate.py','graph_study.py','routing_study.py',*[f'results/active/{d}_queries.json' for d in ap.CLASSES]]}))
    with threadpool_limits(limits=4):
        for d in ap.CLASSES:infer(d)
    compute()
