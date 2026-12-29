"""Hold the graph/prototype classifier fixed and change the acquisition rule only."""
import json, csv
import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from scipy.stats import t
import active_pool as ap
import routing_study as base
from active_pool import g,OUT,CLASSES,SEEDS,POLICIES,AGENT,BUDGETS,threadpool_limits

def write_csv(file,rows):
    with (OUT/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def episodes(ds):
    obj=json.loads((OUT/f'{ds}_queries.json').read_text(encoding='utf-8'))
    c=CLASSES[ds]
    for r in obj['records']:
        pos=[]; revealed=[]
        for step in r['rounds']:
            pos+=step['positions']; revealed+=step['labels']
            assert len(set(pos))==len(pos)==step["budget"]
            if len(pos)//c not in BUDGETS:continue
            counts=np.bincount(revealed,minlength=c)
            yield dict(dataset=ds,seed=r['seed'],policy=r['policy'],budget=len(pos),covered=int((counts>0).sum()),
                       min_class=int(counts.min())),np.array(pos),np.eye(c,dtype='f')[revealed]

def class_weights(v,y):
    # Same leave-one-out rule as graph_study, except each class now has its own count.
    k=len(y)/y.shape[1]
    prior=np.array([.7*(k/10)**2,1.2*k/10,1.5,1.5,10/k,.5*(10/k)**2])[:,None]
    prior/=prior.sum()
    truth=(v*y[None]).sum(-1)
    p=softmax(v*14,-1)
    risk=-np.log((p*y[None]).sum(-1)+1e-8).mean(1,keepdims=True)
    trust=softmax(np.log(prior)-4*risk+6*truth,axis=0)
    return (trust@y)/np.maximum(y.sum(0),1)

def fit(ep,banks):
    rec,s,y=ep
    c=y.shape[1]
    count=y.sum(0)
    seen=np.flatnonzero(count)
    gram=[];loo=[];project=[]
    for x,_ in banks:
        z=x[s]
        ident=np.eye(len(s),dtype='f')
        inv=solve(z@z.T+.5*ident,ident,assume_a='pos')
        b=inv@y
        loo.append(y-b/np.diag(inv)[:,None])
        project.append(z.T@b)
    weights=class_weights(np.stack(loo),y)
    graph=[a*wt[None,:].astype('f') for a,wt in zip(project,weights)]
    x=banks[0][0]
    centers=y[:,seen].T@x[s]/count[seen,None]
    soft=softmax(10*g.centroid_scores(x,centers),axis=1)
    soft[s]=y[:,seen]
    refined=soft.T@x/soft.sum(0)[:,None]
    mass=np.zeros(c)
    mass[seen]=softmax(10*g.centroid_scores(x,refined),axis=1).mean(0)
    reliability=np.exp(-8*(mass.std()/mass.mean())**2)
    proto=np.zeros((x.shape[1],c),dtype='f')
    proto[:,seen]=refined.T
    return graph,proto,seen,reliability

def standard(z):
    return g.norm(z-z.mean(1,keepdims=True))

def batch_predict(eps,banks,rank):
    # Separate all training from reading query features. Batch linear projections for speed.
    fits=[fit(e,banks) for e in eps]
    n=len(eps); m=len(rank)
    pmat=np.hstack([f[1] for f in fits])
    proto=(2*(banks[0][1]@pmat)-(pmat**2).sum(0)).reshape(m,n,-1)
    graph=np.zeros_like(proto)
    for i,(_,q) in enumerate(banks):
        graph+=(q@np.hstack([f[0][i] for f in fits])).reshape(m,n,-1)
    for j,(weights,centers,seen,trust) in enumerate(fits):
        a=standard(graph[:,j,:][:,seen])
        b=standard(proto[:,j,:][:,seen])
        combined=a+(trust*rank[:,None]**2)*(b-a)
        assert np.isfinite(combined).all()
        yield seen[combined.argmax(1)].astype('uint8')

def predict(ds):
    ids,x,spec,q,nv=ap.representations(ds,True)
    del spec
    ledger=json.loads((OUT/f'{ds}_queries.json').read_text(encoding='utf-8'))
    assert np.array_equal(ledger['train_ids'],ids)
    w,_,to_query,_,_=g.graphs(x,q)
    rank=base.novelty(x,q,to_query)
    banks=g.diffuse(x,q,w,to_query)
    eps=list(episodes(ds))
    out=[]
    for start in range(0,len(eps),35):
        out+=list(batch_predict(eps[start:start+35],banks,rank))
        if len(out)%105==0:print(ds,len(out),"/",len(eps),flush=True)
    assert len(out)==len(eps)
    np.savez_compressed(OUT/f"{ds}_predictions.npz",predictions=np.stack(out),nval=nv)
    (OUT/f"{ds}_order.json").write_text(json.dumps([e[0] for e in eps]),encoding='utf-8')

def paired(d):
    n=len(d)
    if n<2:return (None,None,None)
    mu=d.mean()
    r=t.ppf(.975,n-1)*d.std(ddof=1)/np.sqrt(n)
    return (mu,mu-r,mu+r)

def score():
    rows=[]; summaries=[]; pairs=[]
    for ds,c in CLASSES.items():
        with np.load(OUT/f"{ds}_predictions.npz") as f:
            arr=f["predictions"]; nv=int(f["nval"])
        order=json.loads((OUT/f"{ds}_order.json").read_text(encoding="utf-8"))
        with np.load(f'data/{ds}_128.npz') as src:
            truth={split:src[split+'_labels'].ravel().astype(int) for split in ('val','test')}
        assert len(truth['val'])==nv and arr.shape==(len(order),sum(len(a) for a in truth.values()))
        for split,y in truth.items():
            part=arr[:,:nv] if split=="val" else arr[:,nv:]
            for r,p in zip(order,part,strict=True):
                cm=np.bincount(c*y+p,minlength=c*c).reshape(c,c)
                rows.append(dict(**r,split=split,acc=100*np.mean(y==p),ba=g.ba(y,p),
                                 f1=100*np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))))
            for k in BUDGETS:
                def seq(m,key):
                    ordered=sorted((r for r in rows if r["dataset"]==ds and r["budget"]==c*k and r["policy"]==m and r["split"]==split),key=lambda r:r["seed"])
                    assert tuple(r["seed"] for r in ordered)==SEEDS
                    return np.array([r[key] for r in ordered])
                for m in POLICIES:
                    acc=seq(m,"acc");ba=seq(m,"ba")
                    shared=(seq(m,"covered")==c)&(seq(AGENT,"covered")==c)
                    summaries.append(dict(dataset=ds,split=split,budget=k*c,policy=m,acc=acc.mean(),
                        sd=acc.std(ddof=1),ba=ba.mean(),f1=seq(m,"f1").mean(),complete=int((seq(m,"covered")==c).sum()),
                        smallest=seq(m,"min_class").mean()))
                    if m==AGENT:continue
                    delta=seq(AGENT,'acc')-acc
                    gain,lo,hi=paired(delta)
                    dba=seq(AGENT,'ba')-ba
                    cg,cl,ch=paired(delta[shared])
                    pairs.append(dict(dataset=ds,split=split,budget=k*c,reference=m,delta=gain,lo=lo,hi=hi,
                         wins=int((delta>0).sum()),ties=int((delta==0).sum()),ba_delta=dba.mean(),shared_n=int(shared.sum()),
                         both_complete_delta=cg,both_complete_lo=cl,both_complete_hi=ch))
    write_csv("trials.csv",rows)
    write_csv("summary.csv",summaries)
    write_csv("paired.csv",pairs)
    for p in pairs:
        if p["split"]=="test" and p["reference"] in ("Random",ap.ABLATION):
            print(p["dataset"],p["budget"],p["reference"],*[round(p[k],3) for k in ("delta","lo","hi","both_complete_delta")],flush=True)

if __name__=="__main__":
    design=json.loads((OUT/'acquisition_design.json').read_text())
    assert design['acquisition_sha256']==ap.digest('active_pool.py')
    design['hashes']={name:ap.digest(name) for name in ['active_evaluate.py','graph_study.py','routing_study.py',*[OUT.as_posix()+'/'+ds+'_queries.json' for ds in CLASSES]]}
    (OUT/'evaluation_design.json').write_text(json.dumps(design,indent=2),encoding="utf-8")
    with threadpool_limits(limits=4):
        for ds in CLASSES:predict(ds)
    # Both complete prediction matrices have been saved before reading either evaluation label vector.
    score()

