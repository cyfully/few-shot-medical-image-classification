"""Paired few-shot study. Uses the existing frozen feature caches; no new encoders."""
import csv, json, hashlib, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.special import softmax
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from scipy.stats import t as student
from sklearn.linear_model import LogisticRegression

OUT = Path("results/graph_study")
DATA = {"pathmnist": ("phikon",4096), "bloodmnist": ("dinobloom",-1)}
SHOTS = (5,10,20)
SEEDS = range(20261,20281)

def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

def ba(y, pred):
    return 100*np.mean(np.bincount(y, weights=(y==pred))/np.bincount(y))

def inputs(ds, dev):
    domain,pool = DATA[ds]
    paths = [Path(f"data/sota_features/{ds}_128_{e}_224_{pool}.npz") for e in ("dinov2",domain)]
    with np.load(paths[0]) as d:
        ids, labels = d["train_ids"],d["train_labels"]
        episodes = json.loads(str(d["episodes"]))
        used = np.isin(ids,np.unique(np.concatenate(list(episodes.values()))))
        hidden = np.flatnonzero(~used)
        ty = labels[hidden] if dev else None
    blocks = []
    for path in paths:
        with np.load(path) as d:
            assert np.array_equal(ids,d["train_ids"]) and np.array_equal(labels,d["train_labels"])
            block = []
            for v in ("cls","patch","texture"):
                x=d["train_"+v]
                a=norm(x.mean(1))
                q=a[hidden] if dev else norm(d["test_"+v].mean(1))
                block.append((a[used] if dev else a, q))
            blocks.append(block)
    if dev:
        ids, labels = ids[used], labels[used]
    return paths, ids, labels, episodes, hidden, ty, blocks

def merge(blocks, specialist=.75):
    vs=[]
    for bank,wt in zip(blocks,[1-specialist,specialist]):
        for (x,q),w in zip(bank,[.45,.35,.20]):
            m=x.mean(0)
            vs.append([norm(z-m)*np.float32(np.sqrt(w*wt)) for z in (x,q)])
    return [np.hstack(xs) for xs in zip(*vs)]

def neighbors(x, q=None, k=24):
    same=q is None
    if same:
        q=x
    idx=[]; val=[]
    for i in range(0,len(q),512):
        a=q[i:i+512]@x.T
        rows=np.arange(len(a))
        if same:
            a[rows,i+rows]=-np.inf
        ix=np.argpartition(-a,k-1)[:,:k]
        d=np.maximum(1.-a[rows[:,None],ix],1e-5)
        idx.append(ix); val.append(d)
    d=np.concatenate(val); ix=np.concatenate(idx)
    weights=np.exp(-3*d/d.max(1,keepdims=True))
    return sp.csr_matrix((weights.ravel(),ix.ravel(),np.arange(0,(len(q)+1)*k,k)),shape=(len(q),len(x)))

def stochastic(w):
    return (sp.diags(1/np.maximum(w.sum(1).A1,1e-9))@w).tocsr()

def graphs(x,q):
    a=neighbors(x)
    w=(a+a.T)*.5
    root=sp.diags(1/np.sqrt(w.sum(1).A1))
    b=neighbors(x,q)
    return stochastic(w), (root@w@root).tocsr(), stochastic(b), w, b

def ridge(x,q,s,y,reg=.5):
    z=x[s]
    coef=solve(z@z.T+np.eye(len(s),dtype='f')*reg,y,assume_a='pos')
    return (q@z.T)@coef

def spread(sm, test,s,y,alpha=.95,steps=80):
    bias=np.zeros((sm.shape[0],y.shape[1]),dtype='f')
    bias[s]=y
    f=bias.copy()
    for _ in range(steps):
        f=alpha*(sm@f)+bias
    return f,test@f

def tool(a,b,s,y):
    z=a[s]
    inv=solve(z@z.T+np.eye(len(s),dtype='f')*.5,np.eye(len(s),dtype='f'),assume_a='pos')
    coef=inv@y
    loo=y-coef/np.diag(inv)[:,None]
    return loo,(b@z.T)@coef


DEPTHS=(0,1,2,4,8,16)
EXTERNAL=("SimpleShot","Soft k-Means","Label Propagation","Label Spreading","SGC","LapRLS")
CONTROL=("Plain ridge","Fixed 1","Fixed 2","Fixed 4","Fixed 8","Fixed 16","Uniform","Budget only")
AGENT="Graph controller"

def diffuse(x,q,w,test):
    banks=[(x,q)]
    for depth in range(1,max(DEPTHS)+1):
        # Query images never exchange information or update training nodes.
        q=norm(test@x)
        x=norm(w@x)
        if depth in DEPTHS:
            banks.append((x,q))
    return banks

def decide(v,y):
    """Evaluate actions by leave-one-label-out (exact ridge PRESS). No queries or query labels."""
    k=len(y)/y.shape[1]
    # Fixed rule from train-only development. Several depths can share a class.
    prior=np.array([.7*(k/10)**2,1.2*k/10,1.5,1.5,10/k,.5*(10/k)**2])[:,None]
    prior/=prior.sum()
    truth=(v*y[None]).sum(-1)
    p=softmax(v*14,-1)
    risk=-np.log((p*y[None]).sum(-1)+1e-8).mean(1,keepdims=True)
    trust=softmax(np.log(prior)-4*risk+6*truth,axis=0)
    weights=trust@y/k
    assert np.allclose(weights.sum(0),1)
    return prior,weights,risk[:,0]

def controller(banks,s,y):
    models=[tool(*bank,s,y) for bank in banks]
    prior,weights,risk=decide(np.stack([m[0] for m in models]),y)
    q=np.stack([m[1] for m in models])
    ans=dict(zip(CONTROL[:6],q))
    ans["Uniform"]=q.mean(0)
    ans["Budget only"]=(q*prior[:,None,:]).sum(0)
    ans[AGENT]=(q*weights[:,None,:]).sum(0)
    return ans,dict(weights=weights.T.tolist(),prior=prior.ravel().tolist(),loss=risk.tolist())

def sgc_banks(x,q,w,b):
    # SGC, Wu et al., K=2. Queries get an incoming row and a self loop only.
    d=(1+w.sum(1).A1)**(-.5)
    e=(1+b.sum(1).A1)**(-.5)
    a=(sp.diags(d)@(w+sp.eye(len(x),dtype='f'))@sp.diags(d)).tocsr()
    h=(sp.diags(e)@b@sp.diags(d)).tocsr()
    for i in range(2):
        q=(h@x)+(e**2)[:,None]*q
        x=a@x
    return x,q

def logistic(x,q,s,y):
    # Orthonormal coordinates in the span of support. Same L2 penalty as full-dimensional logit.
    z=x[s].astype('d')
    root=np.linalg.cholesky(z@z.T+1e-9*np.eye(len(s)))
    model=LogisticRegression(C=30.,max_iter=500,tol=1e-6)
    model.fit(root,y.argmax(1))
    basis=solve(root.T,model.coef_.T)
    return ((q@x[s].T)@basis)+model.intercept_

def lap_banks(x,q,w):
    # Linear LapRLS in the primal. Objective: ||X_S B-Y||^2+.5||B||^2+(1/n)tr(B' X' L X B).
    from scipy.linalg import cholesky,solve_triangular
    l=sp.diags(w.sum(1).A1)-w
    cov=(x.T@(l@x))/len(x)
    root=cholesky(cov+np.eye(len(cov),dtype='f')*.5,lower=True)
    return tuple(solve_triangular(root,z.T,lower=True).T for z in (x,q))

def centroid_scores(q,means):
    return 2*(q@means.T)-(means**2).sum(1)

def compare(x,q,w,sm,test,sgc,lap,s,y):
    # External inference rules; representations and support draws matched.
    cent=y.T@x[s]/y.sum(0)[:,None]
    ans={"SimpleShot":centroid_scores(q,cent)}
    # Ren et al.: one soft reassignment. Shared scale sqrt(10) on both embeddings.
    soft=softmax(10*centroid_scores(x,cent),axis=1)
    soft[s]=y
    means=(soft.T@x)/soft.sum(0)[:,None]
    ans["Soft k-Means"]=centroid_scores(q,means)
    f=np.zeros((len(x),y.shape[1]),dtype='f')
    f[s]=y
    for _ in range(200):
        f=w@f
        f[s]=y
    ans["Label Propagation"]=test@f
    ans["Label Spreading"]=spread(sm,test,s,y)[1]
    ans["SGC"]=logistic(*sgc,s,y)
    ans["LapRLS"]=ridge(*lap,s,y,reg=1.)
    return ans

def draw(labels,hidden,k,seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.choice(hidden[labels[hidden]==c],20,replace=False)[:k] for c in range(int(labels.max())+1)])

def run(ds):
    paths,ids,labels,ep,hidden,_,blocks=inputs(ds,False)
    x,q=merge(blocks)
    del blocks
    w,sm,test,a,b=graphs(x,q)
    banks=diffuse(x,q,w,test)
    sgc=sgc_banks(x,q,a,b)
    lap=lap_banks(x,q,a)
    print(ds,"ready",flush=True)
    log=[]; preds=[]
    for group,seeds in (("new",SEEDS),("original",range(10))):
        for k in SHOTS:
            for seed in seeds:
                s=draw(labels,hidden,k,seed) if group=="new" else np.searchsorted(ids,ep[f"{seed}:{k}"])
                c=int(labels.max())+1
                target=np.eye(c,dtype='f')[labels[s]]
                assert len(np.unique(ids[s]))==c*k and np.all(target.sum(0)==k)
                assert (group=="original") or np.isin(s,hidden).all()
                scores,details=controller(banks,s,target)
                scores.update(compare(x,q,w,sm,test,sgc,lap,s,target))
                assert list(scores)==[*CONTROL,AGENT,*EXTERNAL]
                assert all(np.isfinite(v).all() for v in scores.values())
                log.append(dict(dataset=ds,group=group,shots=k,seed=seed,support_ids=ids[s].tolist(),**details))
                preds.append(np.stack([v.argmax(1) for v in scores.values()]).astype('uint8'))
            print(ds,group,k,flush=True)
    # Official label access only after the predictions for *all* 90 episodes.
    (OUT/f"{ds}_audit.json").write_text(json.dumps(log),encoding="utf-8")
    np.savez_compressed(OUT/f"{ds}_pred.npz",preds=np.stack(preds),names=list(scores))
    with np.load(paths[0]) as d, np.load(paths[1]) as other:
        ty=d["test_labels"]
        assert np.array_equal(ty,other["test_labels"])
    rows=[]
    for item,pred in zip(log,preds):
        for m,v in zip(scores,pred):
            cm=np.bincount(ty.astype(int)*c+v,minlength=c*c).reshape(c,c)
            rows.append(dict(**{key:item[key] for key in ("dataset","group","shots","seed")},method=m,
                             ba=ba(ty,v),acc=100*np.mean(v==ty),f1=100*np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))))
    return rows

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summarize(rows):
    records=[]
    for ds in DATA:
        for group in ("new","original"):
            for k in SHOTS:
                sub=[a for a in rows if a['dataset']==ds and a['group']==group and a['shots']==k]
                def series(m,key='ba'):
                    return np.array([float(a[key]) for a in sub if a["method"]==m])
                for m in (*CONTROL,*EXTERNAL,AGENT):
                    a=series(m)
                    gap=series(AGENT)-a
                    n=len(gap)
                    assert n==(20 if group=="new" else 10)
                    radius=student.ppf(.975,n-1)*gap.std(ddof=1)/np.sqrt(n)
                    records.append(dict(dataset=ds,group=group,shots=k,method=m,n=n,ba=a.mean(),sd=a.std(ddof=1),
                                    acc=series(m,'acc').mean(),f1=series(m,'f1').mean(),delta=gap.mean(),
                                    lo=gap.mean()-radius,hi=gap.mean()+radius,wins=int((gap>0).sum()),ties=int((gap==0).sum())))
    write("summary.csv",records)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    run_id=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/"design.json").write_text(json.dumps(dict(sha256=run_id,depths=DEPTHS,primary_seeds=list(SEEDS),shots=SHOTS,
                     external=EXTERNAL,control=CONTROL,primary="paired BA: Graph controller minus Plain ridge",
                     policy="paired BA: Graph controller minus Uniform and Budget only",
                     reference="original seeds 0-9, previously evaluated; no model selection on official test here"),indent=2),encoding="utf-8")
    with threadpool_limits(limits=4):
        rows=[]
        for ds in DATA:
            rows+=run(ds)
            write("trials.csv",rows)
        summarize(rows)

