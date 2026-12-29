"""Follow-up experiment on official validation and previously inspected test splits.
Run graph_study.py then cache_confirmation.py first. The test comparisons here are exploratory.
"""
import json, csv, hashlib
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.stats import t as student
from threadpoolctl import threadpool_limits
import graph_study as g

OUT=g.OUT/"routing"
ROUTE="Adaptive routing"
BLEND="Equal blend"
STATIC="Fixed third"
PRIOR="Episode only"
LOCAL="Image only"
CONTROLS=[BLEND,STATIC,PRIOR,LOCAL,ROUTE]
NAMES=[*g.CONTROL,g.AGENT,*g.EXTERNAL,*CONTROLS]

def features(ds):
    domain,pool=g.DATA[ds]
    blocks=[]
    for name in ("dinov2",domain):
        root=Path('data/sota_features')
        path=root/f"{ds}_128_{name}_224_{pool}.npz"
        with np.load(path) as d,np.load(root/f"{ds}_val_{name}.npz") as v:
            assert str(v["sha256"])==json.loads(str(d["metadata"]))["model_sha256"]
            if not blocks:
                ids,labels=d["train_ids"],d["train_labels"]
                ep=json.loads(str(d["episodes"]))
            else:
                assert np.array_equal(ids,d["train_ids"]) and np.array_equal(labels,d["train_labels"])
            block=[]
            for part in ("cls","patch","texture"):
                val=g.norm(v[part].mean(1))
                x=g.norm(d["train_"+part].mean(1))
                q=g.norm(d["test_"+part].mean(1))
                block.append((x,np.vstack((val,q))))
            blocks.append(block)
    return ids,labels,ep,len(val),g.merge(blocks)

def novelty(x,q,test):
    # Same directed 24-NN average for calibration and each new query. No query-query edges.
    tr=g.stochastic(g.neighbors(x))
    def residual(z,u):
        return np.log(np.maximum(1.-np.einsum("ij,ij->i",z,g.norm(u@x)),1e-6))
    r=residual(x,tr)
    reference=np.sort(r-tr@r)
    mismatch=residual(q,test)-test@r
    return (np.searchsorted(reference,mismatch)+.5)/(len(x)+1)

def prototype_reliability(x,s,y):
    # Dispersion of estimated class shares relative to the balanced support.
    cent=y.T@x[s]/y.sum(0)[:,None]
    probs=softmax(10*g.centroid_scores(x,cent),axis=1)
    probs[s]=y
    means=(probs.T@x)/probs.sum(0)[:,None]
    mass=softmax(10*g.centroid_scores(x,means),axis=1).mean(0)
    cv=float(mass.std()/mass.mean())
    return cv,float(np.exp(-8*cv**2))

def policy(scores,rank,trust):
    # All ablations share the same frozen logits. Centering and scaling avoid arbitrary score units.
    def standard(z):
        return g.norm(z-z.mean(1,keepdims=True))
    graph=standard(scores[g.AGENT])
    proto=standard(scores["Soft k-Means"])
    gate=trust*rank[:,None]**2
    for key,w in zip(CONTROLS,(.5,1/3,trust/3,rank[:,None]**2,gate)):
        scores[key]=graph+w*(proto-graph)
    return gate

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def predict(ds):
    ids,labels,ep,nval,(x,q)=features(ds)
    w,sm,test,a,b=g.graphs(x,q)
    rank=novelty(x,q,test)
    banks=g.diffuse(x,q,w,test)
    sgc=g.sgc_banks(x,q,a,b)
    lap=g.lap_banks(x,q,a)
    hidden=np.flatnonzero(~np.isin(ids,np.unique(np.concatenate(list(ep.values())))))
    log=[]; preds=[]
    old=json.loads((g.OUT/f"{ds}_audit.json").read_text(encoding="utf-8"))
    print(ds,"prepared",flush=True)
    for k in g.SHOTS:
        for seed in g.SEEDS:
            s=g.draw(labels,hidden,k,seed)
            assert np.array_equal(ids[s],old[len(log)]["support_ids"])
            y=np.eye(int(labels.max())+1,dtype='f')[labels[s]]
            scores,_=g.controller(banks,s,y)
            scores.update(g.compare(x,q,w,sm,test,sgc,lap,s,y))
            cv,trust=prototype_reliability(x,s,y)
            gate=policy(scores,rank,trust)
            assert list(scores)==NAMES and all(np.isfinite(v).all() for v in scores.values())
            log.append(dict(dataset=ds,shots=k,seed=seed,cv=cv,trust=trust,
                         weight_val=gate[:nval].mean(),weight_test=gate[nval:].mean()))
            preds.append(np.stack([v.argmax(1) for v in scores.values()]).astype("uint8"))
        print(ds,k,flush=True)
    np.savez_compressed(OUT/f"{ds}.npz",preds=np.stack(preds),names=NAMES,nval=nval,rank=rank)
    write(ds+"_log.csv",log)

def score():
    rows=[]; summary=[]
    for ds in g.DATA:
        with np.load(OUT/f"{ds}.npz") as f:
            pred=f['preds']
            nv=int(f['nval'])
        with np.load(Path("data")/f"{ds}_128.npz") as f:
            truth={split:f[split+"_labels"].ravel() for split in ("val","test")}
        assert len(truth['val'])==nv and sum(map(len,truth.values()))==pred.shape[2]
        log=list(csv.DictReader((OUT/f"{ds}_log.csv").open(encoding="utf-8-sig")))
        for split,ty in truth.items():
            ps=pred[:,:,:nv] if split=="val" else pred[:,:,nv:]
            c=int(ty.max())+1
            for item,results in zip(log,ps,strict=True):
                for name,v in zip(NAMES,results,strict=True):
                    cm=np.bincount(ty.astype(int)*c+v,minlength=c*c).reshape(c,c)
                    rows.append(dict(dataset=ds,split=split,shots=int(item['shots']),seed=int(item['seed']),method=name,
                        ba=g.ba(ty,v),acc=100*np.mean(v==ty),f1=100*np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))))
            for k in g.SHOTS:
                sub=[r for r in rows if r["dataset"]==ds and r["split"]==split and r["shots"]==k]
                def series(m,key='ba'):
                    return np.array([r[key] for r in sub if r["method"]==m])
                for name in NAMES:
                    ba=series(name)
                    delta=series(ROUTE)-ba
                    n=len(ba)
                    assert n==20
                    radius=student.ppf(.975,n-1)*delta.std(ddof=1)/np.sqrt(n)
                    summary.append(dict(dataset=ds,split=split,shots=k,method=name,ba=ba.mean(),sd=ba.std(ddof=1),
                        acc=series(name,"acc").mean(),f1=series(name,"f1").mean(),delta=delta.mean(),lo=delta.mean()-radius,
                        hi=delta.mean()+radius,wins=int((delta>0).sum()),ties=int((delta==0).sum())))
    write("trials.csv",rows)
    write("summary.csv",summary)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    design=dict(sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),names=NAMES,
        primary="official val, paired BA delta over Plain ridge and Equal blend",
        controls="Fixed third, Episode only, Image only, all fixed depths and ingredients",
        secondary="official test, exploratory after inspection of the first graph results",
        caveat="same datasets, same train support draws; no claim of blind test or new external site")
    (OUT/"design.json").write_text(json.dumps(design,indent=2),encoding='utf-8')
    with threadpool_limits(limits=4):
        for ds in g.DATA:
            predict(ds)
        score()

