"""Pool-based active acquisition. Only the annotation simulator can read a requested label."""
from pathlib import Path
import hashlib, json
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from scipy.special import softmax
from scipy.linalg import solve
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import graph_study as g

OUT=Path('results/active')
CACHE=Path('.runtime/active')
STAGES=(2,3,5,8,10,15,20)
BUDGETS=(5,10,20)
SEEDS=tuple(range(41001,41021))
CLASSES={'pathmnist':9,'bloodmnist':8}
AGENT="Active agent"
ABLATION="Coverage only"
POLICIES=("Random","Margin","CoreSet","BADGE","TypiClust",ABLATION,AGENT)

def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def paths(ds):
    domain,pool=g.DATA[ds]
    return [Path(f"data/sota_features/{ds}_128_{name}_224_{pool}.npz") for name in ("dinov2",domain)]

def pool_rows(ds):
    # 4096 randomly cached training images outside all original stratified Path supports.
    # All Blood training images are cached. No label balancing in the acquisition pool.
    with np.load(paths(ds)[0]) as f:
        ids=f["train_ids"]
        pos=np.arange(len(ids))
        if ds=="pathmnist":
            previously_drawn=np.unique(np.concatenate(list(json.loads(str(f["episodes"])).values())))
            pos=pos[~np.isin(ids,previously_drawn)]
        assert len(pos)==(4096 if ds=="pathmnist" else 11959)
        return ids[pos],pos

def representations(ds,with_queries=False):
    ids,pos=pool_rows(ds)
    xs=[];qs=[];nv=None
    for path,weight,model in zip(paths(ds),(.25,.75),('dinov2',g.DATA[ds][0])):
        with np.load(path) as f:
            assert np.array_equal(ids,f['train_ids'][pos])
            for part,part_weight in zip(("cls","patch","texture"),(.45,.35,.20)):
                x=g.norm(f['train_'+part][pos].mean(1))
                mu=x.mean(0)
                scale=np.float32(np.sqrt(weight*part_weight))
                xs.append(g.norm(x-mu)*scale)
                if model!='dinov2' and part=='cls':
                    spec=g.norm(x-mu)
                if with_queries:
                    with np.load(path.parent/f"{ds}_val_{model}.npz") as val:
                        assert str(val["sha256"])==json.loads(str(f["metadata"]))["model_sha256"]
                        v=g.norm(val[part].mean(1)); t=g.norm(f["test_"+part].mean(1))
                    nv=len(v)
                    qs.append(g.norm(np.vstack((v,t))-mu)*scale)
    return ids,np.hstack(xs),spec,(np.hstack(qs) if with_queries else None),nv

def prepare(ds):
    ids,x,spec,_,_=representations(ds)
    # All selectors use the same label-free coordinates. Smooth specialist class tokens
    # twice and compress their concatenation with the original representation.
    a=g.neighbors(spec,k=24)
    w=g.stochastic(a+a.T)
    local=g.norm(w@g.norm(w@spec))
    zz=np.hstack((np.sqrt(np.float32(.40))*x,np.sqrt(np.float32(.60))*local))
    pca=PCA(n_components=128,svd_solver="randomized",iterated_power=3,random_state=4077)
    z=g.norm(pca.fit_transform(zz)).astype('f',order='C')
    density=[]
    for i in range(0,len(z),512):
        sim=z[i:i+512]@z.T
        sim[np.arange(len(sim)),np.arange(len(sim))+i]=-np.inf
        density.extend(np.partition(sim,-20,axis=1)[:,-20:].mean(1))
    typ=rankdata(density)/len(z)
    clusters={}
    for step in STAGES[1:]:
        size=step*CLASSES[ds]
        labels=MiniBatchKMeans(n_clusters=size,batch_size=1024,n_init=3,max_iter=100,
            random_state=9010+step,reassignment_ratio=0).fit_predict(z)
        # Rank within each cluster by mean Euclidean distance to the nearest 20 members.
        groups=[]
        for c in range(size):
            ii=np.flatnonzero(labels==c)
            if len(ii)==0:continue
            if len(ii)>1:
                dist=np.sqrt(np.maximum(0,2-2*z[ii]@z[ii].T))
                np.fill_diagonal(dist,np.inf)
                k=min(20,len(ii)-1)
                typicality=np.partition(dist,k-1,axis=1)[:,:k].mean(1)
                ii=ii[np.argsort(typicality,kind="stable")]
            groups.append(ii)
        clusters[size]=groups
    CACHE.mkdir(exist_ok=True,parents=True)
    np.savez(CACHE/f"{ds}.npz",ids=ids,z=z,typ=typ,clusters=json.dumps({str(b):[v.tolist() for v in groups] for b,groups in clusters.items()}))
    print(ds,"training pool",len(ids),"selector PCA explained variance",round(float(pca.explained_variance_ratio_.sum()),4),flush=True)
    return ids,z,typ,clusters

class Oracle:
    """One call per batch. Enforce that no duplicate or over-budget query is silently discarded."""
    def __init__(self,labels,limit):
        self._labels=labels
        self._seen=set()
        self.limit=limit
    def query(self,idx):
        assert len(idx)>0 and len(set(idx))==len(idx)
        assert not self._seen.intersection(idx) and len(self._seen)+len(idx)<=self.limit
        assert min(idx)>=0 and max(idx)<len(self._labels)
        self._seen.update(idx)
        return self._labels[idx].copy()

def probabilities(z,paid,known,C):
    u=z[paid]
    dual=solve(u@u.T+.5*np.eye(len(paid),dtype="f"),np.eye(C,dtype="f")[known],assume_a='pos')
    logits=(z@(u.T@dual))*12
    logits[:,np.bincount(known,minlength=C)==0]=-1e6
    return softmax(logits,axis=1)

def typiclust(groups,paid,n):
    old=set(paid)
    count=np.array([sum(i in old for i in v) for v in groups])
    sizes=np.array([len(v) for v in groups])
    out=[]
    while len(out)<n:
        c=min((j for j in range(len(groups)) if count[j]<sizes[j]),key=lambda j:(count[j],-sizes[j],j))
        idx=next(i for i in groups[c] if i not in old)
        count[c]+=1
        out.append(idx);old.add(idx)
    return np.array(out,dtype=int)

def choose(name,z,typ,groups,paid,known,C,n,rng):
    """Pure proposal function. No full label vector, validation or test images in its inputs."""
    free=np.ones(len(z),dtype=bool);free[paid]=False
    pending=np.flatnonzero(free)
    if name=="Random":
        return rng.choice(pending,n,replace=False)
    if name=="TypiClust":
        return typiclust(groups,paid,n)
    if name in ('Margin','BADGE',AGENT):
        p=probabilities(z,paid,known,C)
        top=np.sort(p,axis=1)
        gap=top[:,-1]-top[:,-2]
        if name=='Margin':
            return pending[np.argsort(gap[pending],kind="stable")[:n]]
        if name=='BADGE':
            # Gradient embedding for the surrogate last layer. Use the product
            # of inner products to avoid materializing a Kronecker feature.
            r=p.copy()
            r[np.arange(len(z)),p.argmax(1)]-=1
            norms=(r*r).sum(1)
            d=np.full(len(z),np.inf)
            out=[]
            for j in range(n):
                if not j:
                    candidate=int(pending[norms[pending].argmax()])
                else:
                    weight=np.where(free,d,0).astype(float)
                    candidate=int(rng.choice(len(z),p=weight/weight.sum())) if weight.sum()>0 else int(rng.choice(np.flatnonzero(free)))
                free[candidate]=False
                out.append(candidate)
                dist=norms+norms[candidate]-2*(z@z[candidate])*(r@r[candidate])
                d=np.minimum(d,np.maximum(dist,0))
            return np.array(out,dtype=int)
    # Farthest-first distance to all paid and pending points. Update within
    # the batch, but do not ask for labels before the whole proposal is fixed.
    dist=np.maximum(1-(z@z[paid].T).max(1),0.)
    scale=np.ones(len(z),dtype='f')
    if name in (AGENT,ABLATION):
        scale=(.22+.78*typ).astype('f')
    if name==AGENT:
        count=np.bincount(known,minlength=C)
        # Fewer observed labels increase priority. Probabilities estimate the
        # potential class contribution, including on boundary cases.
        scarcity=np.sqrt((count.mean()+1)/(count+1))
        balance=np.clip(p@scarcity,.5,2.)
        beta=.5 if (count==0).any() else 1.6
        scale*=balance*(1+beta*(1-gap))
    elif name not in (ABLATION,"CoreSet"):
        raise ValueError(name)
    out=[]
    for j in range(n):
        score=scale*dist
        score[~free]=-1
        i=int(np.argmax(score))
        out.append(i);free[i]=False
        dist=np.minimum(dist,np.maximum(1-z@z[i],0.))
    return np.array(out,dtype=int)

def rollout(policy,seed,initial,z,typ,clusters,C,query):
    """Run with a caller-supplied annotate(indices) function. Record each proposal before seeing its labels."""
    paid=np.array([],dtype=int);known=np.array([],dtype=int)
    rng=np.random.default_rng(seed+445)
    rounds=[]
    for step in STAGES:
        size=C*step
        propose=initial.copy() if not len(paid) else choose(policy,z,typ,clusters[size],paid,known,C,size-len(paid),rng)
        record=dict(budget=size,positions=propose.tolist())
        labels=query(propose)
        paid=np.r_[paid,propose]; known=np.r_[known,labels]
        record.update(labels=labels.tolist(),counts=np.bincount(known,minlength=C).tolist())
        rounds.append(record)
        assert len(paid)==size
    return dict(policy=policy,seed=seed,rounds=rounds)

def acquire(ds):
    ids,z,typ,clusters=prepare(ds)
    C=CLASSES[ds]
    # The simulator has access to labels. Its only public observation is the answer to a paid query.
    with np.load(paths(ds)[0]) as f:
        labels=f["train_labels"][pool_rows(ds)[1]]
    records=[]
    for seed in SEEDS:
        initial=np.random.default_rng(seed).choice(len(ids),C*STAGES[0],replace=False)
        for name in POLICIES:
            oracle=Oracle(labels,C*STAGES[-1])
            records.append(rollout(name,seed,initial,z,typ,clusters,C,oracle.query))
        if (seed-SEEDS[0]+1)%5==0:
            print(ds,seed,flush=True)
    (OUT/f'{ds}_queries.json').write_text(json.dumps(dict(train_ids=ids.tolist(),records=records)),encoding='utf-8')

if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    spec=dict(seeds=SEEDS,rounds=STAGES,report=BUDGETS,methods=POLICIES,classes=CLASSES,
              acquisition_sha256=digest(__file__),
              primary='Paired test ACC at total 5C labels, Active agent minus Random. Secondary budgets 10C and 20C.',
              secondary='BA, macro F1, class coverage, versus coverage-only ablation and other selection rules',
              protocol='Common 2C uniform warm start, no class balancing. Previously examined official test images. No labels shown before purchase.')
    (OUT/'acquisition_design.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
    with threadpool_limits(limits=3):
        for ds in CLASSES:acquire(ds)

