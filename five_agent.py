"""Cross-fitted, support-only decision agent. No queries or extra labels enter its fit."""
from five_protocol import *
from scipy.special import softmax, logsumexp
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-9)

def features(ds):
    # Only the specific n*C support rows are ever used to fit each model.
    ids=np.unique(np.concatenate([r['train_ids'] for r in episodes(ds)]))
    groups=[]
    for name in ('dinov2','phikon' if ds==P else 'dinobloom'):
        with np.load(next((DATA/'sota_features').glob(f'{ds}_128_{name}_*.npz'))) as z:
            lut={int(k):i for i,k in enumerate(z['train_ids'])}
            rows=[lut[int(k)] for k in ids]
            assert np.array_equal(z['train_ids'][rows],ids)
            for rec in episodes(ds):
                assert np.array_equal(z['train_labels'][rows][rec['local']].reshape(-1),rec['labels'])
            for key in ('cls','patch','texture'):
                tr=unit(z['train_'+key][rows].mean(1)).astype('float32')
                te=unit(z['test_'+key].mean(1)).astype('float32')
                groups.append((tr,te))
    return groups

def kernels(blocks,tr,ix):
    # Train means and all five fold refits use only the rows in tr.
    grams=[]
    for train,test in blocks:
        f=train[tr]
        m=f.mean(0)
        a=unit(f-m)
        b=unit((test if ix is None else train[ix])-m)
        grams.append((a@a.T,b@a.T))
    def sumblock(j):
        return tuple(sum(w*grams[j+k][i] for k,w in enumerate((.45,.35,.2))) for i in (0,1))
    g,d=sumblock(0),sumblock(3)
    h=tuple(.25*x+.75*y for x,y in zip(g,d))
    return g,d,h

def experts(blocks,tr,y,ix):
    Y=np.eye(int(y.max())+1)[y]
    C=Y/Y.sum(0)
    ridge=[];proto=[]
    for K,T in kernels(blocks,tr,ix):
        # Multiclass least-squares ridge and cosine prototypes in the same feature space.
        beta=np.linalg.solve(K+.3*np.eye(len(K)),Y)
        ridge.append(T@beta)
        norms=np.sqrt(np.maximum(np.diag(C.T@K@C),1e-10))
        proto.append((T@C)/norms)
    logits=np.stack(ridge+proto,axis=2)
    return 2.5*(logits-logits.mean(1,keepdims=True))/np.maximum(logits.std(1,keepdims=True),1e-7)

def simplex(v):
    s=np.sort(v)[::-1]
    l=(np.cumsum(s)-1)/np.arange(1,1+len(s))
    return np.maximum(v-l[s>l][-1],0)

def fit_agent(z,y):
    # State = out-of-fold expert predictions; action = mixture. Each action
    # gets feedback from its held-out log loss. The final action is frozen.
    w=np.ones(len(EXPERTS))/len(EXPERTS)
    def loss(a):
        s=z@a
        return float((logsumexp(s,axis=1)-s[np.arange(len(y)),y]).mean()+.02*a@a)
    path=[loss(w)]
    for i in range(120):
        residual=softmax(z@w,axis=1)-np.eye(z.shape[1])[y]
        grad=np.einsum('nc,nce->e',residual,z)/len(y)+.04*w
        step=.25
        cand=simplex(w-step*grad)
        while loss(cand)>path[-1]+1e-11 and step>1e-8:
            step*=.5
            cand=simplex(w-step*grad)
        w=cand
        path.append(loss(w))
    return w,path

def run(ds):
    blocks=features(ds)
    logs=[];pred={m:[] for m in HEADS}
    audit={}
    for j,r in enumerate(episodes(ds)):
        idx=np.array(r['local']);y=np.array(r['labels'])
        z=np.zeros((len(idx),CL[ds],len(EXPERTS)))
        folds=np.full(len(idx),-1)
        for k,(tr,va) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=875+r['seed']).split(idx,y)):
            assert not np.intersect1d(tr,va).size
            z[va]=experts(blocks,idx[tr],y[tr],idx[va])
            folds[va]=k
        assert np.all(folds>=0)
        w,loss=fit_agent(z,y)
        assert np.isclose(w.sum(),1) and min(w)>=0
        audit[f'z{j}']=z;audit[f'folds{j}']=folds
        logs.append(dict(seed=r['seed'],shot=r['shot'],initial=loss[0],final=loss[-1],
                         **dict(zip(EXPERTS,w))))
        # Refit on this complete support. Test rows never enter the weight calculation.
        test=experts(blocks,idx,y,None)
        for jx,key in enumerate(EXPERTS):pred[key].append(test[:,:,jx].argmax(1))
        pred['uniform'].append(test.mean(2).argmax(1))
        pred['agent'].append((test@w).argmax(1))
        if j%6==0:print(ds,r['seed'],r['shot'],'weights',np.round(w,3),flush=True)
    for m,a in pred.items():np.savez_compressed(bundle(ds,m),pred=np.asarray(a,np.uint8))
    save(OUT/(ds+'_decisions.csv'),logs)
    np.savez_compressed(OUT/(ds+'_folds.npz'),**audit)

if __name__=='__main__':
    with threadpool_limits(limits=5):
        for ds in (B,P):run(ds)
