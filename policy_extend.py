"""Post hoc extension to larger budgets on the same 80 starts. No retraining."""
import numpy as np
from threadpoolctl import threadpool_limits
from policy_train import ap,OUT,TEST,MAIN,FRESH,SOURCE,METHODS,ACTIONS,DATASETS,read,write,save_rows
from active_evaluate import g,base,paired,batch_predict
import policy_train as pt
import policy_acquire as pa

def extend(initial,z,typ,c,model,oracle):
    seed=initial['seed'];method=initial['method']
    rounds=[]
    rng=np.random.default_rng(seed+445)
    switch=np.random.default_rng(seed+211)
    known=np.array([],dtype=int);idx=known.copy()
    for i,k in enumerate(TEST):
        n=c*k-len(idx)
        state=[];values=[];action=-1
        if i==0:
            take=np.random.default_rng(seed).choice(len(z),n,replace=False)
        elif method=='Random':
            take=ap.choose('Random',z,typ,None,idx,known,c,n,rng)
        else:
            if method=='Rule':action=0
            elif method=='Uniform switch':action=int(switch.integers(4))
            elif method=='Learned Q':
                state=pt.observe(z,idx,known,c,i-1).tolist()
                values=pt.q_values(np.array(state),model).tolist()
                action=int(np.argmax(values))
            else:raise ValueError(method)
            take=pt.propose(action,z,typ,idx,known,c,n,seed,i-1)
        assert not np.intersect1d(take,idx).size and len(set(take))==n
        step=dict(budget=c*k,action=action,positions=take.tolist(),state=state,q=values)
        if i<len(initial['rounds']):assert step['positions']==initial['rounds'][i]['positions']
        ans=oracle(take)
        idx=np.r_[idx,take];known=np.r_[known,ans]
        step.update(labels=ans.tolist(),counts=np.bincount(known,minlength=c).tolist())
        if i<len(initial['rounds']):assert step==initial['rounds'][i]
        rounds.append(step)
    return dict(seed=seed,method=method,rounds=rounds)

def acquire(ds):
    ids,z,typ=pt.cached(ds)
    model=pt.load_model(SOURCE[ds])
    with np.load('data/'+ds+'_128.npz') as f:labels=f['train_labels'].ravel()[ids]
    c=ap.CLASSES[ds];rs=[]
    for r in read(ds+'_queries.json')['records']:
        if r['seed'] in FRESH:
            rs.append(extend(r,z,typ,c,model,ap.Oracle(labels,20*c).query))
    assert len(rs)==320
    write(ds+'_extended.json',rs)
    print(ds,'extended selections sealed',flush=True)

def inputs(ds):
    eps=[];order=[];mapping={}
    c=ap.CLASSES[ds]
    for r in read(ds+'_extended.json'):
        idx=[];labels=[]
        for h in r['rounds']:
            idx+=h['positions'];labels+=h['labels']
            if h['budget'] not in (10*c,20*c):continue
            assert len(idx)==len(labels)==len(set(idx))==h['budget']
            key=(tuple(idx),tuple(labels))
            if key not in mapping:
                mapping[key]=len(eps)
                eps.append(({},np.array(idx),np.eye(c,dtype='f')[labels]))
            order.append(dict(dataset=ds,seed=r['seed'],method=r['method'],budget=h['budget'],row=mapping[key],covered=len(set(labels))))
    assert len(order)==640
    return eps,order

def predict(ds):
    eps,order=inputs(ds)
    write(ds+'_extend_order.json',order)
    ids,x,_,q,nv=ap.representations(ds,True)
    assert ids.tolist()==read(ds+'_queries.json')['train_ids']
    q=q[nv:].copy()
    w,_,edges,_,_=g.graphs(x,q)
    rank=base.novelty(x,q,edges)
    banks=g.diffuse(x,q,w,edges)
    pred=[]
    for j in range(0,len(eps),30):
        pred.extend(batch_predict(eps[j:j+30],banks,rank))
        if j%150==0:print(ds,len(pred),'/',len(eps),flush=True)
    np.savez_compressed(OUT/f'{ds}_extend_predictions.npz',predictions=np.stack(pred))

def score():
    rows=[];summary=[];pairs=[]
    for ds,c in ap.CLASSES.items():
        y=np.load('data/'+ds+'_128.npz')['test_labels'].ravel().astype(int)
        p=np.load(OUT/f'{ds}_extend_predictions.npz')['predictions']
        for r in read(ds+'_extend_order.json'):
            v=p[r['row']]
            cm=np.bincount(c*y+v,minlength=c*c).reshape(c,c)
            rows.append(dict(**r,acc=100*(v==y).mean(),ba=g.ba(y,v),macro_f1=100*np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))))
        for k in (10,20):
            def arr(m,metric='acc'):
                sub=[r for r in rows if r['dataset']==ds and r['method']==m and r['budget']==k*c]
                assert tuple(r['seed'] for r in sub)==FRESH
                return np.array([r[metric] for r in sub])
            for m in METHODS:
                a=arr(m)
                summary.append(dict(dataset=ds,budget=k*c,method=m,n=len(a),acc=a.mean(),sd=a.std(ddof=1),ba=arr(m,'ba').mean(),
                    macro_f1=arr(m,'macro_f1').mean(),missing=int((arr(m,'covered')<c).sum())))
                if m!=METHODS[-1]:
                    v=arr(METHODS[-1])-a
                    d,lo,hi=paired(v)
                    pairs.append(dict(dataset=ds,budget=k*c,reference=m,n=len(a),delta=d,low=lo,high=hi,wins=int((v>0).sum()),ties=int((v==0).sum()),losses=int((v<0).sum())))
            print(ds,k*c,*[round(arr(m).mean(),4) for m in METHODS],'vs Rule',*[round(f,4) for f in paired(arr(METHODS[-1])-arr(METHODS[1]))])
    save_rows('extension_trials.csv',rows);save_rows('extension_summary.csv',summary);save_rows('extension_paired.csv',pairs)

if __name__=='__main__':
    pa.locked()
    for f,h in read('sealed.json').items():assert ap.digest(f)==h
    write('extension_design.json',dict(exploratory=True,seeds=FRESH,checkpoints=[10,20],split='test',
        rationale='Follow-up after observing gains at 160 blood labels on the old 20 starts. Extend every fresh prefix at both budgets, on both datasets. Frozen networks and actions.',
        hashes={str(p):ap.digest(p) for p in ['policy_extend.py',OUT/'sealed.json',OUT/'summary.csv',OUT/'paired.csv']}))
    with threadpool_limits(limits=3):
        for ds in DATASETS:acquire(ds)
    write('extension_sealed.json',{fn:ap.digest(OUT/fn) for fn in ['extension_design.json',*[ds+'_extended.json' for ds in DATASETS]]})
    with threadpool_limits(limits=4):
        for ds in DATASETS:predict(ds)
    score()
