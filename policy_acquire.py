"""Locked target acquisition. The oracle alone has the target training labels."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
import policy_train as pt
from policy_train import DATASETS,OUT,MAIN,FRESH,TEST,METHODS,SOURCE,ACTIONS,ap,read,write

def locked():
    for f,h in read('frozen.json').items():assert ap.digest(OUT/f)==h,f
    for f,h in read('design.json')['hashes'].items():assert ap.digest(f)==h,f

def play(method,seed,z,typ,c,model,annotate):
    stages=TEST if seed in MAIN else TEST[:3]
    rng=np.random.default_rng(seed+445)
    switch=np.random.default_rng(seed+211)
    idx=np.array([],dtype=int); known=idx.copy()
    rounds=[]
    for i,k in enumerate(stages):
        n=k*c-len(idx)
        values=[];state=[];action=-1
        if i==0:
            proposal=np.random.default_rng(seed).choice(len(z),n,replace=False)
        elif method==METHODS[0]:
            proposal=ap.choose("Random",z,typ,None,idx,known,c,n,rng)
        else:
            if method==METHODS[3]:
                obs=pt.observe(z,idx,known,c,i-1)
                pred=pt.q_values(obs,model)
                assert np.isfinite(pred).all()
                action=int(np.argmax(pred))
                values=pred.tolist(); state=obs.tolist()
            elif method==METHODS[1]: action=0
            elif method==METHODS[2]: action=int(switch.integers(len(ACTIONS)))
            else:raise ValueError(method)
            proposal=pt.propose(action,z,typ,idx,known,c,n,seed,i-1)
        assert len(proposal)==n and not np.intersect1d(idx,proposal).size
        line=dict(budget=k*c,action=action,positions=proposal.tolist(),state=state,q=values)
        truth=annotate(proposal)
        idx=np.r_[idx,proposal];known=np.r_[known,truth]
        assert len(idx)==len(set(idx))==k*c
        line.update(labels=truth.tolist(),counts=np.bincount(known,minlength=c).tolist())
        rounds.append(line)
    return dict(method=method,seed=seed,rounds=rounds)

def acquire(ds):
    ids,z,typ=pt.cached(ds)
    assert SOURCE[ds]!=ds
    model=pt.load_model(SOURCE[ds])
    with np.load('data/'+ds+'_128.npz') as f:
        labels=f['train_labels'].ravel()[ids]
    c=ap.CLASSES[ds]
    stats=[Counter() for _ in TEST[1:]]
    records=[]
    for seed in MAIN+FRESH:
        for method in METHODS:
            oracle=ap.Oracle(labels,(20 if seed in MAIN else 5)*c)
            rec=play(method,seed,z,typ,c,model if method==METHODS[-1] else None,oracle.query)
            if method==METHODS[-1]:
                for j,line in enumerate(rec['rounds'][1:]):
                    stats[j][ACTIONS[line['action']]]+=1
            records.append(rec)
    write(ds+'_queries.json',dict(source=SOURCE[ds],train_ids=ids.tolist(),records=records))
    print(ds,'choices',stats,flush=True)

if __name__=='__main__':
    locked()
    with threadpool_limits(limits=3):
        for ds in DATASETS:acquire(ds)
    write('sealed.json',{p:ap.digest(p) for p in ['policy_acquire.py',(OUT/'frozen.json').as_posix(),*((OUT/f'{ds}_queries.json').as_posix() for ds in DATASETS)]})

