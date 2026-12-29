"""Exploratory diagnostic. Compress the 20 original learned trajectories into a fixed schedule.
The mode of the actions in each round is computed without accuracy or test labels.
The schedule is then run on the 80 other starts. This is NOT a cost-matched pretraining control.
"""
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.metrics import accuracy_score
from active_evaluate import g,base,batch_predict,paired
from policy_train import ap,OUT,MAIN,FRESH,METHODS,TEST,ACTIONS,DATASETS,read,write,save_rows,get_rows,propose,cached
from policy_acquire import locked

def plan(ds):
    weeks=[r['rounds'] for r in read(ds+'_queries.json')['records'] if r['method']==METHODS[-1] and r['seed'] in MAIN]
    assert len(weeks)==20
    return [int(np.bincount([r[j]['action'] for r in weeks],minlength=4).argmax()) for j in range(1,7)]

def play(seed,z,typ,c,schedule,ask):
    pos=np.array([],dtype=int);labels=pos.copy();rounds=[]
    for j,k in enumerate(TEST):
        if not j:q=np.random.default_rng(seed).choice(len(z),k*c,replace=False)
        else:q=propose(schedule[j-1],z,typ,pos,labels,c,k*c-len(pos),seed,j-1)
        row=dict(positions=q.tolist(),budget=k*c)
        y=ask(q)
        row['labels']=y.tolist()
        pos=np.r_[pos,q];labels=np.r_[labels,y]
        assert len(set(pos))==len(pos)==k*c
        rounds.append(row)
    return rounds

def acquire(ds):
    c=ap.CLASSES[ds]
    ids,z,typ=cached(ds)
    with np.load('data/'+ds+'_128.npz') as f:labels=f['train_labels'].ravel()[ids]
    schedule=plan(ds)
    records=[]
    for seed in FRESH:
        rounds=play(seed,z,typ,c,schedule,ap.Oracle(labels,20*c).query)
        records.append(dict(seed=seed,rounds=rounds))
    write(ds+'_schedule.json',dict(schedule=schedule,records=records))
    print(ds,schedule,flush=True)

def predict(ds):
    ids,x,_,q,nv=ap.representations(ds,True)
    q=q[nv:].copy()
    w,_,edges,_,_=g.graphs(x,q)
    rank=base.novelty(x,q,edges)
    banks=g.diffuse(x,q,w,edges)
    eps=[];index=[];c=ap.CLASSES[ds]
    for r in read(ds+'_schedule.json')['records']:
        pos=[];labels=[]
        for h in r['rounds']:
            pos+=h['positions'];labels+=h['labels']
            if h['budget'] in [k*c for k in ap.BUDGETS]:
                eps.append(({},np.array(pos),np.eye(c,dtype='f')[labels]))
                index.append(dict(seed=r['seed'],budget=h['budget']))
    write(ds+'_schedule_order.json',index)
    p=[]
    for j in range(0,len(eps),30):p.extend(batch_predict(eps[j:j+30],banks,rank))
    np.savez_compressed(OUT/f'{ds}_schedule_predictions.npz',predictions=np.stack(p))

def verify_and_score():
    rows=[];pairs=[]
    qrows=get_rows('extension_trials.csv')+[r for r in get_rows('trials.csv') if r['split']=='test' and r['group']=='fresh']
    agent={(r['dataset'],int(r['seed']),int(r['budget'])):float(r['acc']) for r in qrows if r['method']==METHODS[-1]}
    for ds,c in ap.CLASSES.items():
        with np.load('data/'+ds+'_128.npz') as f:
            y=f['test_labels'].ravel();train=f['train_labels'].ravel()
        ids,z,typ=cached(ds)
        sched=read(ds+'_schedule.json')
        assert sched['schedule']==plan(ds)
        orig={r['seed']:r['rounds'][0]['positions'] for r in read(ds+'_extended.json') if r['method']=='Rule'}
        for r in sched['records']:
            assert r['rounds'][0]['positions']==orig[r['seed']]
            stream=iter(r['rounds'])
            def query(a):
                rr=next(stream)
                assert a.tolist()==rr['positions'] and np.array_equal(train[ids[a]],rr['labels'])
                return np.array(rr['labels'])
            assert r['rounds']==play(r['seed'],z,typ,c,sched['schedule'],query)
        with np.load(OUT/f'{ds}_schedule_predictions.npz') as f:p=f['predictions']
        for a,v in zip(read(ds+'_schedule_order.json'),p,strict=True):
            score=100*accuracy_score(y,v)
            rows.append(dict(dataset=ds,**a,schedule_acc=score,q_acc=agent[ds,a['seed'],a['budget']]))
        for k in ap.BUDGETS:
            sub=[r for r in rows if r['dataset']==ds and r['budget']==c*k]
            assert tuple(r['seed'] for r in sub)==FRESH
            d=np.array([r['q_acc']-r['schedule_acc'] for r in sub])
            mu,lo,hi=paired(d)
            pairs.append(dict(dataset=ds,budget=c*k,schedule=np.mean([r['schedule_acc'] for r in sub]),delta=mu,low=lo,high=hi))
            print(pairs[-1],flush=True)
    save_rows('scheduled_trials.csv',rows);save_rows('scheduled_contrasts.csv',pairs)
if __name__=='__main__':
    locked()
    with threadpool_limits(limits=3):
        for d in DATASETS:acquire(d)
    with threadpool_limits(limits=4):
        for d in DATASETS:predict(d)
    with threadpool_limits(limits=3):verify_and_score()
