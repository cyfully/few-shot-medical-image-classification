"""Rebuild source experience and target proposals, then rescore the frozen evaluation."""
import json
import numpy as np
from scipy.stats import t
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import policy_train as pt
import policy_acquire as pa
import policy_evaluate as pe
from policy_train import read,get_rows,OUT,ap,DATASETS,MAIN,FRESH,METHODS,STATE,TRAIN,EPISODES

def verify_source(ds):
    obj=read(ds+'_source.json');ids,z,typ=pt.cached(ds)
    c=ap.CLASSES[ds]
    with np.load('data/'+ds+'_128.npz') as f:y=f['train_labels'].ravel()
    p=np.array(obj['positions']);labels=np.array(obj['labels'])
    assert np.array_equal(ids[p],obj['train_ids']) and len(set(p))==200
    assert np.array_equal(y[ids[p]],labels)
    assert all(np.array_equal(u,v) for u,v in zip(pt.archive(ds),(p,labels)))
    folds=np.array(obj['folds'])
    assert folds.shape==(5,40) and sorted(folds.ravel())==list(range(200))
    with np.load(OUT/(ds+'_memory.npz')) as f:mem={k:f[k] for k in f.files}
    q=pt.load_model(ds)
    assert sum(q[k].size for k in ['w1','b1','w2','b2'])==228
    recomputed,log=pt.train(mem)
    for k in q:assert np.allclose(q[k],recomputed[k],atol=1e-8,rtol=0)
    for row,v in zip(log,get_rows(ds+'_learning.csv'),strict=True):
        for k in row:assert np.isclose(float(v[k]),row[k])
    assert mem['s'].shape==(EPISODES*6,len(STATE))
    assert mem['r'].shape==(EPISODES*6,4) and np.all(np.isfinite(mem['r']))
    checks=0
    for ep in range(EPISODES):
        hold=folds[ep%5];pool=np.setdiff1d(np.arange(200),hold)
        assert not set(pool).intersection(hold)
        seed=pt.SEED+ep+11
        rng=np.random.default_rng(seed)
        ix=rng.choice(len(pool),TRAIN[0]*c,replace=False)
        zz=z[p[pool]];tt=typ[p[pool]];target=z[p[hold]]
        lab=labels[pool];truth=labels[hold]
        def independent_gain(s):
            u=zz[s];gram=u@u.T+.5*np.eye(len(s),dtype='f')
            a=np.linalg.solve(gram,np.eye(c,dtype='f')[lab[s]])
            pred=softmax(12*((target@u.T)@a),axis=1)
            return 70*(pred.argmax(1)==truth).mean()+30*pred[np.arange(len(hold)),truth].mean()
        curr=independent_gain(ix)
        assert np.isclose(curr,mem['initial'][ep])
        for j in range(6):
            t=ep*6+j
            assert mem['done'][t]==(j==5)
            assert np.allclose(pt.observe(zz,ix,lab[ix],c,j),mem['s'][t])
            branch=int(rng.integers(4))
            assert mem['a'][t]==branch
            for a in range(4):
                new=pt.propose(a,zz,tt,ix,lab[ix],c,TRAIN[j+1]*c-len(ix),seed,j)
                next_ix=np.r_[ix,new]
                assert len(set(next_ix))==TRAIN[j+1]*c
                val=independent_gain(next_ix)
                assert abs(val-curr-mem['r'][t,a])<1e-4
                if j<5:
                    assert np.allclose(pt.observe(zz,next_ix,lab[next_ix],c,j+1),mem['next_s'][t,a])
                else:assert not np.any(mem['next_s'][t,a])
                if a==branch:following=next_ix;after=val
                checks+=1
            curr=after;ix=following
    return checks

def replay(ds):
    obj=read(ds+'_queries.json')
    assert obj['source']==pt.SOURCE[ds] and ds!=obj['source']
    q=pt.load_model(obj['source'])
    ids,z,typ=pt.cached(ds)
    assert np.array_equal(ids,obj['train_ids'])
    with np.load('data/'+ds+'_128.npz') as f:y=f['train_labels'].ravel()[ids]
    c=ap.CLASSES[ds];hits=0
    assert len(obj['records'])==400
    assert {(r['method'],r['seed']) for r in obj['records']}=={(m,s) for m in METHODS for s in MAIN+FRESH}
    initial={}
    for r in obj['records']:
        seq=iter(r['rounds'])
        def respond(ii):
            node=next(seq)
            assert ii.tolist()==node['positions']
            return np.array(node['labels'])
        re=pa.play(r['method'],r['seed'],z,typ,c,q if r['method']==METHODS[-1] else None,respond)
        assert re==r
        assert initial.setdefault(r['seed'],r['rounds'][0])==r['rounds'][0]
        acquired=[]
        for j,step in enumerate(r['rounds']):
            ii=step['positions'];acquired+=ii
            assert len(set(acquired))==len(acquired)==step['budget']==c*pt.TEST[j]
            assert np.array_equal(y[ii],step['labels'])
            assert np.array_equal(np.bincount(y[acquired],minlength=c),step['counts'])
            if j and r['method']==METHODS[-1]:
                state=np.array(step['state'])
                hidden=np.tanh(np.clip((state-q['mean'])/q['scale'],-2.5,2.5)@q['w1']+q['b1'])
                values=10*(hidden@q['w2']+q['b2'])
                assert np.allclose(step['q'],values) and step['action']==values.argmax()
            hits+=1
    return hits

def verify_results(ds):
    ids,episodes,order=pe.inputs(ds)
    assert order==read(ds+'_order.json')
    with np.load(OUT/f'{ds}_predictions.npz') as f:pred=f['predictions'];cut=int(f['nval'])
    assert len(pred)==len(episodes)
    with np.load('data/'+ds+'_128.npz') as f:
        truth={s:f[s+'_labels'].ravel() for s in ('val','test')}
    prior=json.loads((ap.OUT/(ds+'_order.json')).read_text())
    with np.load(ap.OUT/(ds+'_predictions.npz')) as f:old=f['predictions']
    prior={(r['seed'],r['policy'],r['budget']):p for r,p in zip(prior,old)}
    rows=[r for r in get_rows('trials.csv') if r['dataset']==ds]
    table={(r['split'],int(r['seed']),r['method'],int(r['budget'])):r for r in rows}
    assert len(rows)==len(table)==len(order)*2
    count=0
    for line in order:
        s,m,b=line['seed'],line['method'],line['budget']
        v=pred[line['row']]
        if s in MAIN and m in METHODS[:2]:
            old_pred=prior[s,'Random' if m=='Random' else ap.AGENT,b]
            assert np.array_equal(old_pred,v)
            count+=len(v)
        for part,tags in [('val',v[:cut]),('test',v[cut:])]:
            row=table[part,s,m,b];y=truth[part]
            scores=np.array([accuracy_score(y,tags),balanced_accuracy_score(y,tags),f1_score(y,tags,average='macro')])*100
            assert np.allclose(scores,[float(row[k]) for k in ['acc','ba','macro_f1']],rtol=0,atol=1e-8)
    def array(r,m,key='acc'):
        return np.array([float(table[r['split'],s,m,int(r['budget'])][key]) for s in (FRESH if r['group']=='fresh' else MAIN)])
    for r in get_rows('paired.csv'):
        if r['dataset']!=ds:continue
        v=array(r,METHODS[-1])-array(r,r['reference'])
        w=t.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v))
        assert np.allclose([v.mean(),v.mean()-w,v.mean()+w],[float(r[k]) for k in ('delta','low','high')])
        assert [int((v>0).sum()),int((v==0).sum()),int((v<0).sum())]==[int(r[k]) for k in ('wins','ties','losses')]
    for r in get_rows('summary.csv'):
        if r['dataset']==ds:
            for k in ['acc','ba','macro_f1']:assert abs(array(r,r['method'],k).mean()-float(r[k]))<1e-8
    return count

if __name__=='__main__':
    pa.locked()
    assert ap.digest('policy_evaluate.py')==read('scoring.json')['policy_evaluate.py']
    assert ap.digest(OUT/'sealed.json')==read('scoring.json')['sealed']
    for f,h in read('sealed.json').items():assert ap.digest(f)==h
    with threadpool_limits(limits=1):raw=sum(verify_source(d) for d in DATASETS)
    print('training transitions and model parameters verified',raw,flush=True)
    with threadpool_limits(limits=3):batches=sum(replay(d) for d in DATASETS)
    print('blind batch replays verified',batches,flush=True)
    overlap=sum(verify_results(d) for d in DATASETS)
    checks=dict(source_labels_per_policy=200,policies_retrained=2,training_transitions=raw,
        trajectories=len(METHODS)*(len(MAIN)+len(FRESH))*2,batches=batches,metrics=len(get_rows('trials.csv'))*3,
        pairs=len(get_rows('paired.csv')),identical_baseline_predictions=overlap)
    pt.write('verification.json',checks)
    print(checks)

