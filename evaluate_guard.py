"""Evaluate all planned PathMNIST 45-label draws without removing incomplete draws."""
import coverage_guard as cg
from coverage_guard import OUT,C,DS,MODES,read,dump,ap,np,write_csv
from active_evaluate import batch_predict,paired,base,g
from threadpoolctl import threadpool_limits

def inputs():
    design=read('design.json')
    for f,h in design['hashes'].items():assert ap.digest(f)==h
    ledger=read('trajectories.json')
    keymap={};eps=[];order=[]
    for r in ledger['records']:
        if r['seed'] not in design['prediction_seeds']: continue
        positions=np.concatenate([s['positions'] for s in r['rounds']])
        labels=np.concatenate([s['labels'] for s in r['rounds']])
        assert len(positions)==len(set(positions))==len(labels)==45
        key=(tuple(positions),tuple(labels))
        if key not in keymap:
            keymap[key]=len(eps)
            eps.append(({},positions,np.eye(C,dtype='f')[labels]))
        order.append(dict(seed=r['seed'],group='original' if r['seed'] in design['original'] else 'additional',
             policy=r['policy'],trigger=int(r['triggered']),status=r['status'],row=keymap[key],mucosa45=int((labels==6).sum())))
    assert len(order)==4*len(design['prediction_seeds'])
    return ledger['train_ids'],eps,order

def predict():
    ids,eps,order=inputs()
    dump('order.json',order)
    dump('scoring.json',{str(p):ap.digest(p) for p in ['evaluate_guard.py',OUT/'design.json',OUT/'trajectories.json',OUT/'order.json']})
    tid,x,_,q,nv=ap.representations(DS,True)
    assert np.array_equal(tid,ids)
    q=q[nv:].copy()
    w,_,edges,_,_=g.graphs(x,q)
    rank=base.novelty(x,q,edges)
    banks=g.diffuse(x,q,w,edges)
    y=[]
    for j in range(0,len(eps),35):
        y.extend(batch_predict(eps[j:j+35],banks,rank))
        if j%105==0:print('test predictions',len(y),'/',len(eps),flush=True)
    np.savez_compressed(OUT/'predictions.npz',predictions=np.stack(y))
    print('saved',len(eps),'distinct predictions for',len(order),'evaluations',flush=True)

def score():
    order=read('order.json')
    pred=np.load(OUT/'predictions.npz')['predictions']
    with np.load("data/pathmnist_128.npz") as f:y=f['test_labels'].ravel()
    assert len(y)==7180 and (y==6).sum()==741
    rows=[];summary=[];contrasts=[]
    for r in order:
        p=pred[r['row']]
        rows.append(dict(**r,acc=float(100*(p==y).mean()),ba=float(g.ba(y,p)),
                correct_mucosa=int((p[y==6]==6).sum()),recall=float(100*(p[y==6]==6).mean()),
                mucosa_as_tumor=int((p[y==6]==8).sum())))
    write_csv('trials.csv',rows)
    for group in ['original','additional']:
        methods={m:[r for r in rows if r['policy']==m and r['group']==group] for m in MODES}
        for m,a in methods.items():
            summary.append(dict(group=group,policy=m,n=len(a),triggers=sum(r['trigger'] for r in a),
                no_mucosa=sum(r['mucosa45']==0 for r in a),incomplete=sum(r['status']!='all_observed' for r in a),
                **{k:np.mean([r[k] for r in a]) for k in ['acc','ba','recall','correct_mucosa']},
                min_acc=min(r['acc'] for r in a)))
        for first,ref in [(1,0),(2,0),(2,1),(3,2)]:
            a,b=methods[MODES[first]],methods[MODES[ref]]
            assert [r['seed'] for r in a]==[r['seed'] for r in b]
            for k in ['acc','ba','recall']:
                x=np.array([u[k]-v[k] for u,v in zip(a,b)])
                mu,lo,hi=paired(x)
                contrasts.append(dict(group=group,method=MODES[first],reference=MODES[ref],metric=k,
                    n=len(x),delta=mu,lo=lo,hi=hi,wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum())))
    write_csv('summary.csv',summary)
    write_csv('contrasts.csv',contrasts)
    for r in rows:
        if r['seed']==41003:print(r['policy'],r['mucosa45'],r['correct_mucosa'],r['recall'],r['acc'])
    for r in summary:print(r['group'],r['policy'],r['n'],r['incomplete'],round(r['acc'],4),round(r['recall'],3))

if __name__=='__main__':
    with threadpool_limits(limits=4):
        predict()
        score()

