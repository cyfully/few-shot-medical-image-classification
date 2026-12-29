"""Same frozen-feature graph and prototype classifier as active_evaluate.py."""
from policy_train import DATASETS,METHODS,FRESH,MAIN,TEST,OUT,ACTIONS,read,write,save_rows,ap
from active_evaluate import g,base,paired,batch_predict
from policy_acquire import locked
import numpy as np
from threadpoolctl import threadpool_limits

def inputs(ds):
    obj=read(ds+'_queries.json')
    c=ap.CLASSES[ds]
    eps=[];order=[];rows={}
    for rec in obj['records']:
        idx=[];known=[]
        for line in rec['rounds']:
            idx+=line['positions']; known+=line['labels']
            assert len(idx)==len(known)==len(set(idx))==line['budget']
            if len(idx)//c not in ap.BUDGETS:continue
            key=(tuple(idx),tuple(known))
            if key not in rows:
                rows[key]=len(eps)
                eps.append(({},np.array(idx),np.eye(c,dtype='f')[known]))
            order.append(dict(dataset=ds,group='fresh' if rec['seed'] in FRESH else 'original',
                        seed=rec['seed'],method=rec['method'],budget=len(idx),covered=len(set(known)),
                        min_count=min(line['counts']),row=rows[key]))
    assert len(order)==len(METHODS)*(len(FRESH)+len(MAIN)*len(ap.BUDGETS))
    return obj['train_ids'],eps,order

def predict(ds):
    ids,eps,order=inputs(ds)
    write(ds+'_order.json',order)
    tid,x,_,q,nv=ap.representations(ds,True)
    assert np.array_equal(tid,ids)
    w,_,edges,_,_=g.graphs(x,q)
    rank=base.novelty(x,q,edges)
    banks=g.diffuse(x,q,w,edges)
    y=[]
    for j in range(0,len(eps),30):
        y.extend(batch_predict(eps[j:j+30],banks,rank))
        if j%120==0:print(ds,len(y),'/',len(eps),flush=True)
    np.savez_compressed(OUT/(ds+'_predictions.npz'),predictions=np.stack(y),nval=nv)
    print(ds,'predictions written',len(y),len(order),flush=True)

def score():
    trials=[];sums=[];pairs=[];acts=[]
    for ds in DATASETS:
        c=ap.CLASSES[ds]
        with np.load(OUT/f'{ds}_predictions.npz') as f:
            arr=f['predictions'];nv=int(f['nval'])
        order=read(ds+'_order.json')
        with np.load('data/'+ds+'_128.npz') as f:
            labels={split:f[split+'_labels'].ravel().astype(int) for split in ('val','test')}
        for split,y in labels.items():
            p=arr[:,:nv] if split=='val' else arr[:,nv:]
            for r in order:
                v=p[r['row']]
                cm=np.bincount(c*y+v,minlength=c*c).reshape(c,c)
                trials.append(dict(**r,split=split,acc=100*(y==v).mean(),ba=g.ba(y,v),
                                    macro_f1=100*np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))))
            for group,seeds in [('original',MAIN),('fresh',FRESH)]:
                for k in ap.BUDGETS if group=='original' else (5,):
                    keys=dict(dataset=ds,split=split,group=group,budget=c*k)
                    sub=[r for r in trials if all(r[a]==b for a,b in keys.items())]
                    def seq(m,metric='acc'):
                        rows=sorted((r for r in sub if r['method']==m),key=lambda r:r['seed'])
                        assert tuple(r['seed'] for r in rows)==seeds
                        return np.array([r[metric] for r in rows])
                    for m in METHODS:
                        a=seq(m)
                        sums.append(dict(**keys,method=m,n=len(seeds),acc=a.mean(),sd=a.std(ddof=1),
                           ba=seq(m,'ba').mean(),macro_f1=seq(m,'macro_f1').mean(),missing=int((seq(m,'covered')<c).sum())))
                        if m==METHODS[-1]:continue
                        v=seq(METHODS[-1])-a
                        delta,lo,hi=paired(v)
                        pairs.append(dict(**keys,reference=m,n=len(seeds),delta=delta,low=lo,high=hi,
                            wins=int((v>0).sum()),ties=int((v==0).sum()),losses=int((v<0).sum())))
                    if split=='test':
                        print(ds,group,k,'ACC',*[round(seq(m).mean(),4) for m in METHODS],
                              'Q minus rule',*[round(n,4) for n in paired(seq(METHODS[-1])-seq('Rule'))],flush=True)
        for group,seeds in [('original',MAIN),('fresh',FRESH)]:
            recs=[r for r in read(ds+'_queries.json')['records'] if r['seed'] in seeds and r['method']==METHODS[-1]]
            for j in range(1,len(recs[0]['rounds'])):
                vals=[r['rounds'][j]['action'] for r in recs]
                acts.append(dict(dataset=ds,group=group,before=c*TEST[j-1],after=c*TEST[j],n=len(vals),
                    **{a:vals.count(i) for i,a in enumerate(ACTIONS)}))
    for file,rows in [('trials',trials),('summary',sums),('paired',pairs),('actions',acts)]:
        save_rows(file+'.csv',rows)

if __name__=='__main__':
    locked()
    for p,h in read('sealed.json').items():assert ap.digest(p)==h
    write('scoring.json',{'policy_evaluate.py':ap.digest('policy_evaluate.py'),'sealed':ap.digest(OUT/'sealed.json')})
    with threadpool_limits(limits=4):
        for ds in DATASETS:predict(ds)
    # Finish both prediction files before reading either evaluation label vector.
    score()
